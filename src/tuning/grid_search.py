from typing import Dict, Any, List, Callable, Optional
from dataclasses import dataclass
import inspect
import time
import csv
import json
import os
from src.tuning.search_space import SearchSpace
from src.tuning.compare import TrialResult

# Metric columns written to the trial CSV when the caller does not specify
# any. Classification keeps the M1 names; M2 tasks pass their own
# ("psnr", "bleu4", ...).
DEFAULT_METRIC_NAMES = ["val_acc", "val_f1"]


def trial_fieldnames(metric_names: List[str], param_names: List[str]) -> List[str]:
    """CSV header: fixed columns, metric columns, time, then a params blob."""
    return (
        ["trial_id", "search_type"]
        + list(metric_names)
        + ["time_s", "params"]
    )


def write_trial_row(
    writer: "csv.DictWriter",
    trial_id: int,
    search_type: str,
    metrics: Dict[str, float],
    metric_names: List[str],
    params: Dict[str, Any],
    elapsed: float,
) -> None:
    """Append one trial row (crash-safe: written immediately after the trial)."""
    row = {
        "trial_id": trial_id,
        "search_type": search_type,
        "time_s": metrics.get("time_s", elapsed),
        "params": json.dumps(params, sort_keys=True, default=str),
    }
    for name in metric_names:
        row[name] = metrics.get(name, 0.0)
    writer.writerow(row)


def trial_signature(params: Dict[str, Any]) -> str:
    """Stable signature of a trial's parameters (used to detect repeats)."""
    return json.dumps(params, sort_keys=True, default=str)


def accepts_trial_id(fn: Callable) -> bool:
    """Does the training callback want the trial id as a second argument?

    The trial id is the *position* of the trial in the search, not the number
    of trials that were actually run: a search that is restarted after a crash
    skips the trials that are already recorded, and the remaining trials must
    still get their original id - otherwise two different trials would write
    into the same checkpoint directory.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return False
    if any(p.kind == p.VAR_POSITIONAL for p in params.values()):
        return True
    positional = [
        p
        for p in params.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def call_builder(fn: Callable, cfg: Dict[str, Any], trial_id: int) -> Dict[str, float]:
    """Call the training callback with the trial id when it accepts one."""
    if accepts_trial_id(fn):
        return fn(cfg, trial_id)
    return fn(cfg)


def load_completed_trials(csv_path: str) -> Dict[str, Dict[str, str]]:
    """Read the trials that are already recorded in a trial CSV.

    A search that is interrupted after a few trials can be started again: the
    trials that already have a row are not run a second time.
    """
    if not os.path.exists(csv_path):
        return {}
    completed: Dict[str, Dict[str, str]] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            signature = row.get("params")
            if signature:
                completed[signature] = row
    return completed


@dataclass
class GridSearcher:
    search_space: SearchSpace
    tracker: Optional[Any] = None

    def run(
        self,
        base_cfg: Dict[str, Any],
        build_and_train_fn: Callable[..., Dict[str, float]],
        n_trials: Optional[int] = None,
        output_dir: str = "outputs/tuning",
        metric_names: Optional[List[str]] = None,
    ) -> List[TrialResult]:
        """Run the full grid (or its first ``n_trials`` configurations).

        Args:
            base_cfg: base configuration every trial is merged onto.
            build_and_train_fn: injected training strategy. It is called with
                the merged configuration and (when it accepts a second
                argument) the id of the trial.
            n_trials: optional cap on the number of trials.
            output_dir: where the trial CSV is written.
            metric_names: metric columns of the CSV (defaults to the M1
                classification metrics).
        """
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, "grid_search_trials.csv")

        metric_names = list(metric_names or DEFAULT_METRIC_NAMES)
        fieldnames = trial_fieldnames(metric_names, list(self.search_space.params.keys()))

        configs = self.search_space.grid_configs()
        if n_trials is not None:
            configs = configs[:n_trials]

        results = []
        failures: List[str] = []
        # One handle for the whole run; each row is flushed immediately so a
        # crash cannot lose finished trials. Trials that already have a row
        # (an earlier, interrupted run) are reused instead of repeated.
        completed = load_completed_trials(csv_path)
        mode = "a" if completed else "w"
        with open(csv_path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not completed:
                writer.writeheader()

            for trial_id, trial_params in enumerate(configs):
                signature = trial_signature(trial_params)
                if signature in completed:
                    row = completed[signature]
                    metrics = {
                        name: float(row.get(name) or 0.0) for name in metric_names
                    }
                    results.append(
                        TrialResult(
                            trial_id=trial_id,
                            search_type="grid",
                            params=trial_params,
                            metrics=metrics,
                        )
                    )
                    continue

                cfg = SearchSpace.apply_params(base_cfg, trial_params)

                if self.tracker:
                    self.tracker.log_params({**cfg, "search": "grid", "trial_id": trial_id})

                start_time = time.time()
                try:
                    metrics = call_builder(build_and_train_fn, cfg, trial_id)
                except Exception as e:
                    # A failed trial is *not* recorded: it has no result, and
                    # the search must be able to run it again (the row would
                    # otherwise mark it as done). The failure is reported at
                    # the end of the search, so the job exits with an error
                    # and the runner retries it.
                    failures.append(f"trial {trial_id}: {e}")
                    print(f"[grid] trial {trial_id} FAILED: {e}", flush=True)
                    if self.tracker:
                        self.tracker.log_metrics({"error": str(e)}, step=trial_id)
                    continue

                elapsed = time.time() - start_time
                metrics.setdefault("time_s", elapsed)

                if self.tracker:
                    self.tracker.log_metrics(
                        {**metrics, "search": "grid", "trial_id": trial_id},
                        step=trial_id,
                    )

                results.append(
                    TrialResult(
                        trial_id=trial_id,
                        search_type="grid",
                        params=trial_params,
                        metrics=metrics,
                    )
                )

                write_trial_row(
                    writer,
                    trial_id,
                    "grid",
                    metrics,
                    metric_names,
                    trial_params,
                    elapsed,
                )
                f.flush()

        if failures:
            raise RuntimeError(
                f"{len(failures)} grid trial(s) failed and must be run again: "
                + "; ".join(failures)
            )

        return results
