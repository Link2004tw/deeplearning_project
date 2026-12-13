from typing import Dict, Any, List, Callable, Optional
from dataclasses import dataclass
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


@dataclass
class GridSearcher:
    search_space: SearchSpace
    tracker: Optional[Any] = None

    def run(
        self,
        base_cfg: Dict[str, Any],
        build_and_train_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        n_trials: Optional[int] = None,
        output_dir: str = "outputs/tuning",
        metric_names: Optional[List[str]] = None,
    ) -> List[TrialResult]:
        """Run the full grid (or its first ``n_trials`` configurations).

        Args:
            base_cfg: base configuration every trial is merged onto.
            build_and_train_fn: injected training strategy.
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
        # One handle for the whole run; each row is flushed immediately so a
        # crash cannot lose finished trials.
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for trial_id, trial_params in enumerate(configs):
                cfg = SearchSpace.apply_params(base_cfg, trial_params)

                if self.tracker:
                    self.tracker.log_params({**cfg, "search": "grid", "trial_id": trial_id})

                start_time = time.time()
                try:
                    metrics = build_and_train_fn(cfg)
                except Exception as e:
                    metrics = {name: 0.0 for name in metric_names}
                    metrics["error"] = str(e)
                    if self.tracker:
                        self.tracker.log_metrics({"error": str(e)}, step=trial_id)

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

        return results
