from typing import Dict, Any, List, Callable, Optional
import time
import csv
import json
import os
import numpy as np
from src.tuning.search_space import SearchSpace
from src.tuning.compare import TrialResult
from src.tuning.grid_search import (
    DEFAULT_METRIC_NAMES,
    call_builder,
    load_completed_trials,
    trial_fieldnames,
    trial_signature,
    write_trial_row,
)


class RandomSearcher:

    def __init__(
        self,
        search_space: SearchSpace,
        tracker: Optional[Any] = None,
        seed: int = 42,
    ):
        self.search_space = search_space
        self.tracker = tracker
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def run(
        self,
        base_cfg: Dict[str, Any],
        build_and_train_fn: Callable[..., Dict[str, float]],
        n_trials: int,
        output_dir: str = "outputs/tuning",
        metric_names: Optional[List[str]] = None,
    ) -> List[TrialResult]:

        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, "random_search_trials.csv")

        metric_names = list(metric_names or DEFAULT_METRIC_NAMES)
        fieldnames = trial_fieldnames(metric_names, list(self.search_space.params.keys()))

        results = []
        failures: List[str] = []
        completed = load_completed_trials(csv_path)
        mode = "a" if completed else "w"
        with open(csv_path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not completed:
                writer.writeheader()

            for trial_id in range(n_trials):
                trial_params = self.search_space.sample_config(self._rng)
                signature = trial_signature(trial_params)
                if signature in completed:
                    row = completed[signature]
                    metrics = {
                        name: float(row.get(name) or 0.0) for name in metric_names
                    }
                    results.append(
                        TrialResult(
                            trial_id=trial_id,
                            search_type="random",
                            params=trial_params,
                            metrics=metrics,
                        )
                    )
                    continue

                cfg = SearchSpace.apply_params(base_cfg, trial_params)

                if self.tracker:
                    self.tracker.log_params(
                        {**cfg, "search": "random", "trial_id": trial_id}
                    )

                start_time = time.time()
                try:
                    metrics = call_builder(build_and_train_fn, cfg, trial_id)
                except Exception as e:
                    failures.append(f"trial {trial_id}: {e}")
                    print(f"[random] trial {trial_id} FAILED: {e}", flush=True)
                    if self.tracker:
                        self.tracker.log_metrics({"error": str(e)}, step=trial_id)
                    continue

                elapsed = time.time() - start_time
                metrics.setdefault("time_s", elapsed)

                if self.tracker:
                    self.tracker.log_metrics(
                        {**metrics, "search": "random", "trial_id": trial_id},
                        step=trial_id,
                    )

                results.append(
                    TrialResult(
                        trial_id=trial_id,
                        search_type="random",
                        params=trial_params,
                        metrics=metrics,
                    )
                )

                write_trial_row(
                    writer,
                    trial_id,
                    "random",
                    metrics,
                    metric_names,
                    trial_params,
                    elapsed,
                )
                f.flush()

        if failures:
            raise RuntimeError(
                f"{len(failures)} random trial(s) failed and must be run again: "
                + "; ".join(failures)
            )

        return results
