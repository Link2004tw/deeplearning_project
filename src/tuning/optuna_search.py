from typing import Dict, Any, List, Callable, Optional
import time
import csv
import os
from src.tuning.search_space import SearchSpace, ParamType
from src.tuning.compare import TrialResult, load_trials
from src.tuning.grid_search import (
    DEFAULT_METRIC_NAMES,
    call_builder,
    load_completed_trials,
    trial_fieldnames,
    trial_signature,
    write_trial_row,
)


class OptunaSearcher:
    """Tree-structured Parzen Estimator search (Optuna TPE).

    Same interface as :class:`GridSearcher` and :class:`RandomSearcher`: the
    caller injects the training strategy, the searcher samples the space and
    records every trial in the same CSV schema (``search_type == "optuna"``).

    The study is stored in a SQLite database next to the trial CSV, so an
    interrupted search resumes where it stopped: Optuna never re-runs a
    completed trial and the TPE sampler keeps the trials it already knows.
    Every metric in this project is maximised (val_acc, psnr, bleu4), so the
    study direction is ``maximize`` and the objective is the first metric
    column unless ``metric`` says otherwise.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        tracker: Optional[Any] = None,
        seed: int = 42,
        metric: Optional[str] = None,
    ):
        self.search_space = search_space
        self.tracker = tracker
        self.seed = seed
        self.metric = metric

    def _suggest(self, trial: Any, name: str, spec: Any) -> Any:
        """Map one :class:`ParamSpec` onto an Optuna suggestion."""
        if spec.param_type == ParamType.CATEGORICAL:
            return trial.suggest_categorical(name, spec.values)
        if spec.param_type == ParamType.INT:
            return trial.suggest_int(name, int(spec.low), int(spec.high))
        if spec.param_type == ParamType.FLOAT:
            return trial.suggest_float(name, spec.low, spec.high, log=spec.log)
        if spec.param_type == ParamType.LOG_UNIFORM:
            return trial.suggest_float(name, spec.low, spec.high, log=True)
        raise ValueError(f"unknown param type: {spec.param_type}")

    def run(
        self,
        base_cfg: Dict[str, Any],
        build_and_train_fn: Callable[..., Dict[str, float]],
        n_trials: int,
        output_dir: str = "outputs/tuning",
        metric_names: Optional[List[str]] = None,
    ) -> List[TrialResult]:
        """Run up to ``n_trials`` TPE-suggested configurations.

        Trials that an earlier, interrupted run already recorded are not
        repeated: the study (and the CSV) are loaded from disk and only the
        missing trials are trained.

        Args:
            base_cfg: base configuration every trial is merged onto.
            build_and_train_fn: injected training strategy. It is called with
                the merged configuration and (when it accepts a second
                argument) the id of the trial.
            n_trials: total number of trials the search should have.
            output_dir: where the trial CSV and the study database live.
            metric_names: metric columns of the CSV (defaults to the M1
                classification metrics). The first one is the objective.
        """
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, "optuna_search_trials.csv")
        db_path = os.path.join(output_dir, "optuna_study.db")

        metric_names = list(metric_names or DEFAULT_METRIC_NAMES)
        objective_metric = self.metric or metric_names[0]
        fieldnames = trial_fieldnames(metric_names, list(self.search_space.params.keys()))

        study = optuna.create_study(
            study_name="tuning",
            storage=f"sqlite:///{db_path}",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
            load_if_exists=True,
        )

        # A study that already knows the trials (an earlier run) must not be
        # truncated; only the missing ones are run.
        completed = load_completed_trials(csv_path)
        n_new = max(0, n_trials - len(completed))

        failures: List[str] = []

        def objective(trial: Any) -> float:
            trial_params = {
                name: self._suggest(trial, name, spec)
                for name, spec in self.search_space.params.items()
            }
            cfg = SearchSpace.apply_params(base_cfg, trial_params)

            if self.tracker:
                self.tracker.log_params(
                    {**cfg, "search": "optuna", "trial_id": trial.number}
                )

            start_time = time.time()
            try:
                metrics = call_builder(build_and_train_fn, cfg, trial.number)
            except Exception as e:
                # The trial is marked FAILED in the study (Optuna continues
                # with the next one) and the failure is re-raised at the end
                # of the search, so the job can be retried.
                failures.append(f"trial {trial.number}: {e}")
                print(f"[optuna] trial {trial.number} FAILED: {e}", flush=True)
                if self.tracker:
                    self.tracker.log_metrics({"error": str(e)}, step=trial.number)
                raise

            elapsed = time.time() - start_time
            metrics.setdefault("time_s", elapsed)

            if self.tracker:
                self.tracker.log_metrics(
                    {**metrics, "search": "optuna", "trial_id": trial.number},
                    step=trial.number,
                )

            # Crash-safe: the row is written and flushed immediately, so a
            # crash cannot lose a finished trial.
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if os.path.getsize(csv_path) == 0:
                    writer.writeheader()
                write_trial_row(
                    writer,
                    trial.number,
                    "optuna",
                    metrics,
                    metric_names,
                    trial_params,
                    elapsed,
                )
                f.flush()

            return float(metrics.get(objective_metric, 0.0))

        study.optimize(objective, n_trials=n_new, catch=(Exception,))

        if failures:
            raise RuntimeError(
                f"{len(failures)} optuna trial(s) failed and must be run again: "
                + "; ".join(failures)
            )

        # Every completed trial - old and new - is returned, read back from
        # the CSV so the schema matches what compare_searchers expects.
        if os.path.exists(csv_path):
            return load_trials(csv_path)
        return []