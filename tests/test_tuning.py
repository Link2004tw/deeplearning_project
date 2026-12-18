import pytest
import numpy as np 

from src.tuning.search_space import SearchSpace, ParamSpec, ParamType
from src.tuning.grid_search import GridSearcher
from src.tuning.random_search import RandomSearcher
from src.tuning.optuna_search import OptunaSearcher
from src.tuning.compare import TrialResult, compare_searchers


class DummyTrainer: 
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.call_count = 0

    def __call__(self, cfg):
        self.call_count += 1
        lr = cfg.get("lr", 1e-3)
        batch = cfg.get("batch_size", 32)
        wd = cfg.get("weight_decay", 1e-4)
        opt = cfg.get("optimizer", "adam")

        val_acc = 0.5 + 0.3 * (1 - np.log10(lr) / 5) + 0.05 * (batch / 64) - 0.1 * wd
        if opt == "adam":
            val_acc += 0.02
        val_acc = np.clip(val_acc, 0.3, 0.95)
        val_f1 = val_acc * 0.95

        return {
            "val_acc": float(val_acc),
            "val_f1": float(val_f1),
            "time_s": float(self.rng.uniform(10, 30)),
        }


def test_search_space_from_yaml(tmp_path):
    yaml_content = """
lr:
  type: log_uniform
  low: 0.00001
  high: 0.01
batch_size:
  type: categorical
  values: [32, 64]
"""
    path = tmp_path / "test_space.yaml"
    path.write_text(yaml_content)

    space = SearchSpace.from_yaml(str(path))
    assert "lr" in space.params
    assert "batch_size" in space.params
    assert space.params["lr"].param_type == ParamType.LOG_UNIFORM
    assert space.params["batch_size"].values == [32, 64]


def test_apply_params_reaches_nested_sections():
    """A dotted key must reach every level, not just the first one."""
    base = {
        "train": {"lr": 0.001, "backbone_lr_mult": 0.1},
        "model": {"decoder_kwargs": {"hidden_dim": 512, "embed_dim": 256}},
    }
    merged = SearchSpace.apply_params(
        base,
        {
            "train.lr": 0.003,
            "model.decoder_kwargs.hidden_dim": 256,
            "plain": 7,
        },
    )
    assert merged["train"]["lr"] == 0.003
    assert merged["train"]["backbone_lr_mult"] == 0.1  # untouched
    assert merged["model"]["decoder_kwargs"]["hidden_dim"] == 256
    assert merged["model"]["decoder_kwargs"]["embed_dim"] == 256  # untouched
    assert merged["plain"] == 7
    # The base config must not be modified.
    assert base["train"]["lr"] == 0.001
    assert base["model"]["decoder_kwargs"]["hidden_dim"] == 512


def test_apply_params_creates_missing_sections():
    base = {"train": {"lr": 0.001}}
    merged = SearchSpace.apply_params(base, {"model.decoder_kwargs.hidden_dim": 128})
    assert merged["model"]["decoder_kwargs"]["hidden_dim"] == 128
    assert "model" not in base


def test_grid_search_generates_all_combinations():
    space = SearchSpace({
        "lr": ParamSpec(ParamType.FLOAT, low=0.001, high=0.01, step=0.003),
        "batch_size": ParamSpec(ParamType.CATEGORICAL, values=[32, 64]),
    })
    configs = space.grid_configs()
    assert len(configs) == 4 * 2  # 4 lr values * 2 batch sizes = 8 combinations
    lrs = [c["lr"] for c in configs]
    batches = [c["batch_size"] for c in configs]
    # Each lr appears twice (once per batch_size)
    unique_lrs = sorted(set(round(lr, 10) for lr in lrs))
    assert unique_lrs == [0.001, 0.004, 0.007, 0.01]
    assert set(batches) == {32, 64}


def test_random_search_reproducible():
    space = SearchSpace({
        "lr": ParamSpec(ParamType.LOG_UNIFORM, low=1e-5, high=1e-2),
        "batch_size": ParamSpec(ParamType.CATEGORICAL, values=[32, 64]),
    })

    searcher1 = RandomSearcher(space, seed=42)
    searcher2 = RandomSearcher(space, seed=42)

    cfg1 = searcher1.search_space.sample_config(searcher1._rng)
    cfg2 = searcher2.search_space.sample_config(searcher2._rng)
    assert cfg1 == cfg2


def test_grid_searcher_runs(tmp_path):
    space = SearchSpace({
        "lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01]),
        "batch_size": ParamSpec(ParamType.CATEGORICAL, values=[32]),
    })
    searcher = GridSearcher(space)
    trainer = DummyTrainer()

    results = searcher.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        output_dir=str(tmp_path / "tuning"),
    )

    assert len(results) == 2
    assert all(isinstance(r, TrialResult) for r in results)
    assert trainer.call_count == 2


def test_random_searcher_runs(tmp_path):
    space = SearchSpace({
        "lr": ParamSpec(ParamType.LOG_UNIFORM, low=1e-4, high=1e-2),
        "batch_size": ParamSpec(ParamType.CATEGORICAL, values=[32, 64]),
    })
    searcher = RandomSearcher(space, seed=123)
    trainer = DummyTrainer()

    results = searcher.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        n_trials=5,
        output_dir=str(tmp_path / "tuning"),
    )

    assert len(results) == 5
    assert trainer.call_count == 5


# ---------------------------------------------------------------------------
# Optuna (TPE) searcher: same interface, same CSV schema, crash-safe resume
# ---------------------------------------------------------------------------


def test_optuna_searcher_runs(tmp_path):
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.LOG_UNIFORM, low=1e-4, high=1e-2),
        "model.decoder_kwargs.hidden_dim": ParamSpec(ParamType.CATEGORICAL, values=[256, 512]),
    })
    searcher = OptunaSearcher(space, seed=7)
    trainer = _M2Trainer()

    results = searcher.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        n_trials=4,
        output_dir=str(tmp_path / "tuning"),
        metric_names=["psnr", "val_loss", "ssim"],
    )

    assert len(results) == 4
    assert all(r.search_type == "optuna" for r in results)
    assert trainer.call_count == 4

    import csv

    with open(tmp_path / "tuning" / "optuna_search_trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert all(row["search_type"] == "optuna" for row in rows)
    assert "train.lr" in rows[0]["params"]
    # The study database is persisted so a restart keeps the TPE history.
    assert (tmp_path / "tuning" / "optuna_study.db").exists()


def test_optuna_searcher_skips_trials_that_are_already_recorded(tmp_path):
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.LOG_UNIFORM, low=1e-4, high=1e-2),
    })
    output_dir = tmp_path / "tuning"

    first = OptunaSearcher(space, seed=7)
    trainer = _M2Trainer()
    first.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        n_trials=3,
        output_dir=str(output_dir),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer.call_count == 3

    # A second run of the same search must not train the trials again: the
    # study (SQLite) and the CSV say they are done.
    second = OptunaSearcher(space, seed=7)
    trainer2 = _M2Trainer()
    results = second.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer2,
        n_trials=3,
        output_dir=str(output_dir),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer2.call_count == 0
    assert len(results) == 3

    import csv

    with open(output_dir / "optuna_search_trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3  # no duplicated rows


def test_optuna_searcher_passes_the_trial_id(tmp_path):
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01]),
    })
    trainer = _RecordingTrainer()
    OptunaSearcher(space, seed=3).run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        n_trials=2,
        output_dir=str(tmp_path / "tuning"),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert sorted(trainer.ids) == [0, 1]


def test_optuna_searcher_reports_failures(tmp_path):
    """A failed trial is not recorded and the search fails, like the others."""
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01, 0.1]),
    })
    output_dir = tmp_path / "tuning"

    def builder(cfg, trial_id=0):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        OptunaSearcher(space, seed=3).run(
            base_cfg={"epochs": 1},
            build_and_train_fn=builder,
            n_trials=2,
            output_dir=str(output_dir),
            metric_names=["psnr", "val_loss", "ssim"],
        )

    import csv

    csv_path = output_dir / "optuna_search_trials.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        assert rows == []  # failed trials have no result and are not recorded


def test_compare_searchers(tmp_path):
    grid_results = [
        TrialResult(0, "grid", {"lr": 0.001}, {"val_acc": 0.7, "val_f1": 0.65, "time_s": 10}),
        TrialResult(1, "grid", {"lr": 0.01}, {"val_acc": 0.8, "val_f1": 0.75, "time_s": 12}),
    ]
    random_results = [
        TrialResult(0, "random", {"lr": 0.005}, {"val_acc": 0.75, "val_f1": 0.7, "time_s": 11}),
        TrialResult(1, "random", {"lr": 0.002}, {"val_acc": 0.85, "val_f1": 0.8, "time_s": 13}),
    ]

    summary = compare_searchers(grid_results, random_results, output_dir=str(tmp_path / "tuning"))

    assert "grid" in summary and "random" in summary
    assert summary["grid"]["best_score"] == 0.8
    assert summary["random"]["best_score"] == 0.85
    assert (tmp_path / "tuning" / "tuning_comparison.csv").exists()
    assert (tmp_path / "tuning" / "tuning_comparison.png").exists()
    assert (tmp_path / "tuning" / "tuning_comparison.json").exists()


# ---------------------------------------------------------------------------
# Restart support: a search that was interrupted does not repeat its trials
# ---------------------------------------------------------------------------


def test_grid_searcher_skips_trials_that_are_already_recorded(tmp_path):
    space = SearchSpace({
        "lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01]),
    })
    output_dir = tmp_path / "tuning"

    first = GridSearcher(space)
    trainer = _M2Trainer()
    first.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        output_dir=str(output_dir),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer.call_count == 2

    # A second run of the same search must not train the trials again.
    second = GridSearcher(space)
    trainer2 = _M2Trainer()
    results = second.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer2,
        output_dir=str(output_dir),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer2.call_count == 0
    assert len(results) == 2
    assert all(r.metrics["psnr"] > 0 for r in results)

    import csv

    with open(output_dir / "grid_search_trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2  # no duplicated rows


def test_random_searcher_skips_trials_that_are_already_recorded(tmp_path):
    space = SearchSpace({
        "lr": ParamSpec(ParamType.LOG_UNIFORM, low=1e-4, high=1e-2),
    })
    output_dir = tmp_path / "tuning"

    first = RandomSearcher(space, seed=7)
    trainer = _M2Trainer()
    first.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        n_trials=3,
        output_dir=str(output_dir),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer.call_count == 3

    second = RandomSearcher(space, seed=7)
    trainer2 = _M2Trainer()
    results = second.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer2,
        n_trials=3,
        output_dir=str(output_dir),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer2.call_count == 0
    assert len(results) == 3


# ---------------------------------------------------------------------------
# The trial id: a restarted search must not write two trials into the same
# checkpoint directory
# ---------------------------------------------------------------------------


class _RecordingTrainer:
    """Records the trial id it was called with."""

    def __init__(self):
        self.ids = []

    def __call__(self, cfg, trial_id=0):
        self.ids.append(trial_id)
        return {"psnr": 20.0 + trial_id, "val_loss": 0.5, "ssim": 0.6, "time_s": 1.0}


def test_the_searcher_passes_the_trial_id(tmp_path):
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01, 0.1]),
    })
    trainer = _RecordingTrainer()
    GridSearcher(space).run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        output_dir=str(tmp_path / "tuning"),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer.ids == [0, 1, 2]


def test_a_restarted_search_keeps_the_trial_ids(tmp_path):
    """The skipped trials do not shift the ids of the remaining ones."""
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01, 0.1]),
    })
    output_dir = tmp_path / "tuning"

    # The first run stops after the first trial (it crashed).
    class _CrashingTrainer:
        def __init__(self):
            self.ids = []

        def __call__(self, cfg, trial_id=0):
            self.ids.append(trial_id)
            if trial_id >= 1:
                raise RuntimeError("boom")
            return {"psnr": 20.0, "val_loss": 0.5, "ssim": 0.6, "time_s": 1.0}

    crashing = _CrashingTrainer()
    with pytest.raises(RuntimeError):
        GridSearcher(space).run(
            base_cfg={"epochs": 1},
            build_and_train_fn=crashing,
            output_dir=str(output_dir),
            metric_names=["psnr", "val_loss", "ssim"],
        )
    # The search continues after a failed trial, but the failed trials are not
    # recorded: they have no result and must be run again.
    assert crashing.ids == [0, 1, 2]

    # The restarted search skips the recorded trial and continues with the
    # *same* ids - the checkpoint directories stay stable.
    trainer = _RecordingTrainer()
    GridSearcher(space).run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        output_dir=str(output_dir),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer.ids == [1, 2]


def test_a_callback_without_a_trial_id_still_works(tmp_path):
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01]),
    })
    trainer = _M2Trainer()  # __call__(self, cfg)
    GridSearcher(space).run(
        base_cfg={"epochs": 1},
        build_and_train_fn=trainer,
        output_dir=str(tmp_path / "tuning"),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert trainer.call_count == 2


def test_a_failed_trial_is_not_recorded_and_the_search_fails(tmp_path):
    """A failed trial has no result - it must be run again, not counted."""
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01]),
    })
    output_dir = tmp_path / "tuning"

    def builder(cfg, trial_id=0):
        if trial_id == 1:
            raise RuntimeError("boom")
        return {"psnr": 20.0, "val_loss": 0.5, "ssim": 0.6, "time_s": 1.0}

    with pytest.raises(RuntimeError):
        GridSearcher(space).run(
            base_cfg={"epochs": 1},
            build_and_train_fn=builder,
            output_dir=str(output_dir),
            metric_names=["psnr", "val_loss", "ssim"],
        )

    import csv

    with open(output_dir / "grid_search_trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["trial_id"] for r in rows] == ["0"]


# ---------------------------------------------------------------------------
# Scheduler state: only the progress of a schedule may be restored
# ---------------------------------------------------------------------------


def test_restore_scheduler_progress_keeps_the_current_schedule_shape():
    import torch

    from src.training.scheduler_utils import restore_scheduler_progress

    def build(t_max):
        param = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([param], lr=0.3)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_max, eta_min=1e-5
        )

    old = build(1)  # a checkpoint written by a 1-epoch run
    old.step()
    state = old.state_dict()

    new = build(28)  # the 30-epoch run we resume into
    restore_scheduler_progress(new, state)

    assert new.T_max == 28
    assert new.eta_min == pytest.approx(1e-5)
    # The progress is restored, so the schedule continues where it stopped.
    assert new.last_epoch == old.last_epoch


def test_restore_scheduler_progress_without_a_state_is_a_no_op():
    import torch

    from src.training.scheduler_utils import restore_scheduler_progress

    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=0.3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=28)
    restore_scheduler_progress(scheduler, None)
    assert scheduler.T_max == 28


# ---------------------------------------------------------------------------
# M2 generalisation (ADR-0002): task-agnostic metric columns, crash-safe CSVs
# ---------------------------------------------------------------------------


class _M2Trainer:
    """Returns colorization-style metrics instead of classification metrics."""

    def __init__(self):
        self.call_count = 0

    def __call__(self, cfg):
        self.call_count += 1
        return {
            "psnr": 20.0 + self.call_count,
            "val_loss": 0.5,
            "ssim": 0.6,
            "time_s": 1.0,
        }


def test_grid_searcher_writes_task_specific_metric_columns(tmp_path):
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001, 0.01]),
    })
    searcher = GridSearcher(space)
    searcher.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=_M2Trainer(),
        output_dir=str(tmp_path / "tuning"),
        metric_names=["psnr", "val_loss", "ssim"],
    )

    import csv

    with open(tmp_path / "tuning" / "grid_search_trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert "psnr" in rows[0]
    assert "val_acc" not in rows[0]
    assert float(rows[0]["psnr"]) > 20.0
    # The sampled parameters travel with the row.
    assert "train.lr" in rows[0]["params"]


def test_random_searcher_persists_every_trial(tmp_path):
    """Regression: every finished trial must be on disk, not just the last."""
    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.LOG_UNIFORM, low=1e-4, high=1e-2),
    })
    searcher = RandomSearcher(space, seed=7)
    results = searcher.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=_M2Trainer(),
        n_trials=5,
        output_dir=str(tmp_path / "tuning"),
        metric_names=["psnr", "val_loss", "ssim"],
    )
    assert len(results) == 5

    import csv

    with open(tmp_path / "tuning" / "random_search_trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    assert [int(row["trial_id"]) for row in rows] == [0, 1, 2, 3, 4]


def test_load_trials_round_trips_params_and_metrics(tmp_path):
    from src.tuning.compare import load_trials

    space = SearchSpace({
        "train.lr": ParamSpec(ParamType.CATEGORICAL, values=[0.001]),
        "train.weight_decay": ParamSpec(ParamType.CATEGORICAL, values=[0.0001]),
    })
    searcher = GridSearcher(space)
    searcher.run(
        base_cfg={"epochs": 1},
        build_and_train_fn=_M2Trainer(),
        output_dir=str(tmp_path / "tuning"),
        metric_names=["psnr", "val_loss", "ssim"],
    )

    trials = load_trials(str(tmp_path / "tuning" / "grid_search_trials.csv"))
    assert len(trials) == 1
    assert trials[0].params["train.lr"] == 0.001
    assert trials[0].metrics["psnr"] == pytest.approx(21.0)
    assert "time_s" in trials[0].metrics


def test_compare_searchers_works_with_a_task_metric(tmp_path):
    from src.tuning.compare import compare_searchers

    grid_results = [
        TrialResult(0, "grid", {"train.lr": 0.001}, {"psnr": 21.0, "time_s": 10}),
        TrialResult(1, "grid", {"train.lr": 0.01}, {"psnr": 23.0, "time_s": 12}),
    ]
    random_results = [
        TrialResult(0, "random", {"train.lr": 0.005}, {"psnr": 22.0, "time_s": 11}),
    ]
    summary = compare_searchers(
        grid_results, random_results, output_dir=str(tmp_path / "tuning"), metric="psnr"
    )
    assert summary["grid"]["best_score"] == 23.0
    assert summary["random"]["best_score"] == 22.0


def test_apply_params_targets_nested_sections():
    base = {"train": {"lr": 0.001, "epochs": 10}, "data": {"batch_size": 32}}
    updated = SearchSpace.apply_params(
        base, {"train.lr": 0.01, "data.batch_size": 64, "run_name": "x"}
    )
    assert updated["train"]["lr"] == 0.01
    assert updated["train"]["epochs"] == 10  # untouched
    assert updated["data"]["batch_size"] == 64
    assert updated["run_name"] == "x"
    # The base config must not be mutated.
    assert base["train"]["lr"] == 0.001