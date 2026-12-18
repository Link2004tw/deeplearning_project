"""CLI and configuration smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def test_build_model_reads_configurable_scratch_architecture():
    import src.cli as cli

    config = {
        "model": {
            "encoder": "scratch_cnn",
            "encoder_kwargs": {
                "feature_dim": 16,
                "stage_widths": [8, 16, 16, 32],
                "blocks_per_stage": 1,
                "activation": "relu",
            },
        }
    }
    model = cli.build_model(config, num_classes=3, device=torch.device("cpu"))
    assert model.encoder.stage_widths == (8, 16, 16, 32)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 3)


def test_train_phase_passes_full_config_and_architecture_metadata(monkeypatch, tmp_path):
    import src.cli as cli

    captured = {}

    class FakeModel:
        encoder = SimpleNamespace(
            architecture_summary=lambda: {
                "stage_widths": [8, 16, 16, 32],
                "blocks_per_stage": [1, 1, 1, 1],
            }
        )

    class FakeTrainer:
        def __init__(self, model, train_loader, val_loader, train_cfg, tracker, **kwargs):
            captured["model"] = model
            captured["train_cfg"] = train_cfg
            captured.update(kwargs)

        def fit(self):
            return {"val_acc": [0.5]}

    monkeypatch.setattr(cli, "build_model", lambda cfg, num_classes, device: FakeModel())
    monkeypatch.setattr(cli, "get_tracker", lambda cfg: None)
    monkeypatch.setattr(cli, "Trainer", FakeTrainer)

    cfg = {
        "run_name": "configurable_smoke",
        "model": {
            "encoder": "scratch_cnn",
            "encoder_kwargs": {"stage_widths": [8, 16, 16, 32]},
        },
        "data": {"image_size": 64},
        "train": {
            "output_dir": str(tmp_path / "checkpoints"),
            "epochs": 1,
            "optimizer": "sgd",
            "lr": 0.01,
            "scheduler": "none",
        },
    }
    checkpoint = cli._train_phase(
        cfg,
        None,
        None,
        None,
        {"num_classes": 2, "class_names": ["a", "b"]},
        torch.device("cpu"),
        0,
        1,
        None,
    )
    assert checkpoint == str(tmp_path / "checkpoints" / "best.pt")
    assert captured["full_config"]["model"]["encoder"] == "scratch_cnn"
    assert captured["metadata"]["architecture_summary"]["stage_widths"] == [8, 16, 16, 32]


def test_cli_help_lists_task_registry():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "src.cli", "train", "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--task" in result.stdout
    assert "classification" in result.stdout


# --- Task 1 tuning: trial score and resume -----------------------------------


def test_best_epoch_metrics_scores_the_best_epoch_not_the_last():
    import src.cli as cli

    history = {
        "val_acc": [0.10, 0.40, 0.35, 0.30],  # early stopping ran past the best
        "val_f1": [0.05, 0.38, 0.33, 0.29],
    }
    metrics = cli.best_epoch_metrics(history)
    assert metrics["val_acc"] == 0.40
    assert metrics["val_f1"] == 0.38  # same epoch as the best accuracy
    assert metrics["best_epoch"] == 2


def test_best_epoch_metrics_handles_an_empty_history():
    import src.cli as cli

    assert cli.best_epoch_metrics({})["val_acc"] == 0.0


def _run_fake_classification_tune(monkeypatch, tmp_path, fit_calls):
    """Run cmd_tune with fakes for data, model and trainer; record fit() calls."""
    import yaml

    import src.cli as cli

    class FakeTrainer:
        def __init__(self, model, train_loader, val_loader, train_cfg, tracker, **kwargs):
            self.output_dir = Path(train_cfg["output_dir"])

        def fit(self, resume_from=None):
            fit_calls.append((self.output_dir.name, resume_from))
            return {"val_acc": [0.2, 0.6, 0.5], "val_f1": [0.1, 0.55, 0.45]}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "build_dataloaders", lambda cfg: (None, None, None, {"num_classes": 2})
    )
    monkeypatch.setattr(cli, "reset_loader_seed", lambda loader, seed: None)
    monkeypatch.setattr(cli, "build_model", lambda cfg, n, device: object())
    monkeypatch.setattr(cli, "get_tracker", lambda cfg, task="classification": None)
    monkeypatch.setattr(cli, "Trainer", FakeTrainer)
    monkeypatch.setattr(cli, "_write_tuning_comparison", lambda *a, **k: None)

    base = {
        "run_name": "cls",
        "seed": 0,
        "data": {"batch_size": 4},
        "train": {"epochs": 150, "lr": 0.01},
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    tuning = {
        "base_config": "base.yaml",
        "budget": {"epochs": 3},
        "search": {"method": "grid", "output_dir": "tuning_out"},
        "search_space": {"train.lr": {"type": "categorical", "values": [0.01, 0.03]}},
    }
    (tmp_path / "tune.yaml").write_text(yaml.safe_dump(tuning))
    args = SimpleNamespace(config="tune.yaml", device="cpu")
    return cli.cmd_tune(args)


def test_classification_tune_records_the_best_epoch(monkeypatch, tmp_path):
    import csv

    fit_calls = []
    _run_fake_classification_tune(monkeypatch, tmp_path, fit_calls)
    with open(tmp_path / "tuning_out" / "grid_search_trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all(float(r["val_acc"]) == 0.6 for r in rows)
    assert all(float(r["val_f1"]) == 0.55 for r in rows)


def test_classification_tune_resumes_an_interrupted_trial(monkeypatch, tmp_path):
    # Trial 1 was interrupted: its checkpoint directory holds a last.pt.
    trial_dir = tmp_path / "outputs" / "checkpoints" / "cls_grid_t1"
    trial_dir.mkdir(parents=True)
    (trial_dir / "last.pt").write_bytes(b"")

    fit_calls = []
    _run_fake_classification_tune(monkeypatch, tmp_path, fit_calls)
    calls = dict(fit_calls)
    assert calls["cls_grid_t0"] is None  # never ran -> fresh start
    assert calls["cls_grid_t1"] == str(Path("outputs/checkpoints/cls_grid_t1/last.pt"))


def test_classification_tune_opens_distinct_mlflow_run_per_trial(monkeypatch, tmp_path):
    """Each trial must use its own MLflow run so param logging does not collide."""
    import yaml
    from mlflow.tracking import MlflowClient

    import src.cli as cli

    class FakeTrainer:
        def __init__(self, model, train_loader, val_loader, train_cfg, tracker, **kwargs):
            self.tracker = tracker

        def fit(self, resume_from=None):
            if self.tracker:
                self.tracker.log_metrics({"val_acc": 0.5}, step=1)
            return {"val_acc": [0.5], "val_f1": [0.4]}

    tracking_uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "build_dataloaders", lambda cfg: (None, None, None, {"num_classes": 2})
    )
    monkeypatch.setattr(cli, "reset_loader_seed", lambda loader, seed: None)
    monkeypatch.setattr(cli, "build_model", lambda cfg, n, device: object())
    monkeypatch.setattr(cli, "Trainer", FakeTrainer)
    monkeypatch.setattr(cli, "_write_tuning_comparison", lambda *a, **k: None)

    base = {
        "run_name": "cls",
        "seed": 0,
        "data": {"batch_size": 4},
        "train": {"epochs": 30, "lr": 0.01, "weight_decay": 0.001},
        "tracking": {
            "backend": "mlflow",
            "experiment": "tune-mlflow-test",
            "tracking_uri": tracking_uri,
        },
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    tuning = {
        "base_config": "base.yaml",
        "budget": {"epochs": 3},
        "search": {"method": "grid", "output_dir": "tuning_out"},
        "search_space": {"train.weight_decay": {"type": "categorical", "values": [0.0005, 0.002]}},
    }
    (tmp_path / "tune.yaml").write_text(yaml.safe_dump(tuning))

    results = cli.cmd_tune(SimpleNamespace(config="tune.yaml", device="cpu"))
    assert len(results) == 2

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("tune-mlflow-test")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 2
    assert {r.info.run_name for r in runs} == {"cls_grid_t0", "cls_grid_t1"}
    assert {r.data.params["train.weight_decay"] for r in runs} == {"0.0005", "0.002"}
