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
