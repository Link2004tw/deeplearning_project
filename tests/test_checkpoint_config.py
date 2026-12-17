"""Tests for the configuration a checkpoint carries (src/utils/checkpoint_config.py)."""

from __future__ import annotations

import copy

import pytest

from src.utils.checkpoint_config import (
    checkpoint_config,
    load_state_dict,
    merge_checkpoint_config,
)


def test_merge_prefers_the_stored_model_and_data_sections():
    cfg = {
        "run_name": "from_the_file",
        "model": {"encoder": "resnet50", "decoder_kwargs": {"hidden_dim": 512}},
        "data": {"image_size": 224},
        "generation": {"beam_size": 1},
        "tracking": {"experiment": "cub200-captioning"},
    }
    stored = {
        "run_name": "trial_3",
        "model": {"encoder": "resnet50", "decoder_kwargs": {"hidden_dim": 256}},
        "data": {"image_size": 256},
        "generation": {"beam_size": 5},
        "tracking": {"experiment": "somewhere else"},
    }
    merged = merge_checkpoint_config(cfg, stored, verbose=False)

    # The architecture and the data come from the checkpoint ...
    assert merged["model"]["decoder_kwargs"]["hidden_dim"] == 256
    assert merged["data"]["image_size"] == 256
    assert merged["generation"]["beam_size"] == 5
    assert merged["run_name"] == "trial_3"
    # ... everything else stays with the command-line config ...
    assert merged["tracking"]["experiment"] == "cub200-captioning"
    # ... and the input is not modified.
    assert cfg["model"]["decoder_kwargs"]["hidden_dim"] == 512
    assert cfg["run_name"] == "from_the_file"


def test_merge_without_a_stored_config_returns_a_copy():
    cfg = {"model": {"encoder": "scratch_cnn"}}
    merged = merge_checkpoint_config(cfg, None, verbose=False)
    assert merged == cfg
    assert merged is not cfg


def test_merge_ignores_empty_sections():
    cfg = {"model": {"encoder": "scratch_cnn"}, "data": {"image_size": 224}}
    stored = {"model": None, "data": {"image_size": 224}}
    merged = merge_checkpoint_config(cfg, stored, verbose=False)
    assert merged["model"] == {"encoder": "scratch_cnn"}
    assert merged["data"]["image_size"] == 224


def test_checkpoint_config_reads_the_payload(tmp_path):
    import torch

    path = tmp_path / "best.pt"
    torch.save({"config": {"run_name": "unit"}, "model_state_dict": {}}, path)
    assert checkpoint_config(str(path)) == {"run_name": "unit"}
    assert checkpoint_config(str(tmp_path / "missing.pt")) is None


def test_checkpoint_config_of_a_file_without_a_config(tmp_path):
    import torch

    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": {}}, path)
    assert checkpoint_config(str(path)) is None


def test_a_mismatching_checkpoint_gives_a_readable_error():
    """A wrong config file must not end in a raw PyTorch shape error."""
    import torch

    model = torch.nn.Linear(4, 3)
    state = {"model_state_dict": {"weight": torch.zeros(3, 5), "bias": torch.zeros(3)}}

    with pytest.raises(RuntimeError) as excinfo:
        load_state_dict(model, state, "outputs/checkpoints/colorize_scratch/best.pt")

    message = str(excinfo.value)
    assert "colorize_scratch" in message
    assert "backfill_checkpoint_configs" in message
    # The original error is kept.
    assert "size mismatch" in message


def test_a_matching_checkpoint_is_loaded():
    import torch

    model = torch.nn.Linear(4, 3)
    state = {"model_state_dict": model.state_dict()}
    load_state_dict(model, state, "unused.pt")


def test_the_caption_trainer_stores_the_full_config(tmp_path):
    """The checkpoint has to describe the *model*, not only the training.

    A tuning trial can change the architecture (the decoder width); the
    checkpoint therefore carries the whole config, so that an evaluation
    rebuilds exactly the model that was trained.
    """
    import torch

    from src.data.captions import Vocabulary
    from src.models.captioning import build_captioning_model
    from src.training.caption_trainer import CaptionTrainer
    from tests.test_captioning import _FakeCaptionLoader

    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown", "a red bird"])
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
        verbose=False,
    )
    train_cfg = {
        "epochs": 1,
        "run_name": "unit",
        "output_dir": str(tmp_path / "caption"),
        "optimizer": "adam",
        "lr": 1e-3,
        "scheduler": "none",
        "progress": False,
    }
    full_config = {
        "run_name": "unit",
        "model": {"encoder": "scratch_cnn", "decoder_kwargs": {"hidden_dim": 32}},
        "data": {"image_size": 224},
        "train": train_cfg,
    }
    trainer = CaptionTrainer(
        model,
        _FakeCaptionLoader(vocab_size=len(vocab)),
        _FakeCaptionLoader(vocab_size=len(vocab)),
        train_cfg,
        vocab=vocab,
        full_config=full_config,
    )
    trainer.fit()

    checkpoint = torch.load(
        tmp_path / "caption" / "best.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["config"]["model"]["decoder_kwargs"]["hidden_dim"] == 32
    assert checkpoint["config"]["data"]["image_size"] == 224

    # The stored config is merged over the command-line config on evaluate.
    merged = merge_checkpoint_config(
        {"model": {"decoder_kwargs": {"hidden_dim": 512}}, "run_name": "other"},
        checkpoint["config"],
        verbose=False,
    )
    assert merged["model"]["decoder_kwargs"]["hidden_dim"] == 32


def test_the_colorization_trainer_stores_the_full_config(tmp_path):
    import torch

    from src.models import build_colorization_model
    from src.training.colorization_trainer import ColorizationTrainer
    from tests.test_colorization import _FakeColorLoader

    model = build_colorization_model("scratch_cnn", verbose=False)
    train_cfg = {
        "epochs": 1,
        "run_name": "unit",
        "output_dir": str(tmp_path / "colorize"),
        "optimizer": "adam",
        "lr": 1e-3,
        "scheduler": "none",
        "progress": False,
        "compute_ssim": False,
    }
    full_config = {
        "run_name": "unit",
        "model": {"encoder": "scratch_cnn"},
        "data": {"image_size": 224},
        "train": train_cfg,
    }
    trainer = ColorizationTrainer(
        model,
        _FakeColorLoader(),
        _FakeColorLoader(),
        train_cfg,
        ab_weights=torch.ones(4, 4),
        rebalance_bins=4,
        full_config=full_config,
    )
    trainer.fit()

    checkpoint = torch.load(
        tmp_path / "colorize" / "best.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["config"]["model"]["encoder"] == "scratch_cnn"
    assert checkpoint["config"]["data"]["image_size"] == 224


def test_a_trainer_without_the_full_config_still_saves_a_config(tmp_path):
    """Older checkpoints stored only the train section - they still work."""
    import torch

    from src.data.captions import Vocabulary
    from src.models.captioning import build_captioning_model
    from src.training.caption_trainer import CaptionTrainer
    from tests.test_captioning import _FakeCaptionLoader

    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown"])
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
        verbose=False,
    )
    trainer = CaptionTrainer(
        model,
        _FakeCaptionLoader(vocab_size=len(vocab)),
        _FakeCaptionLoader(vocab_size=len(vocab)),
        {
            "epochs": 1,
            "run_name": "unit",
            "output_dir": str(tmp_path / "caption"),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
        },
        vocab=vocab,
    )
    trainer.fit()

    checkpoint = torch.load(
        tmp_path / "caption" / "best.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["config"]["epochs"] == 1


def test_classification_trainer_can_store_the_full_run_config(tmp_path):
    """A configurable encoder must be recoverable from its checkpoint."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from src.training.trainer import Trainer

    images = torch.randn(8, 3, 16, 16)
    labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    model = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(3 * 16 * 16, 2)
    )
    train_cfg = {
        "epochs": 1,
        "optimizer": "sgd",
        "lr": 0.01,
        "scheduler": "none",
        "output_dir": str(tmp_path / "checkpoints"),
    }
    full_cfg = {
        "run_name": "configurable",
        "model": {"encoder": "scratch_cnn", "encoder_kwargs": {"feature_dim": 8}},
        "data": {"image_size": 128},
        "train": train_cfg,
    }
    trainer = Trainer(
        model,
        loader,
        loader,
        train_cfg,
        full_config=full_cfg,
        metadata={"architecture_summary": {"feature_dim": 8}},
    )
    trainer.fit()

    checkpoint = torch.load(
        tmp_path / "checkpoints" / "best.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["config"]["model"]["encoder"] == "scratch_cnn"
    assert checkpoint["config"]["data"]["image_size"] == 128
    assert checkpoint["metadata"]["architecture_summary"]["feature_dim"] == 8
