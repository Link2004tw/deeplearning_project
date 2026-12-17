"""Tests for the colorization pipeline (ADR-0002 through ADR-0014)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from skimage import color

from src.data.colorization import (
    AB_SCALE,
    L_SCALE,
    class_rebalance_weights,
    compute_ab_histogram,
    join_lab,
    lab_to_rgb,
    lookup_ab_weights,
    rebalanced_l1_loss,
    rgb_to_lab,
    scaled_ab_to_rgb,
    split_lab,
)
from src.evaluation.colorization import (
    grayscale_baseline_metrics,
    l1_ab,
    psnr,
    ssim,
)
from src.models import build_colorization_model
from src.models.unet_decoder import UnetDecoder
from src.training.colorization_trainer import ColorizationTrainer
from src.visualization.colorization import plot_colorization_grid


# ---------------------------------------------------------------------------
# Color space (G2)
# ---------------------------------------------------------------------------


def test_rgb_to_lab_matches_skimage():
    """Our torch conversion must agree with the skimage reference."""
    rng = np.random.default_rng(0)
    rgb = rng.random((3, 16, 16, 3)).astype(np.float32)
    ours = rgb_to_lab(torch.from_numpy(rgb).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    reference = color.rgb2lab(rgb)
    assert np.abs(ours - reference).max() < 1e-2


def test_lab_to_rgb_matches_skimage():
    """In-gamut Lab values must convert identically to the skimage reference."""
    rng = np.random.default_rng(1)
    rgb = rng.random((3, 16, 16, 3)).astype(np.float32)
    lab = color.rgb2lab(rgb)
    ours = lab_to_rgb(torch.from_numpy(lab).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    reference = color.lab2rgb(lab)
    assert np.abs(ours - reference).max() < 1e-2


def test_lab_round_trip_is_lossless():
    """RGB -> Lab -> RGB must return the original image (ADR-0009)."""
    rng = np.random.default_rng(2)
    rgb = rng.random((2, 24, 24, 3)).astype(np.float32)
    tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2)
    recovered = lab_to_rgb(rgb_to_lab(tensor)).permute(0, 2, 3, 1).numpy()
    assert np.abs(recovered - rgb).max() < 1e-3


def test_split_lab_uses_documented_scales():
    lab = torch.tensor([[[[50.0]], [[22.0]], [[-33.0]]]])
    lightness, ab = split_lab(lab)
    assert lightness.item() == pytest.approx(0.5)
    assert ab.flatten().tolist() == pytest.approx([22.0 / AB_SCALE, -33.0 / AB_SCALE])
    assert join_lab(lightness, ab).flatten().tolist() == pytest.approx([50.0, 22.0, -33.0])


def test_scaled_ab_to_rgb_uses_same_path():
    rgb = torch.rand(2, 3, 8, 8)
    lab = rgb_to_lab(rgb)
    lightness, ab = split_lab(lab)
    assert torch.allclose(scaled_ab_to_rgb(lightness, ab), rgb, atol=1e-3)


# ---------------------------------------------------------------------------
# Class rebalancing (ADR-0013)
# ---------------------------------------------------------------------------


def test_histogram_counts_land_in_right_bins():
    """Bin convention: index = floor((value + 1) / 2 * bins), clamped."""
    values = torch.tensor([[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]])
    histogram = compute_ab_histogram(values, bins=2)
    assert histogram.shape == (2, 2)
    assert histogram.sum() == 3
    assert histogram[0, 0] == 1  # a=-1 -> bin 0, b=-1 -> bin 0
    # a=+1 -> bin 1, b=+1 -> bin 1; the midpoint 0 also lands in the upper bin.
    assert histogram[1, 1] == 2
    assert histogram[0, 1] == 0
    assert histogram[1, 0] == 0


def test_rebalance_weights_favor_rare_colors():
    histogram = torch.tensor([[100.0, 1.0], [1.0, 1.0]])
    weights = class_rebalance_weights(histogram, gamma=0.5)
    assert weights[0, 0] < weights[0, 1]  # common bin weighs less
    assert weights.mean().item() == pytest.approx(1.0, abs=1e-5)


def test_uniform_histogram_gives_uniform_weights():
    histogram = torch.ones(4, 4)
    weights = class_rebalance_weights(histogram, gamma=0.5)
    assert torch.allclose(weights, torch.ones_like(weights), atol=1e-6)


def test_lookup_weights_returns_per_pixel_map():
    weights = torch.tensor([[0.5, 2.0], [1.0, 1.0]])
    ab = torch.tensor([[[[-1.0]], [[1.0]]]])  # a=-1 -> bin 0, b=+1 -> bin 1
    weight_map = lookup_ab_weights(ab, weights, bins=2)
    assert weight_map.shape == (1, 1, 1, 1)
    assert weight_map.item() == pytest.approx(2.0)


def test_rebalanced_loss_equals_weighted_l1():
    pred = torch.zeros(1, 2, 1, 1)
    target = torch.tensor([[[[0.5]], [[0.0]]]])
    weights = torch.tensor([[1.0, 3.0], [1.0, 1.0]])
    loss = rebalanced_l1_loss(pred, target, weights, bins=2)
    # per-pixel L1 = 0.25, weight for bin (a=0 -> bin 1, b=0 -> bin 1) = 1.0
    assert loss.item() == pytest.approx(0.25, abs=1e-6)


# ---------------------------------------------------------------------------
# Model (G3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "encoder_name,encoder_kwargs",
    [
        ("scratch_cnn", {"feature_dim": 512, "dropout": 0.0}),
        ("resnet50", {"pretrained": False}),
    ],
)
def test_colorization_model_output_shape(encoder_name, encoder_kwargs):
    model = build_colorization_model(
        encoder_name,
        encoder_kwargs=encoder_kwargs,
        verbose=False,
    )
    lightness = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        prediction = model(lightness)
    assert prediction.shape == (2, 2, 64, 64)


def test_colorization_model_preserves_input_resolution():
    model = build_colorization_model("scratch_cnn", verbose=False)
    for size in (64, 96, 128):
        with torch.no_grad():
            prediction = model(torch.rand(1, 1, size, size))
        assert prediction.shape[-2:] == (size, size)


def test_colorization_model_accepts_configurable_scratch_widths():
    model = build_colorization_model(
        "scratch_cnn",
        encoder_kwargs={
            "feature_dim": 64,
            "dropout": 0.0,
            "stage_widths": [16, 32, 64, 64],
            "blocks_per_stage": 1,
        },
        verbose=False,
    )
    assert model.encoder.stage_widths == (16, 32, 64, 64)
    with torch.no_grad():
        prediction = model(torch.rand(2, 1, 64, 64))
    assert prediction.shape == (2, 2, 64, 64)


def test_decoder_rejects_pooled_features():
    decoder = UnetDecoder(skip_channels=[8, 16, 32, 64], base_width=8)
    with pytest.raises(ValueError, match="4D stage feature maps"):
        decoder([torch.randn(1, 8), torch.randn(1, 16)])


def test_one_channel_resnet_conv1_is_channel_average():
    """ADR-0005: the 1-channel stem keeps the mean of the 3-channel weights."""
    from src.models.resnet import ResNetEncoder

    encoder = ResNetEncoder(model_name="resnet18", pretrained=False, in_channels=1)
    assert encoder.backbone.conv1.weight.shape[1] == 1

    three_channel = ResNetEncoder(model_name="resnet18", pretrained=False, in_channels=3)
    # Same seed -> same init; compare the mean of the 3-channel stem.
    torch.manual_seed(0)
    encoder_a = ResNetEncoder(model_name="resnet18", pretrained=False, in_channels=1)
    torch.manual_seed(0)
    encoder_b = ResNetEncoder(model_name="resnet18", pretrained=False, in_channels=3)
    assert torch.allclose(
        encoder_a.backbone.conv1.weight,
        encoder_b.backbone.conv1.weight.mean(dim=1, keepdim=True),
        atol=1e-6,
    )


def test_m1_checkpoint_loads_into_colorization_backbone():
    """ADR-0007: the M1 checkpoint initializes the ResNet50 backbone."""
    from pathlib import Path

    checkpoint = Path("outputs/checkpoints/resnet50_reg/best.pt")
    if not checkpoint.exists():
        pytest.skip("M1 checkpoint not available in this environment")

    from src.models.colorization import load_m1_encoder_weights
    from src.models import build_encoder

    encoder = build_encoder("resnet50", pretrained=False, in_channels=1)
    report = load_m1_encoder_weights(encoder, str(checkpoint), verbose=False)
    assert report["loaded_keys"] > 100
    assert not report["missing_keys"]


# ---------------------------------------------------------------------------
# Metrics (G4)
# ---------------------------------------------------------------------------


def test_psnr_of_identical_images_is_infinite():
    image = torch.rand(1, 3, 16, 16)
    assert psnr(image, image) == float("inf")


def test_psnr_matches_manual_formula():
    pred = torch.zeros(1, 3, 8, 8)
    gt = torch.full((1, 3, 8, 8), 0.5)
    mse = float(((pred - gt) ** 2).mean())
    expected = 10.0 * np.log10(1.0 / mse)
    assert psnr(pred, gt) == pytest.approx(expected, rel=1e-6)


def test_ssim_of_identical_images_is_one():
    image = torch.rand(2, 3, 32, 32)
    assert ssim(image, image) == pytest.approx(1.0, abs=1e-6)


def test_ssim_matches_skimage():
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(3)
    a = rng.random((32, 32, 3)).astype(np.float32)
    b = np.clip(a + rng.normal(0, 0.02, a.shape), 0, 1).astype(np.float32)
    ours = ssim(torch.from_numpy(b).permute(2, 0, 1)[None], torch.from_numpy(a).permute(2, 0, 1)[None])
    reference = structural_similarity(a, b, channel_axis=-1, data_range=1.0)
    assert ours == pytest.approx(reference, abs=1e-6)


def test_l1_ab_is_zero_for_identical():
    ab = torch.rand(2, 2, 8, 8)
    assert l1_ab(ab, ab) == 0.0


# ---------------------------------------------------------------------------
# Frozen normalization statistics (spike finding)
# ---------------------------------------------------------------------------


def test_frozen_norms_stay_in_eval_mode():
    """A frozen BatchNorm must not update its pretrained statistics."""
    import torch.nn as nn

    from src.training.norm_utils import set_frozen_norms_eval

    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
    for param in model[1].parameters():
        param.requires_grad_(False)
    model.train()
    set_frozen_norms_eval(model)
    assert not model[1].training

    trainable = nn.Sequential(nn.BatchNorm2d(4))
    trainable.train()
    set_frozen_norms_eval(trainable)
    assert trainable[0].training


def test_training_does_not_move_frozen_batchnorm_statistics(tmp_path):
    """The colorization trainer must leave a frozen backbone's BN stats alone."""
    import torch.nn as nn

    from src.training.norm_utils import set_frozen_norms_eval

    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
    for param in model[1].parameters():
        param.requires_grad_(False)
    before = model[1].running_mean.clone()
    model.train()
    set_frozen_norms_eval(model)
    model(torch.randn(8, 3, 16, 16))
    assert torch.allclose(model[1].running_mean, before)


# ---------------------------------------------------------------------------
# Trainer (G4)
# ---------------------------------------------------------------------------


class _FakeColorLoader:
    """Yields deterministic ``(L, ab)`` batches."""

    def __init__(self, batches=2, batch_size=2, size=32):
        self.batches = batches
        self.batch_size = batch_size
        self.size = size

    def __len__(self):
        return self.batches

    def __iter__(self):
        generator = torch.Generator().manual_seed(0)
        for _ in range(self.batches):
            lightness = torch.rand(self.batch_size, 1, self.size, self.size, generator=generator)
            ab = torch.rand(self.batch_size, 2, self.size, self.size, generator=generator) * 2 - 1
            yield lightness, ab


def test_colorization_trainer_runs_and_saves_checkpoints(tmp_path):
    model = build_colorization_model("scratch_cnn", verbose=False)
    weights = torch.ones(4, 4)
    trainer = ColorizationTrainer(
        model,
        _FakeColorLoader(),
        _FakeColorLoader(),
        {
            "epochs": 2,
            "run_name": "unit",
            "output_dir": str(tmp_path / "colorize"),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
            "compute_ssim": False,
            "early_stopping": {"monitor": "psnr", "mode": "max", "patience": 5},
        },
        ab_weights=weights,
        rebalance_bins=4,
    )
    history = trainer.fit()

    assert len(history["train_loss"]) == 2
    assert len(history["psnr"]) == 2
    assert (tmp_path / "colorize" / "best.pt").exists()
    assert (tmp_path / "colorize" / "last.pt").exists()

    checkpoint = torch.load(tmp_path / "colorize" / "best.pt", map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "epoch", "monitor", "config"):
        assert key in checkpoint


def test_best_checkpoint_tracks_highest_psnr(tmp_path):
    model = build_colorization_model("scratch_cnn", verbose=False)
    trainer = ColorizationTrainer(
        model,
        _FakeColorLoader(),
        _FakeColorLoader(),
        {
            "epochs": 2,
            "run_name": "unit",
            "output_dir": str(tmp_path / "colorize"),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
            "compute_ssim": False,
        },
    )
    history = trainer.fit()
    checkpoint = torch.load(tmp_path / "colorize" / "best.pt", map_location="cpu", weights_only=False)
    best_psnr = max(history["psnr"])
    assert checkpoint["metadata"]["psnr"] == pytest.approx(best_psnr, rel=1e-6)


def test_colorization_trainer_resumes_from_checkpoint(tmp_path):
    """An interrupted run continues instead of restarting (see the runner)."""
    model = build_colorization_model("scratch_cnn", verbose=False)
    output_dir = tmp_path / "colorize"
    trainer = ColorizationTrainer(
        model,
        _FakeColorLoader(),
        _FakeColorLoader(),
        {
            "epochs": 1,
            "run_name": "unit",
            "output_dir": str(output_dir),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
            "compute_ssim": False,
        },
    )
    trainer.fit()
    assert (output_dir / "last.pt").exists()

    resumed_model = build_colorization_model("scratch_cnn", verbose=False)
    resumed = ColorizationTrainer(
        resumed_model,
        _FakeColorLoader(),
        _FakeColorLoader(),
        {
            "epochs": 2,
            "run_name": "unit",
            "output_dir": str(output_dir),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
            "compute_ssim": False,
        },
    )
    history = resumed.fit(resume_from=str(output_dir / "last.pt"))
    # One epoch from the first run plus one from the resumed run.
    assert len(history["train_loss"]) == 2
    assert len(history["psnr"]) == 2


# ---------------------------------------------------------------------------
# Visualization (G4)
# ---------------------------------------------------------------------------


def test_colorization_grid_figure_has_three_rows(tmp_path):
    lightness = torch.rand(4, 1, 32, 32)
    ab = torch.rand(4, 2, 32, 32) * 2 - 1
    path = tmp_path / "grid.png"
    figure = plot_colorization_grid(lightness, ab, ab, n=4, save_path=str(path))
    assert path.exists()
    assert len(figure.axes) == 12  # 3 rows x 4 columns
