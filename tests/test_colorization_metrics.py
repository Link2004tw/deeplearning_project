"""Metrics tested on cases with a KNOWN answer. No dataset needed."""
import pytest
import torch
import torch.nn as nn

from src.data.colorization_dataset import MEAN, STD
from src.evaluation.colorization_metrics import (
    evaluate_colorization, evaluate_gray_baseline, mae_per_image, psnr_per_image)


def test_identical_images():
    x = torch.rand(4, 3, 16, 16)
    assert torch.allclose(mae_per_image(x, x), torch.zeros(4))
    assert torch.allclose(psnr_per_image(x, x), torch.full((4,), 100.0))   # capped, not inf


def test_constant_offset_known_values():
    target = torch.full((2, 3, 8, 8), 0.5)
    pred = target + 0.1                                    # MAE = 0.1, MSE = 0.01 -> PSNR = 20 dB
    assert torch.allclose(mae_per_image(pred, target), torch.full((2,), 0.1), atol=1e-6)
    assert torch.allclose(psnr_per_image(pred, target), torch.full((2,), 20.0), atol=1e-4)


class _Constant(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x, self.value)


def test_evaluate_colorization_with_dummy_model():
    loader = [(torch.zeros(4, 3, 8, 8), torch.full((4, 3, 8, 8), 0.6))]
    out = evaluate_colorization(_Constant(0.5), loader, torch.device("cpu"))
    assert out["n_images"] == 4
    assert out["mae"] == pytest.approx(0.1, abs=1e-5) and out["psnr"] == pytest.approx(20.0, abs=1e-3)


def test_gray_baseline_is_perfect_on_a_gray_target():
    g = torch.rand(3, 1, 8, 8).repeat(1, 3, 1, 1)           # a gray image as the target
    gray_input = (g - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    out = evaluate_gray_baseline([(gray_input, g)])
    assert out["mae"] == pytest.approx(0.0, abs=1e-5)
