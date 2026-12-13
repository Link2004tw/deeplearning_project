"""Evaluation metrics for colorization (ADR-0014).

Metrics
-------
* ``psnr``  - peak signal-to-noise ratio on the reconstructed RGB image
  (data range 1.0). Higher is better; infinite for identical images.
* ``ssim``  - structural similarity on the reconstructed RGB image. Higher is
  better; 1.0 for identical images.
* ``l1_ab`` - mean absolute error on the scaled ``ab`` channels. Lower is
  better.

All three are computed on the *same* reconstruction path the model was
trained on: ``L`` (input) + predicted ``ab`` -> RGB. The ground truth RGB is
reconstructed from the ground-truth ``L``/``ab`` with the same conversion, so
both sides of every comparison carry the same conversion bias.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
from skimage.metrics import structural_similarity

from src.data.colorization import rebalanced_l1_loss, scaled_ab_to_rgb


def psnr(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, data_range: float = 1.0) -> float:
    """Mean PSNR over a batch of images in ``[0, 1]``.

    Args:
        pred_rgb: ``[B, 3, H, W]``.
        gt_rgb: ``[B, 3, H, W]``.
        data_range: dynamic range of the images (1.0 for ``[0, 1]``).

    Returns:
        Average PSNR in dB over the batch (``inf`` if every image matches).
    """
    mse = (pred_rgb - gt_rgb).pow(2).flatten(1).mean(dim=1)
    values = []
    for value in mse.tolist():
        if value <= 1e-12:
            values.append(float("inf"))
        else:
            values.append(10.0 * math.log10((data_range ** 2) / value))
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return float("inf")
    return float(sum(finite) / len(finite))


def ssim(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, data_range: float = 1.0) -> float:
    """Mean SSIM over a batch of images in ``[0, 1]``.

    Uses ``skimage.metrics.structural_similarity`` (the reference
    implementation) on each image separately.
    """
    pred_np = pred_rgb.detach().cpu().permute(0, 2, 3, 1).numpy()
    gt_np = gt_rgb.detach().cpu().permute(0, 2, 3, 1).numpy()
    scores = []
    for p, g in zip(pred_np, gt_np):
        scores.append(
            float(structural_similarity(g, p, channel_axis=-1, data_range=data_range))
        )
    return float(sum(scores) / len(scores)) if scores else 0.0


def l1_ab(pred_ab: torch.Tensor, gt_ab: torch.Tensor) -> float:
    """Mean absolute error on scaled ``ab`` channels."""
    return float((pred_ab - gt_ab).abs().mean().item())


@torch.no_grad()
def evaluate_colorization(
    model,
    loader,
    device,
    ab_weights: Optional[torch.Tensor] = None,
    bins: int = 10,
    compute_ssim: bool = True,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate a colorization model on a loader.

    Args:
        model: a ``ColorizationModel`` (anything callable with ``L``).
        loader: yields ``(L, ab)`` batches.
        device: torch device.
        ab_weights: optional class-rebalancing weight table; when given, the
            weighted training loss is reported as ``weighted_loss``.
        bins: bins per channel of the weight table.
        compute_ssim: set False to skip the (CPU-bound) SSIM computation.
        max_batches: optional cap, used by quick smoke evaluations.

    Returns:
        ``{"psnr", "ssim", "l1_ab", "weighted_loss", "n_samples"}``.
    """
    model.eval()
    device = torch.device(device)

    psnr_sum = 0.0
    ssim_sum = 0.0
    l1_sum = 0.0
    weighted_sum = 0.0
    count = 0

    for batch_idx, (lightness, ab) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        lightness = lightness.to(device, non_blocking=True)
        ab = ab.to(device, non_blocking=True)

        pred_ab = model(lightness)
        rgb_pred = scaled_ab_to_rgb(lightness, pred_ab)
        rgb_gt = scaled_ab_to_rgb(lightness, ab)

        batch_size = lightness.shape[0]
        psnr_sum += psnr(rgb_pred, rgb_gt) * batch_size
        l1_sum += l1_ab(pred_ab, ab) * batch_size
        if ab_weights is not None:
            weights = ab_weights.to(device)
            weighted_sum += float(
                rebalanced_l1_loss(pred_ab, ab, weights, bins=bins).item()
            ) * batch_size
        if compute_ssim:
            ssim_sum += ssim(rgb_pred, rgb_gt) * batch_size
        count += batch_size

    count = max(count, 1)
    metrics = {
        "psnr": psnr_sum / count,
        "ssim": (ssim_sum / count) if compute_ssim else float("nan"),
        "l1_ab": l1_sum / count,
        "n_samples": float(count),
    }
    if ab_weights is not None:
        metrics["weighted_loss"] = weighted_sum / count
    return metrics


@torch.no_grad()
def grayscale_baseline_metrics(loader, device, max_batches: Optional[int] = None) -> Dict[str, float]:
    """Metrics of the trivial baseline: copy the grayscale input as RGB.

    This is the floor any colorization model must beat.
    """
    device = torch.device(device)
    psnr_sum = 0.0
    ssim_sum = 0.0
    count = 0

    for batch_idx, (lightness, ab) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        lightness = lightness.to(device, non_blocking=True)
        ab = ab.to(device, non_blocking=True)
        gray = lightness.repeat(1, 3, 1, 1)
        rgb_gt = scaled_ab_to_rgb(lightness, ab)

        batch_size = lightness.shape[0]
        psnr_sum += psnr(gray, rgb_gt) * batch_size
        ssim_sum += ssim(gray, rgb_gt) * batch_size
        count += batch_size

    count = max(count, 1)
    return {
        "psnr": psnr_sum / count,
        "ssim": ssim_sum / count,
        "n_samples": float(count),
    }
