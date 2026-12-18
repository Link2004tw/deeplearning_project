from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
from skimage.metrics import structural_similarity

from src.data.colorization import rebalanced_l1_loss, scaled_ab_to_rgb


def psnr(pred_rgb: torch.Tensor, gt_rgb: torch.Tensor, data_range: float = 1.0) -> float:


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

    pred_np = pred_rgb.detach().cpu().permute(0, 2, 3, 1).numpy()
    gt_np = gt_rgb.detach().cpu().permute(0, 2, 3, 1).numpy()
    scores = []
    for p, g in zip(pred_np, gt_np):
        scores.append(
            float(structural_similarity(g, p, channel_axis=-1, data_range=data_range))
        )
    return float(sum(scores) / len(scores)) if scores else 0.0


def l1_ab(pred_ab: torch.Tensor, gt_ab: torch.Tensor) -> float:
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
