"""Visualization for colorization: grayscale | prediction | ground truth grid.

Row layout:
    row 1 - grayscale input (L)
    row 2 - model prediction (reconstructed RGB)
    row 3 - ground truth (reconstructed RGB)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.colorization import scaled_ab_to_rgb


def _to_image(tensor: torch.Tensor) -> np.ndarray:
    """``[C, H, W]`` float tensor in ``[0, 1]`` -> ``[H, W, C]`` uint8-ish."""
    array = tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(array, 0.0, 1.0)


def plot_colorization_grid(
    lightness: torch.Tensor,
    ab_pred: torch.Tensor,
    ab_gt: torch.Tensor,
    n: int = 8,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
):
    """Build the grayscale | prediction | ground-truth figure.

    Args:
        lightness: ``[B, 1, H, W]`` input lightness.
        ab_pred: ``[B, 2, H, W]`` predicted scaled ``ab``.
        ab_gt: ``[B, 2, H, W]`` ground-truth scaled ``ab``.
        n: number of samples to show.
        save_path: optional path to save the figure.
        title: optional figure title.

    Returns:
        The matplotlib ``Figure``.
    """
    count = min(int(n), lightness.shape[0])
    if count <= 0:
        raise ValueError("plot_colorization_grid needs at least one sample")

    gray_images = [_to_image(lightness[i]) for i in range(count)]
    pred_images = [
        _to_image(scaled_ab_to_rgb(lightness[i : i + 1], ab_pred[i : i + 1])[0])
        for i in range(count)
    ]
    gt_images = [
        _to_image(scaled_ab_to_rgb(lightness[i : i + 1], ab_gt[i : i + 1])[0])
        for i in range(count)
    ]

    fig, axes = plt.subplots(3, count, figsize=(2.2 * count, 6.6), squeeze=False)
    for col in range(count):
        axes[0][col].imshow(gray_images[col], cmap="gray", vmin=0.0, vmax=1.0)
        axes[1][col].imshow(pred_images[col])
        axes[2][col].imshow(gt_images[col])
        for row in range(3):
            axes[row][col].set_xticks([])
            axes[row][col].set_yticks([])
    axes[0][0].set_ylabel("input (L)", fontsize=11)
    axes[1][0].set_ylabel("prediction", fontsize=11)
    axes[2][0].set_ylabel("ground truth", fontsize=11)
    if title:
        fig.suptitle(title)

    fig.tight_layout()
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig
