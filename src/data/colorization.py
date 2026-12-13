"""Colorization data pipeline: RGB -> Lab -> (L, ab) pairs.

Single source of truth for color-space handling in the project (ADR-0009):
training, evaluation, visualization and single-image prediction all go through
the conversions here, so a mismatch between them is impossible by construction.

Conventions
-----------
* ``rgb_to_lab`` / ``lab_to_rgb`` operate on float tensors in ``[0, 1]`` with
  shape ``[B, 3, H, W]`` and use the sRGB D65 / 2-degree observer matrices, so
  they agree with ``skimage.color`` (the reference implementation used by the
  unit tests).
* Model-space scales (ADR-0009): ``L = L* / 100`` in ``[0, 1]`` and
  ``ab = ab* / 110`` in roughly ``[-1, 1]``.
* Batches are ``(L: [B, 1, H, W], ab: [B, 2, H, W])``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.load_data import get_class_names, load_data
from src.data.splits import make_split

# ---------------------------------------------------------------------------
# Scales
# ---------------------------------------------------------------------------

L_SCALE = 100.0
AB_SCALE = 110.0

# skimage's sRGB<->XYZ matrices (D65, 2-degree observer). Using the exact
# reference constants keeps our torch conversion within float tolerance of
# skimage.color, which the unit tests assert.
_RGB_TO_XYZ = (
    (0.412453, 0.357580, 0.180423),
    (0.212671, 0.715160, 0.072169),
    (0.019334, 0.119193, 0.950227),
)
_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)
_D65 = (0.95047, 1.0, 1.08883)
_DELTA = 6.0 / 29.0


def _as_tensor(matrix) -> torch.Tensor:
    return torch.tensor(matrix, dtype=torch.float32)


def _srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        torch.pow((rgb + 0.055) / 1.055, 2.4),
    )


def _linear_to_srgb(rgb: torch.Tensor) -> torch.Tensor:
    rgb = rgb.clamp(min=0.0)
    return torch.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * torch.pow(rgb, 1.0 / 2.4) - 0.055,
    )


def _rgb_to_xyz(rgb: torch.Tensor) -> torch.Tensor:
    """rgb: [..., 3, H, W] -> xyz: [..., 3, H, W]."""
    linear = _srgb_to_linear(rgb)
    matrix = _as_tensor(_RGB_TO_XYZ).to(linear.device, linear.dtype)
    return torch.einsum("ij,bjhw->bihw", matrix, linear)


def _xyz_to_rgb(xyz: torch.Tensor) -> torch.Tensor:
    matrix = _as_tensor(_XYZ_TO_RGB).to(xyz.device, xyz.dtype)
    return torch.einsum("ij,bjhw->bihw", matrix, xyz)


def _lab_f(t: torch.Tensor) -> torch.Tensor:
    delta3 = _DELTA ** 3
    return torch.where(
        t > delta3,
        torch.pow(t.clamp(min=0.0), 1.0 / 3.0),
        t / (3.0 * _DELTA ** 2) + 4.0 / 29.0,
    )


def _lab_f_inv(t: torch.Tensor) -> torch.Tensor:
    return torch.where(
        t > _DELTA,
        torch.pow(t, 3),
        3.0 * _DELTA ** 2 * (t - 4.0 / 29.0),
    )


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB in ``[0, 1]`` to CIE Lab.

    Args:
        rgb: ``[B, 3, H, W]`` (or ``[3, H, W]``) float tensor in ``[0, 1]``.

    Returns:
        Lab tensor with the same shape; ``L`` in ``[0, 100]``, ``a``/``b``
        roughly in ``[-128, 127]``.
    """
    squeeze = rgb.dim() == 3
    if squeeze:
        rgb = rgb.unsqueeze(0)
    xyz = _rgb_to_xyz(rgb)
    white = torch.tensor(_D65, dtype=xyz.dtype, device=xyz.device).view(1, 3, 1, 1)
    scaled = xyz / white
    f = _lab_f(scaled)
    fy, fx, fz = f[:, 1:2], f[:, 0:1], f[:, 2:3]
    lightness = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    lab = torch.cat([lightness, a, b], dim=1)
    return lab.squeeze(0) if squeeze else lab


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert CIE Lab back to RGB in ``[0, 1]`` (clipped)."""
    squeeze = lab.dim() == 3
    if squeeze:
        lab = lab.unsqueeze(0)
    lightness, a, b = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    fy = (lightness + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    white = torch.tensor(_D65, dtype=lab.dtype, device=lab.device).view(1, 3, 1, 1)
    xyz = torch.cat([_lab_f_inv(fx), _lab_f_inv(fy), _lab_f_inv(fz)], dim=1) * white
    rgb = _linear_to_srgb(_xyz_to_rgb(xyz)).clamp(0.0, 1.0)
    return rgb.squeeze(0) if squeeze else rgb


# ---------------------------------------------------------------------------
# Lab <-> model-space scaling
# ---------------------------------------------------------------------------


def split_lab(lab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split a Lab tensor into scaled ``(L, ab)`` (ADR-0009).

    ``L`` lands in ``[0, 1]``, ``ab`` in roughly ``[-1, 1]``.
    """
    lightness = lab[:, 0:1] / L_SCALE
    ab = lab[:, 1:3] / AB_SCALE
    return lightness, ab


def join_lab(lightness: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`split_lab`."""
    return torch.cat([lightness * L_SCALE, ab * AB_SCALE], dim=1)


def scaled_ab_to_rgb(lightness: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    """Reconstruct RGB in ``[0, 1]`` from scaled ``L``/``ab``."""
    return lab_to_rgb(join_lab(lightness, ab))


# ---------------------------------------------------------------------------
# Class rebalancing (ADR-0013)
# ---------------------------------------------------------------------------


def compute_ab_histogram(
    ab_values: torch.Tensor,
    bins: int = 10,
) -> torch.Tensor:
    """Joint 2-D histogram over scaled ``ab`` in ``[-1, 1]^2``.

    Args:
        ab_values: ``[N, 2]`` scaled ab values.
        bins: bins per channel.

    Returns:
        ``[bins, bins]`` count tensor, indexed ``[a_bin, b_bin]``.
    """
    if ab_values.numel() == 0:
        return torch.zeros(bins, bins)
    values = ab_values.detach().float().reshape(-1, 2).clamp(-1.0, 1.0)
    # Map [-1, 1] -> [0, bins-1] bin centres.
    idx = ((values + 1.0) / 2.0 * bins).floor().clamp(0, bins - 1).long()
    flat = idx[:, 0] * bins + idx[:, 1]
    counts = torch.bincount(flat, minlength=bins * bins).reshape(bins, bins)
    return counts


def class_rebalance_weights(
    histogram: torch.Tensor,
    gamma: float = 0.5,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Inverse-frequency weights per (a, b) bin, normalized to mean 1.

    Follows the class-rebalancing idea of Zhang et al. (SIGGRAPH 2016):
    rare colour combinations get a larger weight than dominant ones, so the
    model is not free to ignore saturated plumage just because it is rare in
    the training set.

    Args:
        histogram: ``[bins, bins]`` counts.
        gamma: exponent on the inverse frequency (0.5 = square-root).
        eps: additive smoothing before taking the inverse.

    Returns:
        ``[bins, bins]`` weights with mean 1.
    """
    counts = histogram.detach().float()
    if counts.sum() <= 0:
        return torch.ones_like(counts)
    freq = counts / counts.sum()
    weights = torch.pow(freq + eps, -gamma)
    weights = weights / weights.mean().clamp(min=1e-12)
    return weights


def lookup_ab_weights(
    ab: torch.Tensor,
    weights: torch.Tensor,
    bins: int = 10,
) -> torch.Tensor:
    """Per-pixel class-rebalancing weights for a scaled ``ab`` batch.

    Args:
        ab: ``[B, 2, H, W]`` scaled ab.
        weights: ``[bins, bins]`` weight table.
        bins: bins per channel.

    Returns:
        ``[B, 1, H, W]`` weight map.
    """
    bins_ = weights.shape[0]
    # The weight table lives on the CPU (it is built once from the dataset);
    # move it to the batch's device so the lookup works on GPU.
    weights = weights.to(ab.device)
    idx = ((ab.detach().clamp(-1.0, 1.0) + 1.0) / 2.0 * bins_).floor().clamp(0, bins_ - 1).long()
    flat = idx[:, 0] * bins_ + idx[:, 1]
    flat_weights = weights.reshape(-1)[flat]
    return flat_weights.unsqueeze(1)


def rebalanced_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    bins: int = 10,
) -> torch.Tensor:
    """Class-rebalanced L1 loss on scaled ``ab`` (ADR-0013)."""
    per_pixel = (pred - target).abs().mean(dim=1, keepdim=True)
    weight_map = lookup_ab_weights(target, weights, bins=bins)
    return (per_pixel * weight_map).mean()


# ---------------------------------------------------------------------------
# Dataset / dataloaders
# ---------------------------------------------------------------------------

DEFAULT_COLOR_AUG = {
    "crop_min_scale": 0.6,
    "flip_prob": 0.5,
    "rotation_deg": 15,
}

_EVAL_RESIZE_RATIO = 8 / 7


def get_colorization_train_transform(image_size: int = 224, aug: Optional[Dict] = None):
    """Geometric-only augmentation, applied *before* the Lab split (ADR-0010).

    Deliberately excludes color jitter and random erasing: those would either
    desaturate the target or destroy the correspondence between ``L`` and
    ``ab`` (the two halves of the same image).
    """
    aug = {**DEFAULT_COLOR_AUG, **(aug or {})}
    steps = [
        transforms.RandomResizedCrop(
            image_size, scale=(float(aug["crop_min_scale"]), 1.0)
        )
    ]
    if float(aug.get("flip_prob", 0.0)) > 0:
        steps.append(transforms.RandomHorizontalFlip(float(aug["flip_prob"])))
    if float(aug.get("rotation_deg", 0.0)) > 0:
        steps.append(transforms.RandomRotation(float(aug["rotation_deg"])))
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)


def get_colorization_eval_transform(image_size: int = 224):
    """Deterministic aspect-preserving resize + centre crop."""
    resize_to = int(round(image_size * _EVAL_RESIZE_RATIO))
    return transforms.Compose(
        [
            transforms.Resize(resize_to),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )


class ColorizationDataset(Dataset):
    """Wraps the HuggingFace CUB dataset; returns ``(L, ab)``.

    ``L`` is ``[1, H, W]`` in ``[0, 1]``, ``ab`` is ``[2, H, W]`` in roughly
    ``[-1, 1]``.
    """

    def __init__(self, hf_dataset, indices, transform=None):
        self.data = hf_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        row = self.data[self.indices[i]]
        image = row["image"].convert("RGB")
        if self.transform is not None:
            rgb = self.transform(image)
        else:
            rgb = transforms.ToTensor()(image)
        lab = rgb_to_lab(rgb.unsqueeze(0))
        lightness, ab = split_lab(lab)
        return lightness[0], ab[0]


def _histogram_cache_key(cfg: Dict) -> str:
    payload = json.dumps(
        {
            "root": cfg.get("root", "data/cub"),
            "image_size": cfg.get("image_size", 224),
            "val_split": cfg.get("val_split", 0.1),
            "seed": cfg.get("seed", 42),
            "subset": cfg.get("subset"),
            "bins": cfg.get("rebalance_bins", 10),
            "max_images": cfg.get("histogram_max_images", 1000),
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def build_ab_histogram(
    hf_dataset,
    indices: List[int],
    image_size: int,
    bins: int = 10,
    max_images: int = 1000,
    cache_dir: str = "outputs/cache/colorization",
    cache_key: Optional[str] = None,
) -> torch.Tensor:
    """Joint ab histogram over the *training* indices only (ADR-0011).

    Uses at most ``max_images`` evenly spaced samples so the cost does not
    grow with the dataset; the result is cached on disk because every tuning
    trial rebuilds the loaders.
    """
    cache_path = None
    if cache_key:
        cache_path = Path(cache_dir) / f"ab_histogram_{cache_key}.pt"
        if cache_path.exists():
            return torch.load(cache_path, map_location="cpu")

    transform = get_colorization_eval_transform(image_size)
    indices = list(indices)
    if max_images and len(indices) > max_images:
        step = len(indices) / float(max_images)
        indices = [indices[int(i * step)] for i in range(max_images)]

    dataset = ColorizationDataset(hf_dataset, indices, transform)
    collected = []
    for i in range(len(dataset)):
        _, ab = dataset[i]
        collected.append(ab.reshape(2, -1).T)
    values = torch.cat(collected, dim=0) if collected else torch.zeros(0, 2)
    histogram = compute_ab_histogram(values, bins=bins)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(histogram, cache_path)
    return histogram


def build_colorization_dataloaders(cfg: Dict):
    """Build train/val/test loaders for colorization.

    Args:
        cfg: the ``data:`` section of the YAML. Keys: ``root``, ``image_size``,
            ``batch_size``, ``num_workers``, ``val_split``, ``seed``,
            ``subset``, ``augmentation``, ``rebalance_bins``,
            ``rebalance_gamma``, ``histogram_max_images``.

    Returns:
        ``(train_loader, val_loader, test_loader, meta)``. Each batch is
        ``(L: [B, 1, H, W], ab: [B, 2, H, W])``. ``meta`` carries
        ``image_size``, ``num_classes``, ``class_names``, the ab histogram and
        the class-rebalancing weight table.
    """
    train_data, test_data = load_data(cfg.get("root", "data/cub"))
    size = int(cfg.get("image_size", 224))

    labels = list(train_data["label"])
    train_idx, val_idx = make_split(
        labels, cfg.get("val_split", 0.1), cfg.get("seed", 42)
    )

    if cfg.get("subset"):
        train_idx = train_idx[: int(cfg["subset"])]

    train_tf = get_colorization_train_transform(size, cfg.get("augmentation"))
    eval_tf = get_colorization_eval_transform(size)

    train_ds = ColorizationDataset(train_data, train_idx, train_tf)
    val_ds = ColorizationDataset(train_data, val_idx, eval_tf)
    test_ds = ColorizationDataset(test_data, range(len(test_data)), eval_tf)

    bs = int(cfg.get("batch_size", 16))
    nw = int(cfg.get("num_workers", 2))
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, bs, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, bs, shuffle=False, num_workers=nw, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, bs, shuffle=False, num_workers=nw, pin_memory=pin
    )

    bins = int(cfg.get("rebalance_bins", 10))
    gamma = float(cfg.get("rebalance_gamma", 0.5))
    histogram = build_ab_histogram(
        train_data,
        train_idx,
        size,
        bins=bins,
        max_images=int(cfg.get("histogram_max_images", 1000)),
        cache_key=_histogram_cache_key(cfg),
    )
    weights = class_rebalance_weights(histogram, gamma=gamma)

    class_names = get_class_names(train_data)
    meta = {
        "image_size": size,
        "num_classes": len(class_names),
        "class_names": class_names,
        "ab_histogram": histogram,
        "ab_weights": weights,
        "rebalance_bins": bins,
        "rebalance_gamma": gamma,
    }
    return train_loader, val_loader, test_loader, meta
