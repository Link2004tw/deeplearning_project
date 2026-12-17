"""One deterministic DataLoader factory for all project tasks.

Training augmentation uses Python and NumPy randomness in worker processes.
This module seeds those generators, seeds the shuffle sampler, and keeps the
options consistent for classification, colorization and captioning.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def seed_worker(worker_id: int) -> None:
    """Seed per-worker Python and NumPy RNGs from the worker base seed."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    collate_fn: Optional[Callable[[Any], Any]] = None,
    drop_last: bool = False,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    """Build a DataLoader with a seeded sampler and reproducible workers."""
    batch_size = int(batch_size)
    num_workers = int(num_workers)
    seed = int(seed)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    generator = torch.Generator()
    generator.manual_seed(seed)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=seed_worker,
        persistent_workers=num_workers > 0,
        collate_fn=collate_fn,
        drop_last=drop_last,
    )


def reset_loader_seed(loader: DataLoader, seed: int) -> None:
    """Reset a DataLoader's sampler RNG without rebuilding its dataset."""
    seed = int(seed)
    if loader.generator is None:
        loader.generator = torch.Generator()
    loader.generator.manual_seed(seed)
