"""Reproducibility helpers.

Every run (training, evaluation, tuning trial) seeds Python, NumPy and Torch
from the config's ``seed:`` field so two runs of the same config produce the
same numbers - a requirement for a report that reports metrics.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = False) -> int:
    """Seed all random number generators we use.

    Args:
        seed: the seed value.
        deterministic: when True, also forces deterministic cuDNN kernels
            (slower, but reproducible bit for bit).

    Returns:
        The seed that was applied.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    return seed
