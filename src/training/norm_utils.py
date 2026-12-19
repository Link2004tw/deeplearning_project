from __future__ import annotations

import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm

_NORM_TYPES = (
    _BatchNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.GroupNorm,
    nn.LayerNorm,
)


def set_frozen_norms_eval(model: nn.Module, freeze_bn: bool = False) -> None:

    for module in model.modules():
        if not isinstance(module, _NORM_TYPES):
            continue
        has_trainable_params = any(p.requires_grad for p in module.parameters())
        if freeze_bn or not has_trainable_params:
            module.eval()
