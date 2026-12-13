"""Normalization-mode helpers shared by the Milestone 2 trainers.

BatchNorm updates its running mean/variance whenever the module is in train
mode - even when every parameter has ``requires_grad=False``. For a
pretrained backbone whose *input distribution changed* (our colorization
encoder consumes a single lightness channel instead of RGB) those statistics
drift away from the pretrained values within a few hundred steps and the
features degrade.

Milestone 2 measured this: with the ResNet50 colorization backbone, a
1-epoch run on 64 images scored 19.54 dB PSNR (BN statistics ~57% adapted)
while the same run on 512 images scored 11.27 dB (statistics ~99.9%
adapted) - i.e. more training made the model *worse*.

The rule below keeps the statistics of frozen norms at their pretrained
values while still letting trainable norms adapt.
"""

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
    """Put normalization layers in eval mode when their weights do not train.

    Norms without trainable parameters keep their (pretrained) running
    statistics; trainable norms keep updating them. ``freeze_bn=True``
    additionally freezes the statistics of every norm layer - only safe when
    the backbone itself is frozen.
    """
    for module in model.modules():
        if not isinstance(module, _NORM_TYPES):
            continue
        has_trainable_params = any(p.requires_grad for p in module.parameters())
        if freeze_bn or not has_trainable_params:
            module.eval()
