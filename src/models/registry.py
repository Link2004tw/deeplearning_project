"""Encoder registry/factory: build_encoder(name, **kwargs)."""

from typing import Dict, Any
import torch.nn as nn
from .encoder import BaseEncoder
from .classifier import ImageClassifier


# Registry of encoder builders
_ENCODER_REGISTRY: Dict[str, callable] = {}


def register_encoder(name: str):
    """Decorator to register an encoder builder."""
    def decorator(fn):
        _ENCODER_REGISTRY[name] = fn
        return fn
    return decorator


def build_encoder(name: str, **kwargs) -> BaseEncoder:
    """
    Build an encoder by name.

    Args:
        name: Encoder name (e.g., "scratch_cnn", "resnet50", "efficientnet_b0").
        **kwargs: Arguments passed to the encoder constructor.

    Returns:
        BaseEncoder instance.
    """
    if name not in _ENCODER_REGISTRY:
        raise ValueError(f"Unknown encoder: {name}. Available: {list(_ENCODER_REGISTRY.keys())}")
    return _ENCODER_REGISTRY[name](**kwargs)


# Built-in encoders
@register_encoder("scratch_cnn")
def _build_scratch_cnn(
    feature_dim: int = 512,
    in_channels: int = 3,
    dropout: float = 0.3,
    pretrained: bool = False,
    stage_widths=None,
    blocks_per_stage=2,
    kernel_size: int = 3,
    activation: str = "relu",
    batch_norm: bool = True,
) -> BaseEncoder:
    """Build the configurable residual scratch CNN.

    ``pretrained`` is accepted and ignored: the scratch encoder has no
    pretrained weights, but a config that sets ``pretrained: false`` for every
    encoder (which is what the captioning config does) must not crash on it.
    The architecture arguments default to the published ResNet-8-style model.
    """
    from .scratch_cnn import ScratchCNN
    return ScratchCNN(
        feature_dim=feature_dim,
        in_channels=in_channels,
        dropout=dropout,
        stage_widths=stage_widths,
        blocks_per_stage=blocks_per_stage,
        kernel_size=kernel_size,
        activation=activation,
        batch_norm=batch_norm,
    )


@register_encoder("resnet18")
def _build_resnet18(
    feature_dim: int | None = None,
    pretrained: bool = True,
    freeze: str = "none",
    unfreeze_last_n: int = 1,
    unfreeze_blocks: int = 0,
    in_channels: int = 3,
) -> BaseEncoder:
    from .resnet import ResNetEncoder
    return ResNetEncoder(
        model_name="resnet18",
        feature_dim=feature_dim,
        pretrained=pretrained,
        freeze=freeze,
        unfreeze_last_n=unfreeze_last_n,
        unfreeze_blocks=unfreeze_blocks,
        in_channels=in_channels,
    )


@register_encoder("resnet50")
def _build_resnet50(
    feature_dim: int | None = None,
    pretrained: bool = True,
    freeze: str = "none",
    unfreeze_last_n: int = 1,
    unfreeze_blocks: int = 0,
    in_channels: int = 3,
) -> BaseEncoder:
    from .resnet import ResNetEncoder
    return ResNetEncoder(
        model_name="resnet50",
        feature_dim=feature_dim,
        pretrained=pretrained,
        freeze=freeze,
        unfreeze_last_n=unfreeze_last_n,
        unfreeze_blocks=unfreeze_blocks,
        in_channels=in_channels,
    )


@register_encoder("efficientnet_b0")
def _build_efficientnet_b0(feature_dim: int = 1280, pretrained: bool = True) -> BaseEncoder:
    from .efficientnet import EfficientNetEncoder
    return EfficientNetEncoder(feature_dim=feature_dim, pretrained=pretrained)