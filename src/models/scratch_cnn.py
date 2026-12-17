"""Scratch CNN encoder with residual connections for CUB-200 classification."""

from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from .encoder import BaseEncoder

_ACTIVATIONS = ("relu", "gelu", "leaky_relu")


def _make_activation(name: str) -> nn.Module:
    """Build one of the supported residual-block activations."""
    name = str(name).lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    raise ValueError(
        f"Unknown activation: {name}. Use one of: {', '.join(_ACTIVATIONS)}"
    )


class ResidualBlock(nn.Module):
    """Basic residual block with two convolutions and a skip connection.

    The defaults reproduce the original 3x3, batch-norm, ReLU block exactly;
    kernel size, activation and normalisation are configurable for architecture
    searches without changing the published default state-dict layout.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
        activation: str = "relu",
        batch_norm: bool = True,
    ):
        super().__init__()
        kernel_size = int(kernel_size)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.kernel_size = kernel_size
        self.activation_name = str(activation).lower()
        self.batch_norm = bool(batch_norm)
        padding = kernel_size // 2

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels) if self.batch_norm else nn.Identity()
        self.activation1 = _make_activation(self.activation_name)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels) if self.batch_norm else nn.Identity()
        self.activation2 = _make_activation(self.activation_name)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            layers = [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    1,
                    stride=stride,
                    bias=False,
                )
            ]
            if self.batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            self.downsample = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.activation1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.activation2(out)


class ScratchCNN(BaseEncoder):
    """ResNet-style CNN trained from scratch for 200-class classification.

    The default is a ResNet-8-style network: two residual blocks in each of
    four stages with widths 64/128/256/512. One block per stage hit a
    training-accuracy ceiling (~60%) once regularization fixed overfitting, so
    the extra block per stage adds capacity where it matters.

    Stage widths, per-stage depth, kernel size, activation and batch
    normalization are configurable for architecture experiments. The defaults
    preserve the original state-dict keys and tensor shapes, so existing
    checkpoints load without migration.
    """

    DEFAULT_STAGE_WIDTHS = (64, 128, 256, 512)

    def __init__(
        self,
        feature_dim: int = 512,
        in_channels: int = 3,
        dropout: float = 0.3,
        stage_widths: Optional[Sequence[int]] = None,
        blocks_per_stage: Union[int, Sequence[int]] = 2,
        kernel_size: int = 3,
        activation: str = "relu",
        batch_norm: bool = True,
    ):
        super().__init__(feature_dim=feature_dim)
        self.feature_dim = feature_dim
        self.in_channels = int(in_channels)
        self.kernel_size = int(kernel_size)
        self.activation_name = str(activation).lower()
        self.batch_norm = bool(batch_norm)

        if self.in_channels < 1:
            raise ValueError("in_channels must be at least 1")
        if self.activation_name not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation: {activation}. Use one of: "
                + ", ".join(_ACTIVATIONS)
            )

        widths = tuple(int(width) for width in (
            self.DEFAULT_STAGE_WIDTHS if stage_widths is None else stage_widths
        ))
        if len(widths) != 4:
            raise ValueError("stage_widths must contain exactly four stage widths")
        if any(width < 1 for width in widths):
            raise ValueError("stage widths must be positive")

        if isinstance(blocks_per_stage, int):
            blocks = [int(blocks_per_stage)] * 4
        else:
            blocks = [int(count) for count in blocks_per_stage]
        if len(blocks) != 4:
            raise ValueError("blocks_per_stage must contain exactly four counts")
        if any(count < 1 for count in blocks):
            raise ValueError("blocks_per_stage values must be at least 1")

        self.stage_widths = widths
        self.blocks_per_stage = tuple(blocks)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(widths[0]) if self.batch_norm else nn.Identity(),
            _make_activation(self.activation_name),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.layer1 = self._make_stage(
            widths[0], widths[0], blocks[0], stride=1
        )
        self.layer2 = self._make_stage(
            widths[0], widths[1], blocks[1], stride=2
        )
        self.layer3 = self._make_stage(
            widths[1], widths[2], blocks[2], stride=2
        )
        self.layer4 = self._make_stage(
            widths[2], widths[3], blocks[3], stride=2
        )

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(widths[-1], feature_dim),
            _make_activation(self.activation_name),
            nn.Dropout(dropout),
        )

    def _make_stage(
        self,
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int,
    ) -> nn.Sequential:
        stage = []
        for block_index in range(int(blocks)):
            stage.append(
                ResidualBlock(
                    in_channels if block_index == 0 else out_channels,
                    out_channels,
                    stride=stride if block_index == 0 else 1,
                    kernel_size=self.kernel_size,
                    activation=self.activation_name,
                    batch_norm=self.batch_norm,
                )
            )
        return nn.Sequential(*stage)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_maps(x)[-1]

    def feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Stage feature maps, shallow -> deep (ADR-0008).

        Returns the output of layer1..layer4 (post-activation). For the
        default architecture and a 224px input these are 56x56/64ch,
        28x28/128ch, 14x14/256ch and 7x7/512ch. The resolutions match
        ResNetEncoder's ladder; the U-Net decoder projects each skip to a
        common width, so configurable stage widths need no decoder rewrite.
        """
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f1, f2, f3, f4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.dropout(x)
        return self.head(x)

    def cam_target_layer(self) -> nn.Module:
        """Last convolutional layer for Grad-CAM.

        The final residual block is not itself a conv layer, so hook the
        block's conv2 — same convention as ResNetEncoder.cam_target_layer.
        """
        return self.layer4[-1].conv2

    def architecture_summary(self) -> Dict[str, object]:
        """Configurable architecture details for logs, checkpoints and MLflow."""
        return {
            "stage_widths": list(self.stage_widths),
            "blocks_per_stage": list(self.blocks_per_stage),
            "kernel_size": self.kernel_size,
            "activation": self.activation_name,
            "batch_norm": self.batch_norm,
            "feature_dim": self.feature_dim,
            "dropout": float(self.dropout.p),
            "num_params": int(sum(parameter.numel() for parameter in self.parameters())),
        }
