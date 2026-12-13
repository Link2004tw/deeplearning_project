"""Scratch CNN encoder with residual connections for CUB-200 classification."""

from typing import List

import torch
import torch.nn as nn
from .encoder import BaseEncoder


class ResidualBlock(nn.Module):
    """Basic residual block with two 3x3 convs and a skip connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class ScratchCNN(BaseEncoder):
    """ResNet-style CNN trained from scratch for 200-class classification.

    Two residual blocks per stage (a "ResNet-8"-style depth). One block per
    stage hit a training-accuracy ceiling (~60%) once regularization fixed
    overfitting, so the extra block per stage adds capacity where it matters
    (the deeper, lower-resolution stages).
    """

    def __init__(
        self, feature_dim: int = 512, in_channels: int = 3, dropout: float = 0.3
    ):
        super().__init__(feature_dim=feature_dim)
        self.feature_dim = feature_dim

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64),
            ResidualBlock(64, 64),
        )
        self.layer2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
        )
        self.layer3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
        )
        self.layer4 = nn.Sequential(
            ResidualBlock(256, 512, stride=2),
            ResidualBlock(512, 512),
        )

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_maps(x)[-1]

    def feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Stage feature maps, shallow -> deep (ADR-0008).

        Returns the output of layer1..layer4 (post-activation): 56x56/64ch,
        28x28/128ch, 14x14/256ch and 7x7/512ch for a 224px input. The
        resolutions match ResNetEncoder's ladder, the channel counts do not,
        which is why the U-Net decoder projects each skip to a common width.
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
