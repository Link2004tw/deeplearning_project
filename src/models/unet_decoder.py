from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.skip_projection = (
            nn.Identity()
            if skip_channels == in_channels
            else nn.Conv2d(skip_channels, in_channels, 1, bias=False)
        )
        self.block = ConvBlock(in_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        skip = self.skip_projection(skip)
        if skip.shape[-2:] != x.shape[-2:]:
            skip = F.interpolate(skip, size=x.shape[-2:], mode="nearest")
        return self.block(torch.cat([x, skip], dim=1))


class UnetDecoder(nn.Module):


    def __init__(
        self,
        skip_channels: Sequence[int],
        out_channels: int = 2,
        base_width: int = 64,
    ):
        super().__init__()
        if len(skip_channels) < 1:
            raise ValueError("UnetDecoder needs at least one encoder stage")
        self.skip_channels = list(skip_channels)
        self.out_channels = int(out_channels)
        self.base_width = int(base_width)

        n_stages = len(self.skip_channels)
        widths = [self.base_width * (2 ** level) for level in range(n_stages)]

        self.stem = ConvBlock(self.skip_channels[-1], widths[-1])
        self.up_blocks = nn.ModuleList(
            [
                UpBlock(widths[level], self.skip_channels[level - 1], widths[level - 1])
                for level in range(n_stages - 1, 0, -1)
            ]
        )
        self.final_width = widths[0]
        self.head = nn.Sequential(
            ConvBlock(self.final_width, self.base_width),
            nn.Conv2d(self.base_width, self.out_channels, 1),
        )

    def forward(
        self,
        features: List[torch.Tensor],
        output_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:

        if not features:
            raise ValueError("UnetDecoder received no feature maps")
        for f in features:
            if f.dim() != 4:
                raise ValueError(
                    "UnetDecoder expects 4D stage feature maps "
                    f"[B, C, H, W]; got shape {tuple(f.shape)}. "
                    "The encoder must implement feature_maps() (ADR-0008)."
                )

        x = self.stem(features[-1])
        for block, feature in zip(self.up_blocks, reversed(features[:-1])):
            x = block(x, feature)

        if output_size is None:
            output_size = (features[0].shape[-2] * 2, features[0].shape[-1] * 2)
        x = F.interpolate(x, size=output_size, mode="nearest")
        x = self.head(x)
        if x.shape[-2:] != tuple(output_size):
            x = F.interpolate(x, size=tuple(output_size), mode="nearest")
        return x
