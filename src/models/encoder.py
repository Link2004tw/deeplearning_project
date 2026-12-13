"""BaseEncoder stub for classification."""

from typing import List

import torch
import torch.nn as nn

class BaseEncoder(nn.Module):
    """Base encoder interface: forward -> features, feature_dim, cam_target_layer()."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Stage-wise feature maps, shallow -> deep.

        The default returns the single pooled feature vector so encoders that
        do not expose stage maps keep working unchanged (ADR-0008). Colorization
        encoders override this to return the spatial maps their U-Net decoder
        consumes as skip connections.

        Note the two contracts are deliberately different:
          * ``forward(x)``      -> pooled vector (classification, Grad-CAM,
                                   frozen captioning encoder)
          * ``feature_maps(x)`` -> list of stage maps (colorization skips)
        """
        return [self.forward(x)]

    def cam_target_layer(self) -> nn.Module:
        raise NotImplementedError

    @property
    def output_dim(self) -> int:
        return self.feature_dim