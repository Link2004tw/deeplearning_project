from typing import List

import torch
import torch.nn as nn

class BaseEncoder(nn.Module):

    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:

        return [self.forward(x)]

    def cam_target_layer(self) -> nn.Module:
        raise NotImplementedError

    @property
    def output_dim(self) -> int:
        return self.feature_dim
