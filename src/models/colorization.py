from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .encoder import BaseEncoder
from .registry import build_encoder
from .unet_decoder import UnetDecoder


def _strip_encoder_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefix = "encoder."
    if not any(k.startswith(prefix) for k in state_dict):
        return dict(state_dict)
    return {
        key[len(prefix):]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }


def load_m1_encoder_weights(
    encoder: BaseEncoder,
    checkpoint_path: str,
    verbose: bool = True,
) -> Dict[str, Any]:


    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Backbone checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    encoder_state = _strip_encoder_prefix(state_dict)

    target = encoder.state_dict()
    adapted: Dict[str, torch.Tensor] = {}
    for key, value in encoder_state.items():
        if key in target and target[key].shape != value.shape:
            if key.endswith("conv1.weight") and value.dim() == 4 and target[key].dim() == 4:
                value = value.mean(dim=1, keepdim=True)
                if value.shape == target[key].shape:
                    adapted[key] = value
                    continue
        adapted[key] = value

    missing, unexpected = encoder.load_state_dict(adapted, strict=False)
    report = {
        "checkpoint": str(path),
        "loaded_keys": len(adapted),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
    if verbose:
        print(
            f"  loaded backbone weights from {path} "
            f"({len(adapted)} tensors, {len(missing)} missing, "
            f"{len(unexpected)} unexpected)"
        )
    return report


def probe_skip_channels(
    encoder: BaseEncoder,
    in_channels: int = 1,
    probe_size: int = 64,
) -> List[int]:

    was_training = encoder.training
    encoder.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, in_channels, probe_size, probe_size)
        maps = encoder.feature_maps(dummy)
    encoder.train(was_training)
    channels = []
    for f in maps:
        if f.dim() != 4:
            raise ValueError(
                "encoder.feature_maps() must return 4D stage maps for colorization; "
                f"got shape {tuple(f.shape)}"
            )
        channels.append(int(f.shape[1]))
    return channels


class ColorizationModel(nn.Module):

    def __init__(self, encoder: BaseEncoder, decoder: UnetDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:

        if lightness.dim() != 4:
            raise ValueError(
                f"Expected lightness of shape [B, 1, H, W]; got {tuple(lightness.shape)}"
            )
        features = self.encoder.feature_maps(lightness)
        return self.decoder(features, output_size=lightness.shape[-2:])


def build_colorization_model(
    encoder_name: str = "resnet50",
    decoder: str = "unet",
    in_channels: int = 1,
    encoder_kwargs: Optional[Dict[str, Any]] = None,
    decoder_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint: Optional[str] = None,
    verbose: bool = True,
) -> ColorizationModel:

    if decoder != "unet":
        raise ValueError(f"Unknown decoder: {decoder}. Available: ['unet']")

    encoder_kwargs = dict(encoder_kwargs or {})
    encoder_kwargs["in_channels"] = int(in_channels)
    encoder = build_encoder(encoder_name, **encoder_kwargs)

    if checkpoint:
        load_m1_encoder_weights(encoder, checkpoint, verbose=verbose)

    skip_channels = probe_skip_channels(encoder, in_channels=int(in_channels))
    decoder_kwargs = dict(decoder_kwargs or {})
    decoder_kwargs.setdefault("base_width", 64)
    decoder_module = UnetDecoder(skip_channels, out_channels=2, **decoder_kwargs)

    model = ColorizationModel(encoder, decoder_module)
    if verbose:
        total = sum(p.numel() for p in model.parameters())
        print(
            f"  colorization model: {encoder_name} + unet "
            f"(skips={skip_channels}, {total/1e6:.1f}M params)"
        )
    return model
