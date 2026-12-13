"""Captioning model: frozen visual encoder + LSTM decoder (ADR-0015, ADR-0016).

The decoder consumes the encoder's pooled image vector, which is projected to
the LSTM's initial hidden/cell state. Training is teacher-forced
cross-entropy; inference is greedy decoding (ADR-0018).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


class CaptionDecoder(nn.Module):
    """LSTM decoder conditioned on a single image vector.

    Args:
        vocab_size: size of the token vocabulary.
        embed_dim: token embedding width.
        hidden_dim: LSTM hidden width.
        num_layers: LSTM layers.
        dropout: dropout on the embedding, the image projection and (for
            multi-layer LSTMs) between layers.
        image_feature_dim: width of the incoming image vector.
        pad_idx: index of the padding token (ignored by the loss).
        sos_idx / eos_idx: special token indices used by the decoder.
        max_len: default generation length.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.5,
        image_feature_dim: int = 2048,
        pad_idx: int = 0,
        sos_idx: int = 1,
        eos_idx: int = 2,
        max_len: int = 30,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.image_feature_dim = int(image_feature_dim)
        self.pad_idx = int(pad_idx)
        self.sos_idx = int(sos_idx)
        self.eos_idx = int(eos_idx)
        self.max_len = int(max_len)

        self.embedding = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=self.pad_idx)
        self.image_projection = nn.Sequential(
            nn.Linear(self.image_feature_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            self.embed_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(self.hidden_dim, self.vocab_size)

    def initial_state(self, image_feature: torch.Tensor):
        """Project the image vector into the LSTM's initial ``(h0, c0)``."""
        projected = self.image_projection(image_feature)  # [B, H]
        h0 = projected.unsqueeze(0)  # [1, B, H]
        c0 = torch.zeros_like(h0)
        if self.num_layers > 1:
            h0 = h0.repeat(self.num_layers, 1, 1)
            c0 = c0.repeat(self.num_layers, 1, 1)
        return h0.contiguous(), c0.contiguous()

    def forward(self, image_feature: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward pass.

        Args:
            image_feature: ``[B, D]`` image vectors.
            tokens: ``[B, T]`` input tokens (starting with ``<sos>``).

        Returns:
            ``[B, T, vocab_size]`` logits.
        """
        h0, c0 = self.initial_state(image_feature)
        embedded = self.embedding(tokens)
        outputs, _ = self.lstm(embedded, (h0, c0))
        return self.output(self.dropout(outputs))

    @torch.no_grad()
    def generate(
        self,
        image_feature: torch.Tensor,
        max_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy decoding (ADR-0018).

        Args:
            image_feature: ``[B, D]`` image vectors.
            max_len: maximum generated length.

        Returns:
            ``[B, T]`` generated token ids (without the initial ``<sos>``).
        """
        max_len = int(max_len or self.max_len)
        self.eval()
        h0, c0 = self.initial_state(image_feature)
        tokens = torch.full(
            (image_feature.shape[0], 1),
            self.sos_idx,
            dtype=torch.long,
            device=image_feature.device,
        )
        generated: List[torch.Tensor] = []
        finished = torch.zeros(image_feature.shape[0], dtype=torch.bool, device=image_feature.device)

        for _ in range(max_len):
            embedded = self.embedding(tokens)
            outputs, (h0, c0) = self.lstm(embedded, (h0, c0))
            logits = self.output(self.dropout(outputs[:, -1]))
            next_token = logits.argmax(dim=-1)
            next_token = torch.where(
                finished, torch.full_like(next_token, self.pad_idx), next_token
            )
            generated.append(next_token)
            finished = finished | (next_token == self.eos_idx)
            if bool(finished.all()):
                break
            tokens = next_token.unsqueeze(1)

        if not generated:
            return torch.zeros(image_feature.shape[0], 0, dtype=torch.long)
        return torch.stack(generated, dim=1)


class CaptionModel(nn.Module):
    """Frozen encoder + decoder.

    During captioning training only the decoder is trained; the encoder is
    used to build the embedding cache and to run inference on a new image.
    """

    def __init__(self, encoder: nn.Module, decoder: CaptionDecoder, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad_(False)
            self.encoder.eval()

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Pooled image features for a batch of images."""
        with torch.no_grad():
            return self.encoder(images).float()

    def forward(self, image_feature: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return self.decoder(image_feature, tokens)

    @torch.no_grad()
    def generate(self, image_feature: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
        return self.decoder.generate(image_feature, max_len=max_len)


def build_captioning_model(
    vocab_size: int,
    encoder_name: str = "resnet50",
    encoder_feature_dim: int = 2048,
    encoder_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint: Optional[str] = None,
    decoder_kwargs: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> CaptionModel:
    """Build the captioning model.

    Args:
        vocab_size: size of the caption vocabulary.
        encoder_name: registered encoder name.
        encoder_feature_dim: width of the pooled encoder output.
        encoder_kwargs: extra kwargs for ``build_encoder``.
        checkpoint: M1 checkpoint whose encoder weights are loaded (ADR-0015).
        decoder_kwargs: extra kwargs for ``CaptionDecoder``.
    """
    from .registry import build_encoder
    from .colorization import load_m1_encoder_weights

    encoder_kwargs = dict(encoder_kwargs or {})
    if encoder_name != "scratch_cnn":
        # The scratch encoder has no pretrained variant; the others default to
        # downloading ImageNet weights, which we do not want here (the M1
        # checkpoint provides the weights instead).
        encoder_kwargs.setdefault("pretrained", False)
    encoder = build_encoder(encoder_name, **encoder_kwargs)
    if checkpoint:
        load_m1_encoder_weights(encoder, checkpoint, verbose=verbose)
    for param in encoder.parameters():
        param.requires_grad_(False)

    decoder_kwargs = dict(decoder_kwargs or {})
    decoder = CaptionDecoder(
        vocab_size=vocab_size,
        image_feature_dim=encoder_feature_dim,
        **decoder_kwargs,
    )
    model = CaptionModel(encoder, decoder, freeze_encoder=True)
    if verbose:
        trainable = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
        print(
            f"  captioning model: {encoder_name} (frozen) + LSTM decoder "
            f"({trainable/1e6:.2f}M trainable params)"
        )
    return model
