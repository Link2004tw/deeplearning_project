"""Captioning model: frozen visual encoder + LSTM decoder (ADR-0015, ADR-0016).

The decoder consumes the encoder's pooled image vector, which is projected to
the LSTM's initial hidden/cell state. Training is teacher-forced
cross-entropy; inference is greedy decoding (ADR-0018).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
        beam_size: int = 1,
        length_norm_alpha: float = 1.0,
    ) -> torch.Tensor:
        """Decode captions (greedy by default, beam search on request).

        Args:
            image_feature: ``[B, D]`` image vectors.
            max_len: maximum generated length.
            beam_size: 1 = greedy decoding (ADR-0018), > 1 = beam search.
            length_norm_alpha: the beam score is divided by
                ``length ** length_norm_alpha`` (0 = no normalisation,
                1 = average log-probability per token).

        Returns:
            ``[B, T]`` generated token ids (without the initial ``<sos>``).
        """
        if int(beam_size) <= 1:
            return self._greedy_generate(image_feature, max_len=max_len)
        return self._beam_generate(
            image_feature,
            max_len=max_len,
            beam_size=int(beam_size),
            length_norm_alpha=float(length_norm_alpha),
        )

    @torch.no_grad()
    def _greedy_generate(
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

    @torch.no_grad()
    def _beam_generate(
        self,
        image_feature: torch.Tensor,
        max_len: Optional[int] = None,
        beam_size: int = 5,
        length_norm_alpha: float = 1.0,
    ) -> torch.Tensor:
        """Batched beam search.

        The score of a hypothesis is the sum of its token log-probabilities,
        divided by ``length ** length_norm_alpha`` (the usual length
        normalisation; ``alpha = 1`` is the average log-probability per
        token). Hypotheses that emit ``<eos>`` leave the beam and compete in
        the final choice.

        Args:
            image_feature: ``[B, D]`` image vectors.
            max_len: maximum generated length.
            beam_size: number of hypotheses kept per image.
            length_norm_alpha: exponent of the length normalisation.

        Returns:
            ``[B, T]`` generated token ids (without the initial ``<sos>``).
        """
        max_len = int(max_len or self.max_len)
        self.eval()
        batch_size, feature_dim = image_feature.shape
        device = image_feature.device
        vocab_size = self.vocab_size

        # One image -> `beam_size` hypotheses.
        features = (
            image_feature.unsqueeze(1)
            .expand(batch_size, beam_size, feature_dim)
            .reshape(batch_size * beam_size, feature_dim)
        )
        h, c = self.initial_state(features)
        tokens = torch.full(
            (batch_size * beam_size, 1),
            self.sos_idx,
            dtype=torch.long,
            device=device,
        )
        sequences = torch.zeros(
            (batch_size * beam_size, 0), dtype=torch.long, device=device
        )
        scores = torch.full((batch_size, beam_size), float("-inf"), device=device)
        scores[:, 0] = 0.0

        # The best finished hypothesis per image (padded to `max_len`).
        best_scores = torch.full((batch_size,), float("-inf"), device=device)
        best_sequences = torch.full(
            (batch_size, max_len), self.pad_idx, dtype=torch.long, device=device
        )
        best_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)

        for step in range(max_len):
            embedded = self.embedding(tokens)
            outputs, (h, c) = self.lstm(embedded, (h, c))
            logits = self.output(self.dropout(outputs[:, -1]))
            log_probs = torch.log_softmax(logits.float(), dim=-1).view(
                batch_size, beam_size, vocab_size
            )
            candidates = scores.unsqueeze(2) + log_probs  # [B, K, V]
            flat = candidates.view(batch_size, beam_size * vocab_size)
            top_scores, top_idx = flat.topk(2 * beam_size, dim=-1)
            top_beam = torch.div(top_idx, vocab_size, rounding_mode="floor")
            top_token = top_idx % vocab_size
            is_eos = top_token == self.eos_idx

            # Finished hypotheses compete with the normalised score.
            if length_norm_alpha:
                normalised = top_scores / float(step + 1) ** length_norm_alpha
            else:
                normalised = top_scores
            normalised = torch.where(
                is_eos, normalised, torch.full_like(normalised, float("-inf"))
            )
            candidate_best, candidate_pos = normalised.max(dim=1)
            candidate_beam = torch.div(candidate_pos, vocab_size, rounding_mode="floor")
            candidate_sequence = sequences.view(batch_size, beam_size, -1)[
                torch.arange(batch_size, device=device), candidate_beam
            ]
            improved = candidate_best > best_scores
            if bool(improved.any()):
                mask = improved.unsqueeze(1)
                padded = torch.full(
                    (batch_size, max_len), self.pad_idx, dtype=torch.long, device=device
                )
                padded[:, : candidate_sequence.shape[1]] = candidate_sequence
                best_sequences = torch.where(mask, padded, best_sequences)
                best_lengths = torch.where(
                    improved,
                    torch.full_like(best_lengths, candidate_sequence.shape[1]),
                    best_lengths,
                )
                best_scores = torch.where(improved, candidate_best, best_scores)

            # The surviving hypotheses (the <eos> ones leave the beam).
            alive_scores = torch.where(
                is_eos, torch.full_like(top_scores, float("-inf")), top_scores
            )
            new_scores, new_pos = alive_scores.topk(beam_size, dim=-1)
            # `new_pos` indexes the top-2K candidate list, so the beam and the
            # token of the survivor have to be gathered from it.
            new_beam = top_beam.gather(1, new_pos)
            new_token = top_token.gather(1, new_pos)

            # Reorder the LSTM state to follow the new beam order.
            flat_beam = (
                torch.arange(batch_size, device=device).unsqueeze(1) * beam_size + new_beam
            ).reshape(-1)
            h = h[:, flat_beam, :].contiguous()
            c = c[:, flat_beam, :].contiguous()

            sequences = torch.cat(
                [sequences, new_token.reshape(-1, 1)], dim=1
            )
            tokens = new_token.reshape(-1, 1)
            scores = new_scores

            if bool((best_scores > float("-inf")).all()):
                break

        # Images without a finished hypothesis keep their best alive beam.
        alive_best, alive_pos = scores.max(dim=1)
        alive_sequence = sequences.view(batch_size, beam_size, -1)[
            torch.arange(batch_size, device=device), alive_pos
        ]
        missing = best_scores <= float("-inf")
        if bool(missing.any()):
            mask = missing.unsqueeze(1)
            padded = torch.full(
                (batch_size, max_len), self.pad_idx, dtype=torch.long, device=device
            )
            padded[:, : alive_sequence.shape[1]] = alive_sequence
            best_sequences = torch.where(mask, padded, best_sequences)
            best_lengths = torch.where(
                missing,
                torch.full_like(best_lengths, alive_sequence.shape[1]),
                best_lengths,
            )

        # The sequences are padded to `max_len`; `_decode_ids` drops the
        # padding, so the padding is harmless here.
        return best_sequences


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
    def generate(
        self,
        image_feature: torch.Tensor,
        max_len: Optional[int] = None,
        beam_size: int = 1,
        length_norm_alpha: float = 1.0,
    ) -> torch.Tensor:
        return self.decoder.generate(
            image_feature,
            max_len=max_len,
            beam_size=beam_size,
            length_norm_alpha=length_norm_alpha,
        )


def build_captioning_model(
    vocab_size: int,
    encoder_name: str = "resnet50",
    encoder_feature_dim: int = 2048,
    encoder_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint: Optional[str] = None,
    decoder_kwargs: Optional[Dict[str, Any]] = None,
    decoder_type: str = "lstm",
    feature_shape: Optional[Sequence[int]] = None,
    verbose: bool = True,
) -> nn.Module:
    """Build the captioning model.

    Args:
        vocab_size: size of the caption vocabulary.
        encoder_name: registered encoder name.
        encoder_feature_dim: width of the pooled encoder output.
        encoder_kwargs: extra kwargs for ``build_encoder``.
        checkpoint: M1 checkpoint whose encoder weights are loaded (ADR-0015).
        decoder_kwargs: extra kwargs for the decoder.
        decoder_type: ``"lstm"`` (the round-1 decoder, ADR-0016) or
            ``"lstm_attention"`` (the attention decoder of the improvement
            round, ADR-0027).
        feature_shape: ``(channels, height, width)`` of the encoder's feature
            map; only the attention decoder needs it.
    """
    from .registry import build_encoder
    from .colorization import load_m1_encoder_weights

    if str(decoder_type).lower() in {"lstm_attention", "attention"}:
        from .captioning_attention import build_attention_captioning_model

        return build_attention_captioning_model(
            vocab_size=vocab_size,
            encoder_name=encoder_name,
            encoder_feature_dim=encoder_feature_dim,
            encoder_kwargs=encoder_kwargs,
            checkpoint=checkpoint,
            decoder_kwargs=decoder_kwargs,
            feature_shape=feature_shape,
            verbose=verbose,
        )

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
