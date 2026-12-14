"""Captioning decoder with spatial attention (improvement round, ADR-0027).

Why a second decoder
--------------------
The round-1 decoder (ADR-0016) conditions the LSTM on a **single pooled
vector** - the average of the encoder's last feature map. That vector has to
carry every visual detail of the bird in 2048 numbers, and the decoder cannot
ask *where* something is. The literature's answer (Xu et al. 2015, "Show,
Attend and Tell"; Johnson et al. 2017, "Show, Adapt and Tell") is **spatial
attention**: the decoder looks at the encoder's feature map and picks the
regions it needs at every word.

This module adds that decoder as an **opt-in** alternative::

    model:
      decoder: lstm_attention

The original ``lstm`` decoder (src/models/captioning.py) is not touched, so
the round-1 checkpoints stay bit-identical and the round-1 results remain
reproducible (ADR-0027).

The decoder is a *global* soft attention decoder: at every step it computes
a distribution over the H x W positions of the feature map, and the context
vector is the weighted sum of the positions. The LSTM sees the previous word
and the context; the logits come from the joint state.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class SpatialAttentionCaptionDecoder(nn.Module):
    """LSTM decoder with global soft attention over the encoder's feature map.

    Args:
        vocab_size: size of the token vocabulary.
        embed_dim: token embedding width.
        hidden_dim: LSTM hidden width.
        num_layers: LSTM layers.
        dropout: dropout on the embedding, the attention and the output layer.
        feature_dim: number of channels of the encoder's feature map.
        feature_size: spatial size of the feature map (``(height, width)``).
        attention_dim: width of the attention space.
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
        feature_dim: int = 2048,
        feature_size: Tuple[int, int] = (7, 7),
        attention_dim: int = 512,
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
        self.feature_dim = int(feature_dim)
        self.feature_size = (int(feature_size[0]), int(feature_size[1]))
        self.attention_dim = int(attention_dim)
        self.pad_idx = int(pad_idx)
        self.sos_idx = int(sos_idx)
        self.eos_idx = int(eos_idx)
        self.max_len = int(max_len)

        self.embedding = nn.Embedding(
            self.vocab_size, self.embed_dim, padding_idx=self.pad_idx
        )
        # The encoder's map is projected into the attention space once; the
        # attention then runs over the K = H * W positions.
        self.feature_projection = nn.Conv2d(
            self.feature_dim, self.attention_dim, kernel_size=1
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.feature_size[0] * self.feature_size[1], self.attention_dim)
        )
        nn.init.normal_(self.position_embedding, std=0.01)

        self.lstm = nn.LSTM(
            self.embed_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        # Additive (Bahdanau-style) attention.
        self.att_h = nn.Linear(self.hidden_dim, self.attention_dim, bias=False)
        self.att_x = nn.Linear(self.attention_dim, self.attention_dim, bias=False)
        self.att_v = nn.Linear(self.attention_dim, 1, bias=False)
        # The image also seeds the LSTM's initial state.
        self.init_projection = nn.Linear(self.attention_dim, self.hidden_dim)
        self.combine = nn.Linear(self.hidden_dim + self.attention_dim, self.hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(self.hidden_dim, self.vocab_size)

    # ------------------------------------------------------------------
    # Features and attention
    # ------------------------------------------------------------------

    def project_features(self, features: torch.Tensor) -> torch.Tensor:
        """Project the encoder's map into the attention space.

        Args:
            features: ``[B, C, H, W]`` encoder feature map.

        Returns:
            ``[B, H * W, attention_dim]`` memory the attention reads from.
        """
        if features.dim() != 4:
            raise ValueError(
                "The attention decoder needs a 4D feature map [B, C, H, W]; "
                f"got shape {tuple(features.shape)}"
            )
        projected = self.feature_projection(features)  # [B, D, H, W]
        projected = projected.flatten(2).transpose(1, 2)  # [B, K, D]
        return projected + self.position_embedding[:, : projected.shape[1]]

    def initial_state(self, memory: torch.Tensor):
        """Seed the LSTM with the mean of the projected feature map."""
        summary = memory.mean(dim=1)  # [B, D]
        h0 = torch.tanh(self.init_projection(summary)).unsqueeze(0)  # [1, B, H]
        c0 = torch.zeros_like(h0)
        if self.num_layers > 1:
            h0 = h0.repeat(self.num_layers, 1, 1)
            c0 = c0.repeat(self.num_layers, 1, 1)
        return h0.contiguous(), c0.contiguous()

    def attend(
        self,
        hidden: torch.Tensor,
        memory: torch.Tensor,
        chunk_size: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Global soft attention over the feature map.

        Args:
            hidden: ``[B, H]`` (one step) or ``[B, T, H]`` (teacher forcing).
            memory: ``[B, K, D]`` projected feature map.
            chunk_size: how many time steps are attended to at once. The
                attention score tensor is ``[B, T, K, D]``, so it is built in
                chunks to keep the memory bounded.

        Returns:
            ``(context, alpha)`` with ``context`` ``[B, T, D]`` and ``alpha``
            ``[B, T, K]`` (the attention weights).
        """
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(1)  # [B, 1, H]
        steps = hidden.shape[1]
        contexts = []
        weights = []
        for start in range(0, steps, max(1, int(chunk_size))):
            hidden_chunk = hidden[:, start : start + chunk_size]  # [B, t, H]
            scores = self.att_v(
                torch.tanh(
                    self.att_h(hidden_chunk).unsqueeze(2)  # [B, t, 1, D]
                    + self.att_x(memory).unsqueeze(1)  # [B, 1, K, D]
                )
            )  # [B, t, K, 1]
            alpha = torch.softmax(scores.squeeze(-1), dim=-1)  # [B, t, K]
            context = torch.bmm(alpha, memory)  # [B, t, D]
            contexts.append(context)
            weights.append(alpha)
        context = torch.cat(contexts, dim=1)
        alpha = torch.cat(weights, dim=1)
        return context, alpha

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward pass.

        Args:
            features: ``[B, C, H, W]`` encoder feature maps.
            tokens: ``[B, T]`` input tokens (starting with ``<sos>``).

        Returns:
            ``[B, T, vocab_size]`` logits.
        """
        memory = self.project_features(features)  # [B, K, D]
        h0, c0 = self.initial_state(memory)
        embedded = self.embedding(tokens)  # [B, T, E]
        outputs, _ = self.lstm(embedded, (h0, c0))  # [B, T, H]
        context, _ = self.attend(outputs, memory)  # [B, T, D]
        combined = torch.tanh(self.combine(torch.cat([outputs, context], dim=-1)))
        return self.output(self.dropout(combined))

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        max_len: Optional[int] = None,
        beam_size: int = 1,
        length_norm_alpha: float = 1.0,
    ) -> torch.Tensor:
        """Decode captions (greedy by default, beam search on request).

        Args:
            features: ``[B, C, H, W]`` encoder feature maps.
            max_len: maximum generated length.
            beam_size: 1 = greedy decoding, > 1 = beam search (ADR-0026).
            length_norm_alpha: the beam score is divided by
                ``length ** length_norm_alpha``.

        Returns:
            ``[B, T]`` generated token ids (without the initial ``<sos>``).
        """
        max_len = int(max_len or self.max_len)
        self.eval()
        memory = self.project_features(features)
        h0, c0 = self.initial_state(memory)
        if int(beam_size) <= 1:
            return self._greedy_generate(memory, h0, c0, max_len)
        return self._beam_generate(
            memory,
            h0,
            c0,
            max_len=max_len,
            beam_size=int(beam_size),
            length_norm_alpha=float(length_norm_alpha),
        )

    def _step(self, memory: torch.Tensor, tokens: torch.Tensor, state):
        """One decoding step: the logits and the new LSTM state."""
        h, c = state
        embedded = self.embedding(tokens)
        outputs, (h, c) = self.lstm(embedded, (h, c))
        hidden = outputs[:, -1]
        context, _ = self.attend(hidden, memory)
        context = context.squeeze(1)  # [B, 1, D] -> [B, D]
        combined = torch.tanh(self.combine(torch.cat([hidden, context], dim=-1)))
        logits = self.output(self.dropout(combined))
        return logits, (h, c)

    @torch.no_grad()
    def _greedy_generate(
        self,
        memory: torch.Tensor,
        h0: torch.Tensor,
        c0: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:
        """Greedy decoding (the fallback when no beam search is requested)."""
        batch_size = memory.shape[0]
        device = memory.device
        state = (h0, c0)
        tokens = torch.full(
            (batch_size, 1), self.sos_idx, dtype=torch.long, device=device
        )
        generated: List[torch.Tensor] = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len):
            logits, state = self._step(memory, tokens, state)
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
            return torch.zeros(batch_size, 0, dtype=torch.long, device=device)
        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def _beam_generate(
        self,
        memory: torch.Tensor,
        h0: torch.Tensor,
        c0: torch.Tensor,
        max_len: int,
        beam_size: int = 5,
        length_norm_alpha: float = 1.0,
    ) -> torch.Tensor:
        """Batched beam search (same rules as the pooled decoder, ADR-0026).

        The score of a hypothesis is the sum of its token log-probabilities,
        divided by ``length ** length_norm_alpha``. Hypotheses that emit
        ``<eos>`` leave the beam and compete in the final choice.
        """
        batch_size = memory.shape[0]
        device = memory.device
        vocab_size = self.vocab_size

        # One image -> `beam_size` hypotheses.
        memory = (
            memory.unsqueeze(1)
            .expand(batch_size, beam_size, *memory.shape[1:])
            .reshape(batch_size * beam_size, *memory.shape[1:])
        )
        # The initial state is repeated the same way (image-major order).
        h = h0.unsqueeze(2).expand(-1, -1, beam_size, -1).reshape(
            h0.shape[0], batch_size * beam_size, self.hidden_dim
        )
        c = c0.unsqueeze(2).expand(-1, -1, beam_size, -1).reshape(
            c0.shape[0], batch_size * beam_size, self.hidden_dim
        )
        state = (h.contiguous(), c.contiguous())

        tokens = torch.full(
            (batch_size * beam_size, 1), self.sos_idx, dtype=torch.long, device=device
        )
        sequences = torch.zeros((batch_size * beam_size, 0), dtype=torch.long, device=device)
        scores = torch.full((batch_size, beam_size), float("-inf"), device=device)
        scores[:, 0] = 0.0

        # The best finished hypothesis per image (padded to `max_len`).
        best_scores = torch.full((batch_size,), float("-inf"), device=device)
        best_sequences = torch.full(
            (batch_size, max_len), self.pad_idx, dtype=torch.long, device=device
        )
        best_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)

        for step in range(max_len):
            logits, state = self._step(memory, tokens, state)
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
            h, c = state
            h = h[:, flat_beam, :].contiguous()
            c = c[:, flat_beam, :].contiguous()
            state = (h, c)

            sequences = torch.cat([sequences, new_token.reshape(-1, 1)], dim=1)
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

        return best_sequences


class AttentionCaptionModel(nn.Module):
    """Frozen encoder + attention decoder.

    The encoder produces the **spatial** feature map the decoder attends to;
    during captioning training only the decoder is trained (ADR-0015).
    """

    def __init__(self, encoder: nn.Module, decoder: SpatialAttentionCaptionDecoder, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad_(False)
            self.encoder.eval()

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Spatial feature maps for a batch of images: ``[B, C, H, W]``."""
        with torch.no_grad():
            maps = self.encoder.feature_maps(images)
            return maps[-1].float()

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return self.decoder(features, tokens)

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        max_len: Optional[int] = None,
        beam_size: int = 1,
        length_norm_alpha: float = 1.0,
    ) -> torch.Tensor:
        return self.decoder.generate(
            features,
            max_len=max_len,
            beam_size=beam_size,
            length_norm_alpha=length_norm_alpha,
        )


def build_attention_captioning_model(
    vocab_size: int,
    encoder_name: str = "resnet50",
    encoder_feature_dim: int = 2048,
    encoder_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint: Optional[str] = None,
    decoder_kwargs: Optional[Dict[str, Any]] = None,
    feature_shape: Optional[Sequence[int]] = None,
    verbose: bool = True,
) -> AttentionCaptionModel:
    """Build the attention captioning model.

    Args:
        vocab_size: size of the caption vocabulary.
        encoder_name: registered encoder name.
        encoder_feature_dim: width of the pooled encoder output (unused by the
            attention decoder, kept for a common signature).
        encoder_kwargs: extra kwargs for ``build_encoder``.
        checkpoint: M1 checkpoint whose encoder weights are loaded (ADR-0015).
        decoder_kwargs: extra kwargs for ``SpatialAttentionCaptionDecoder``.
        feature_shape: ``(channels, height, width)`` of the encoder's map.
        verbose: print a short summary.
    """
    from .registry import build_encoder
    from .colorization import load_m1_encoder_weights

    encoder_kwargs = dict(encoder_kwargs or {})
    if encoder_name != "scratch_cnn":
        encoder_kwargs.setdefault("pretrained", False)
    encoder = build_encoder(encoder_name, **encoder_kwargs)
    if checkpoint:
        load_m1_encoder_weights(encoder, checkpoint, verbose=verbose)
    for param in encoder.parameters():
        param.requires_grad_(False)

    if feature_shape is None:
        feature_shape = (encoder_feature_dim, 7, 7)
    channels, height, width = (int(v) for v in feature_shape)

    decoder_kwargs = dict(decoder_kwargs or {})
    decoder = SpatialAttentionCaptionDecoder(
        vocab_size=vocab_size,
        feature_dim=channels,
        feature_size=(height, width),
        **decoder_kwargs,
    )
    model = AttentionCaptionModel(encoder, decoder, freeze_encoder=True)
    if verbose:
        trainable = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
        print(
            f"  captioning model: {encoder_name} (frozen) + attention LSTM decoder "
            f"({channels}x{height}x{width} feature map, "
            f"{trainable / 1e6:.2f}M trainable params)"
        )
    return model
