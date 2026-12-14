"""Tests for the improvement round (ADR-0027).

Covers the attention decoder, the spatial feature cache, the label-smoothing
knob and the collection of the improvement-round candidates.
"""

from __future__ import annotations

import csv
import json

import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.data.captioning import (
    extract_feature_maps,
    load_or_build_feature_maps,
)
from src.models.captioning import build_captioning_model
from src.models.captioning_attention import (
    AttentionCaptionModel,
    SpatialAttentionCaptionDecoder,
    build_attention_captioning_model,
)
from src.training.caption_trainer import CaptionTrainer
from src.tuning.selection import collect_candidates


# ---------------------------------------------------------------------------
# Attention decoder
# ---------------------------------------------------------------------------


def _decoder(vocab_size: int = 12, feature_dim: int = 8, size: int = 4) -> SpatialAttentionCaptionDecoder:
    return SpatialAttentionCaptionDecoder(
        vocab_size=vocab_size,
        embed_dim=8,
        hidden_dim=16,
        dropout=0.0,
        feature_dim=feature_dim,
        feature_size=(size, size),
        attention_dim=8,
    )


def test_attention_decoder_forward_shape():
    decoder = _decoder()
    features = torch.randn(3, 8, 4, 4)
    tokens = torch.randint(1, 12, (3, 7))
    logits = decoder(features, tokens)
    assert logits.shape == (3, 7, 12)


def test_attention_decoder_needs_a_feature_map():
    decoder = _decoder()
    with pytest.raises(ValueError):
        decoder(torch.randn(3, 8), torch.randint(1, 12, (3, 7)))


def test_attention_weights_are_a_distribution():
    decoder = _decoder()
    memory = decoder.project_features(torch.randn(2, 8, 4, 4))
    hidden = torch.randn(2, 16)
    context, alpha = decoder.attend(hidden, memory)
    assert alpha.shape == (2, 1, 16)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(2, 1), atol=1e-5)
    assert context.shape == (2, 1, 8)


def test_attention_context_is_a_convex_combination_of_the_memory():
    """The context must be a weighted average of the feature map."""
    decoder = _decoder()
    features = torch.randn(2, 8, 4, 4)
    memory = decoder.project_features(features)
    hidden = torch.randn(2, 16)
    context, alpha = decoder.attend(hidden, memory)
    expected = torch.bmm(alpha, memory)
    assert torch.allclose(context, expected, atol=1e-6)


def test_attention_greedy_generation_is_deterministic():
    decoder = _decoder()
    decoder.eval()
    features = torch.randn(2, 8, 4, 4)
    first = decoder.generate(features, max_len=6)
    second = decoder.generate(features, max_len=6)
    assert torch.equal(first, second)
    assert first.shape[0] == 2
    assert first.shape[1] <= 6


def test_attention_beam_search_returns_finished_hypotheses():
    decoder = _decoder()
    decoder.eval()
    features = torch.randn(4, 8, 4, 4)
    for beam_size in (1, 3, 5):
        out = decoder.generate(features, max_len=10, beam_size=beam_size)
        assert out.shape[0] == 4
        assert out.shape[1] <= 10
        assert int((out == decoder.eos_idx).sum()) == 0


def test_attention_beam_is_at_least_as_good_as_greedy():
    """ADR-0026: without length normalisation the beam maximises the score."""
    torch.manual_seed(0)
    decoder = _decoder()
    decoder.eval()
    features = torch.randn(3, 8, 4, 4)

    def total_log_prob(sequences):
        total = torch.zeros(sequences.shape[0])
        for row in range(sequences.shape[0]):
            tokens = [decoder.sos_idx]
            for token in sequences[row].tolist():
                if token in (decoder.pad_idx, decoder.eos_idx):
                    break
                tokens.append(token)
            token_tensor = torch.tensor([tokens])
            with torch.no_grad():
                logits = decoder(features[row : row + 1], token_tensor).float()
            log_probs = torch.log_softmax(logits[0], dim=-1)
            for step in range(1, token_tensor.shape[1]):
                total[row] += log_probs[step - 1, token_tensor[0, step]]
        return total

    greedy = decoder.generate(features, max_len=8, beam_size=1)
    beam = decoder.generate(features, max_len=8, beam_size=4, length_norm_alpha=0.0)
    for row in range(3):
        greedy_score = float(total_log_prob(greedy[row : row + 1])[0])
        beam_score = float(total_log_prob(beam[row : row + 1])[0])
        assert beam_score >= greedy_score - 1e-4


def test_build_captioning_model_selects_the_attention_decoder():
    model = build_captioning_model(
        vocab_size=40,
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 8, "hidden_dim": 16, "attention_dim": 8},
        decoder_type="lstm_attention",
        feature_shape=(8, 4, 4),
        verbose=False,
    )
    assert isinstance(model, AttentionCaptionModel)
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())


def test_build_captioning_model_keeps_the_round1_decoder_by_default():
    from src.models.captioning import CaptionModel

    model = build_captioning_model(
        vocab_size=40,
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 8, "hidden_dim": 16},
        verbose=False,
    )
    assert isinstance(model, CaptionModel)
    assert not isinstance(model, AttentionCaptionModel)


def test_attention_model_encodes_spatial_maps():
    model = build_attention_captioning_model(
        vocab_size=20,
        encoder_name="scratch_cnn",
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 8, "hidden_dim": 16, "attention_dim": 8},
        feature_shape=(512, 7, 7),
        verbose=False,
    )
    maps = model.encode_image(torch.randn(2, 3, 64, 64))
    assert maps.dim() == 4
    assert maps.shape[0] == 2


# ---------------------------------------------------------------------------
# Spatial feature cache
# ---------------------------------------------------------------------------


class _FakeMapEncoder(nn.Module):
    """Encoder stub that returns a fixed-size feature map."""

    def __init__(self, channels: int = 8, size: int = 4):
        super().__init__()
        self.channels = channels
        self.size = size

    def forward(self, x):
        return torch.zeros(x.shape[0], self.channels)

    def feature_maps(self, x):
        return [torch.zeros(x.shape[0], self.channels, self.size, self.size)]


class _ImageRow(dict):
    """A dataset row that supports both ``row["image"]`` and ``row.image``."""

    def __init__(self, image):
        super().__init__(image=image, description="a bird\n")
        self.image = image
        self.description = "a bird\n"


class _ImageDataset:
    def __init__(self, n: int = 3):
        self.rows = [
            _ImageRow(Image.new("RGB", (16, 16), color=(120, 30, 200))) for _ in range(n)
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def test_extract_feature_maps_returns_the_spatial_map(tmp_path):
    encoder = _FakeMapEncoder()
    maps = extract_feature_maps(
        encoder,
        _ImageDataset(),
        range(3),
        image_size=32,
        device=torch.device("cpu"),
        batch_size=2,
        num_workers=0,
    )
    assert maps.shape == (3, 8, 4, 4)
    # The cache stores the maps in half precision.
    assert maps.dtype == torch.float16


def test_feature_map_cache_is_reused(tmp_path):
    encoder = _FakeMapEncoder()
    dataset = _ImageDataset()
    first, from_cache = load_or_build_feature_maps(
        encoder,
        dataset,
        range(3),
        encoder_name="fake",
        checkpoint=None,
        image_size=32,
        device=torch.device("cpu"),
        cache_dir=str(tmp_path),
        batch_size=2,
        num_workers=0,
    )
    assert from_cache is False
    second, from_cache = load_or_build_feature_maps(
        encoder,
        dataset,
        range(3),
        encoder_name="fake",
        checkpoint=None,
        image_size=32,
        device=torch.device("cpu"),
        cache_dir=str(tmp_path),
        batch_size=2,
        num_workers=0,
    )
    assert from_cache is True
    assert torch.equal(first, second)


# ---------------------------------------------------------------------------
# Label smoothing
# ---------------------------------------------------------------------------


class _FakeLoader:
    def __init__(self, batches=1, batch_size=2, dim=8, length=4, vocab_size=9):
        self.batches = batches
        self.batch_size = batch_size
        self.dim = dim
        self.length = length
        self.vocab_size = vocab_size

    def __len__(self):
        return self.batches

    def __iter__(self):
        generator = torch.Generator().manual_seed(0)
        for _ in range(self.batches):
            yield (
                torch.randn(self.batch_size, self.dim, generator=generator),
                torch.randint(4, self.vocab_size, (self.batch_size, self.length), generator=generator),
            )


def test_label_smoothing_is_off_by_default(tmp_path):
    from src.data.captions import Vocabulary

    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown"])
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 8, "hidden_dim": 16},
        verbose=False,
    )
    trainer = CaptionTrainer(
        model,
        _FakeLoader(vocab_size=len(vocab)),
        _FakeLoader(vocab_size=len(vocab)),
        {"epochs": 1, "run_name": "unit", "output_dir": str(tmp_path / "c"), "progress": False},
        vocab=vocab,
    )
    assert trainer.label_smoothing == 0.0
    assert trainer.criterion.label_smoothing == 0.0


def test_label_smoothing_changes_the_loss(tmp_path):
    from src.data.captions import Vocabulary

    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown"])

    def make_trainer(smoothing):
        model = build_captioning_model(
            vocab_size=len(vocab),
            encoder_name="scratch_cnn",
            encoder_feature_dim=8,
            encoder_kwargs={"feature_dim": 8},
            decoder_kwargs={"embed_dim": 8, "hidden_dim": 16},
            verbose=False,
        )
        return CaptionTrainer(
            model,
            _FakeLoader(vocab_size=len(vocab)),
            _FakeLoader(vocab_size=len(vocab)),
            {
                "epochs": 1,
                "run_name": "unit",
                "output_dir": str(tmp_path / f"c{smoothing}"),
                "progress": False,
                "label_smoothing": smoothing,
            },
            vocab=vocab,
        )

    assert make_trainer(0.1).criterion.label_smoothing == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Selection of the improvement-round candidates
# ---------------------------------------------------------------------------


def test_improvement_candidates_are_collected(tmp_path):
    """The candidates of the improvement round compete with the round-1 ones."""
    tuning_dir = tmp_path / "colorization_scratch"
    tuning_dir.mkdir()
    with open(tuning_dir / "grid_search_trials.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["trial_id", "search_type", "psnr", "time_s", "params"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "trial_id": "0",
                "search_type": "grid",
                "psnr": "23.9",
                "time_s": "10",
                "params": json.dumps({"train.lr": 0.0005}),
            }
        )

    rounds = [
        {
            "name": "scratch-search",
            "tuning_dir": str(tuning_dir),
            "base_run": "colorize_scratch",
        }
    ]
    candidates = collect_candidates(
        "colorization",
        metrics_dir=tmp_path / "metrics",
        tuning_dir=tmp_path / "tuning",
        rounds=rounds,
    )
    improvement = [c for c in candidates if c.source == "improvement:scratch-search"]
    assert len(improvement) == 1
    assert improvement[0].value == pytest.approx(23.9)
    assert (
        improvement[0].checkpoint
        == "outputs/checkpoints/colorize_scratch_grid_t0/best.pt"
    )
