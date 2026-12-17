"""Tests for the captioning pipeline (ADR-0015 through ADR-0020)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.captions import EOS, PAD, SOS, Vocabulary
from src.data.captioning import (
    CaptionImageDataset,
    CaptionPairDataset,
    build_vocabulary,
    image_captions,
)
from src.evaluation.captioning import (
    _decode_ids,
    corpus_bleu_scores,
    rouge_l,
    rouge_l_multi,
)
from src.models.captioning import CaptionDecoder, CaptionModel, build_captioning_model
from src.training.caption_trainer import CaptionTrainer
from src.visualization.captioning import plot_caption_samples


# ---------------------------------------------------------------------------
# Vocabulary / captions (G5)
# ---------------------------------------------------------------------------


class _FakeRow:
    def __init__(self, description):
        self.description = description


class _FakeDataset:
    """Minimal stand-in for the HF dataset: images + descriptions."""

    def __init__(self, descriptions):
        self.descriptions = descriptions

    def __len__(self):
        return len(self.descriptions)

    def __getitem__(self, index):
        return _FakeRow(self.descriptions[index])


def test_image_captions_splits_and_cleans():
    row = _FakeRow("a bird is brown.\nthis bird has a red beak\n")
    captions = image_captions(row)
    assert captions == ["a bird is brown", "this bird has a red beak"]


def test_vocabulary_is_built_from_given_indices_only():
    dataset = _FakeDataset(
        [
            "rare word alpha\nrare word beta\n",
            "rare word gamma\nrare word delta\n",
        ]
    )
    vocab = build_vocabulary(dataset, [0], min_freq=1)
    assert "alpha" in vocab.stoi
    assert "gamma" not in vocab.stoi  # only index 0 was used


def test_pair_dataset_expands_every_caption():
    dataset = _FakeDataset(["one two three\nfour five six\n"])
    vocab = Vocabulary(min_freq=1)
    vocab.build(["one two three", "four five six"])
    embeddings = torch.randn(1, 8)
    pairs = CaptionPairDataset(embeddings, [0], dataset, vocab, max_len=10)
    assert len(pairs) == 2
    embedding, tokens = pairs[0]
    assert embedding.shape == (8,)
    assert tokens.dtype == torch.long
    # The encoded sequence starts after <sos> and ends with <eos>.
    assert tokens[-1].item() == vocab.stoi[EOS]


def test_pair_dataset_truncation_keeps_the_eos_token():
    dataset = _FakeDataset(["one two three four five\n"])
    vocab = Vocabulary(min_freq=1)
    vocab.build(["one", "two", "three", "four", "five"])
    embeddings = torch.randn(1, 8)
    pairs = CaptionPairDataset(embeddings, [0], dataset, vocab, max_len=3)

    _, tokens = pairs[0]
    assert tokens.shape == (3,)
    assert tokens[-1].item() == vocab.stoi[EOS]


def test_image_dataset_yields_one_sample_per_image():
    embeddings = torch.randn(3, 8)
    dataset = CaptionImageDataset(embeddings, [10, 11, 12])
    assert len(dataset) == 3
    embedding, position = dataset[1]
    assert position == 1
    assert embedding.shape == (8,)


def test_trivial_baseline_is_the_most_frequent_training_caption():
    """The "most frequent caption" baseline anchors the BLEU numbers."""
    from src.evaluation.captioning import (
        evaluate_trivial_baseline,
        most_frequent_caption,
    )

    train_references = [
        ["a brown bird", "a small bird"],
        ["a brown bird", "a red bird"],
        ["a brown bird"],
    ]
    baseline = most_frequent_caption(train_references)
    assert baseline == "a brown bird"

    references = [["a brown bird with a red head", "a brown bird"], ["a blue bird"]]
    scores = evaluate_trivial_baseline(references, baseline)
    assert 0.0 <= scores["bleu4"] <= 1.0
    assert scores["rouge_l"] > 0.0
    assert scores["n_samples"] == 2.0


def test_beam_search_is_at_least_as_good_as_greedy_on_the_model_score():
    """ADR-0026: the beam keeps the most likely hypothesis (greedy is beam=1)."""
    import torch

    from src.models.captioning import CaptionDecoder

    torch.manual_seed(0)
    vocab_size = 12
    decoder = CaptionDecoder(
        vocab_size=vocab_size,
        embed_dim=8,
        hidden_dim=16,
        dropout=0.0,
        image_feature_dim=5,
    )
    decoder.eval()
    feature = torch.randn(3, 5)

    def total_log_prob(sequences):
        """Log-probability of a token sequence under the decoder.

        The padding after the end of a caption is not part of the sequence.
        """
        total = torch.zeros(sequences.shape[0])
        for row in range(sequences.shape[0]):
            tokens = [decoder.sos_idx]
            for token in sequences[row].tolist():
                if token in (decoder.pad_idx, decoder.eos_idx):
                    break
                tokens.append(token)
            token_tensor = torch.tensor([tokens])
            with torch.no_grad():
                logits = decoder(feature[row: row + 1], token_tensor).float()
            log_probs = torch.log_softmax(logits[0], dim=-1)
            for step in range(1, token_tensor.shape[1]):
                total[row] += log_probs[step - 1, token_tensor[0, step]]
        return total

    greedy = decoder.generate(feature, max_len=8, beam_size=1)
    beam = decoder.generate(feature, max_len=8, beam_size=4, length_norm_alpha=0.0)
    assert greedy.shape[0] == beam.shape[0] == 3
    # Without length normalisation the beam maximises the sequence score, so it
    # can never be worse than the greedy path.
    for row in range(3):
        greedy_score = float(total_log_prob(greedy[row: row + 1])[0])
        beam_score = float(total_log_prob(beam[row: row + 1])[0])
        assert beam_score >= greedy_score - 1e-4


def test_beam_search_returns_finished_hypotheses():
    """The beam search must stop at <eos> and return one row per image."""
    import torch

    from src.models.captioning import CaptionDecoder

    torch.manual_seed(1)
    decoder = CaptionDecoder(
        vocab_size=9,
        embed_dim=8,
        hidden_dim=16,
        dropout=0.0,
        image_feature_dim=5,
    )
    decoder.eval()
    feature = torch.randn(4, 5)
    for beam_size in (1, 3, 5):
        out = decoder.generate(feature, max_len=10, beam_size=beam_size)
        assert out.shape[0] == 4
        assert out.shape[1] <= 10
        # No <eos> inside the returned sequences.
        assert int((out == decoder.eos_idx).sum()) == 0


def test_caption_collate_pads_to_the_batch_maximum():
    """Captions have different lengths; the collate must pad them."""
    from src.data.captioning import caption_collate

    batch = [
        (torch.zeros(4), torch.tensor([3, 4, 5])),
        (torch.ones(4), torch.tensor([3, 4, 5, 6, 7])),
    ]
    embeddings, tokens = caption_collate(batch)
    assert embeddings.shape == (2, 4)
    assert tokens.shape == (2, 5)
    assert tokens[0].tolist() == [3, 4, 5, 0, 0]  # right-padded with <pad>
    assert tokens[1].tolist() == [3, 4, 5, 6, 7]


# ---------------------------------------------------------------------------
# Model (G5)
# ---------------------------------------------------------------------------


def test_caption_decoder_forward_shape():
    decoder = CaptionDecoder(vocab_size=50, embed_dim=16, hidden_dim=32, image_feature_dim=8)
    image = torch.randn(3, 8)
    tokens = torch.randint(1, 50, (3, 7))
    logits = decoder(image, tokens)
    assert logits.shape == (3, 7, 50)


def test_caption_decoder_greedy_generation_is_deterministic():
    decoder = CaptionDecoder(vocab_size=50, embed_dim=16, hidden_dim=32, image_feature_dim=8)
    decoder.eval()
    image = torch.randn(2, 8)
    first = decoder.generate(image, max_len=6)
    second = decoder.generate(image, max_len=6)
    assert torch.equal(first, second)
    assert first.shape[0] == 2
    assert first.shape[1] <= 6


def test_generation_stops_at_eos():
    decoder = CaptionDecoder(
        vocab_size=4, embed_dim=8, hidden_dim=8, image_feature_dim=4, eos_idx=3
    )
    decoder.eval()
    # Force the model to emit <eos> immediately.
    with torch.no_grad():
        decoder.output.weight.zero_()
        decoder.output.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 10.0]))
    generated = decoder.generate(torch.randn(1, 4), max_len=10)
    assert generated.shape[1] == 1
    assert generated[0, 0].item() == 3


def test_caption_model_freezes_encoder():
    model = build_captioning_model(
        vocab_size=40,
        encoder_name="scratch_cnn",
        encoder_feature_dim=512,
        encoder_kwargs={"feature_dim": 512},
        decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
        verbose=False,
    )
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())


# ---------------------------------------------------------------------------
# Metrics (G6)
# ---------------------------------------------------------------------------


def test_bleu_is_one_for_exact_match():
    references = [["a bird with a red beak", "a red bird"]]
    hypotheses = ["a bird with a red beak"]
    scores = corpus_bleu_scores(references, hypotheses)
    assert scores["bleu1"] == pytest.approx(1.0)
    assert scores["bleu4"] == pytest.approx(1.0)


def test_bleu_is_zero_for_disjoint_words():
    references = [["a bird with a red beak"]]
    hypotheses = ["completely unrelated tokens here"]
    scores = corpus_bleu_scores(references, hypotheses)
    assert scores["bleu1"] == pytest.approx(0.0)


def test_bleu_matches_nltk_reference():
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    references = [["the bird is brown", "a brown bird"]]
    hypotheses = ["the bird is brown"]
    reference_score = corpus_bleu(
        [[r.split() for r in refs] for refs in references],
        [h.split() for h in hypotheses],
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=SmoothingFunction().method1,
    )
    scores = corpus_bleu_scores(references, hypotheses)
    assert scores["bleu4"] == pytest.approx(reference_score, abs=1e-9)


def test_rouge_l_hand_computed_value():
    # "a b c" vs "a x c": LCS = 2, P = 2/3, R = 2/3 -> F1 = 2/3.
    assert rouge_l("a b c", "a x c") == pytest.approx(2.0 / 3.0)


def test_rouge_l_is_zero_without_overlap():
    assert rouge_l("a b c", "x y z") == 0.0


def test_rouge_l_is_one_for_identical():
    assert rouge_l("a bird is brown", "a bird is brown") == pytest.approx(1.0)


def test_rouge_l_multi_takes_best_reference():
    assert rouge_l_multi(["x y z", "a bird"], "a bird") == pytest.approx(1.0)


def test_decode_ids_uses_vocabulary():
    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird"])
    text = _decode_ids([vocab.stoi["a"], vocab.stoi["bird"], vocab.stoi[EOS]], vocab)
    assert text == "a bird"


# ---------------------------------------------------------------------------
# Trainer (G6)
# ---------------------------------------------------------------------------


class _FakeCaptionLoader:
    def __init__(self, batches=2, batch_size=2, dim=8, length=5, vocab_size=9):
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
            embeddings = torch.randn(self.batch_size, self.dim, generator=generator)
            tokens = torch.randint(
                4,
                self.vocab_size,
                (self.batch_size, self.length),
                generator=generator,
            )
            yield embeddings, tokens


def test_caption_trainer_runs_and_saves_checkpoints(tmp_path):
    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown", "a red bird"])
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
        verbose=False,
    )
    trainer = CaptionTrainer(
        model,
        _FakeCaptionLoader(vocab_size=len(vocab)),
        _FakeCaptionLoader(vocab_size=len(vocab)),
        {
            "epochs": 2,
            "run_name": "unit",
            "output_dir": str(tmp_path / "caption"),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
            "early_stopping": {"monitor": "val_loss", "mode": "min", "patience": 5},
        },
        vocab=vocab,
    )
    history = trainer.fit()

    assert len(history["train_loss"]) == 2
    assert (tmp_path / "caption" / "best.pt").exists()
    assert (tmp_path / "caption" / "last.pt").exists()

    checkpoint = torch.load(
        tmp_path / "caption" / "best.pt", map_location="cpu", weights_only=False
    )
    for key in ("model_state_dict", "optimizer_state_dict", "epoch", "monitor", "config"):
        assert key in checkpoint
    assert checkpoint["metadata"]["vocab"] == vocab.itos


def test_caption_trainer_selects_lowest_val_loss(tmp_path):
    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown"])
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
        verbose=False,
    )
    trainer = CaptionTrainer(
        model,
        _FakeCaptionLoader(vocab_size=len(vocab)),
        _FakeCaptionLoader(vocab_size=len(vocab)),
        {
            "epochs": 3,
            "run_name": "unit",
            "output_dir": str(tmp_path / "caption"),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
        },
        vocab=vocab,
    )
    history = trainer.fit()
    checkpoint = torch.load(
        tmp_path / "caption" / "best.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["val_loss"] == pytest.approx(min(history["val_loss"]), rel=1e-6)


def test_caption_trainer_selects_by_the_configured_selection_metric(tmp_path):
    """ADR-0025: the reported checkpoint follows the reported metric."""
    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown", "a red bird", "a blue bird"])
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
        verbose=False,
    )
    references = [["a bird is brown", "a red bird"], ["a blue bird"]]
    trainer = CaptionTrainer(
        model,
        _FakeCaptionLoader(vocab_size=len(vocab)),
        _FakeCaptionLoader(vocab_size=len(vocab)),
        {
            "epochs": 3,
            "run_name": "unit",
            "output_dir": str(tmp_path / "caption"),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
            # The early stopping watches the loss, the checkpoint follows BLEU.
            "early_stopping": {"monitor": "val_loss", "mode": "min", "patience": 5},
            "select_metric": {"name": "bleu4", "mode": "max"},
        },
        vocab=vocab,
        image_loader=_FakeCaptionLoader(batches=1, batch_size=2, vocab_size=len(vocab)),
        references_per_image=references,
    )
    history = trainer.fit()
    checkpoint = torch.load(
        tmp_path / "caption" / "best.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["select_metric"] == "bleu4"
    assert checkpoint["epoch"] == trainer.select_best_epoch
    # The kept checkpoint is the epoch with the best BLEU-4, not the lowest loss.
    best_bleu = max(history["bleu4"])
    assert checkpoint["metadata"]["bleu4"] == pytest.approx(best_bleu, rel=1e-6)
    # ... and the early stopping still follows the loss.
    assert trainer.best_metric == pytest.approx(min(history["val_loss"]), rel=1e-6)


def test_caption_trainer_falls_back_to_the_monitor_without_generation_metrics(tmp_path):
    """Without an image loader there is no BLEU - the loss selects the checkpoint."""
    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown"])
    model = build_captioning_model(
        vocab_size=len(vocab),
        encoder_name="scratch_cnn",
        encoder_feature_dim=8,
        encoder_kwargs={"feature_dim": 8},
        decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
        verbose=False,
    )
    trainer = CaptionTrainer(
        model,
        _FakeCaptionLoader(vocab_size=len(vocab)),
        _FakeCaptionLoader(vocab_size=len(vocab)),
        {
            "epochs": 3,
            "run_name": "unit",
            "output_dir": str(tmp_path / "caption"),
            "optimizer": "adam",
            "lr": 1e-3,
            "scheduler": "none",
            "progress": False,
            "select_metric": {"name": "bleu4", "mode": "max"},
        },
        vocab=vocab,
    )
    history = trainer.fit()
    checkpoint = torch.load(
        tmp_path / "caption" / "best.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["val_loss"] == pytest.approx(min(history["val_loss"]), rel=1e-6)


def test_length_diagnostics_expose_the_brevity_penalty_and_collapse():
    """Short or repeated captions must be visible in the reported diagnostics."""
    from src.evaluation.captioning import length_diagnostics

    references = [["a bird with a long red tail"]] * 2
    diagnostics = length_diagnostics(references, ["a bird", "a bird"])
    assert diagnostics["mean_generated_length"] == pytest.approx(2.0)
    assert diagnostics["mean_reference_length"] == pytest.approx(7.0)
    assert diagnostics["brevity_penalty"] < 1.0
    assert diagnostics["unique_caption_ratio"] == pytest.approx(0.5)
    assert diagnostics["empty_caption_ratio"] == pytest.approx(0.0)

    long_enough = length_diagnostics(
        references,
        ["a bird with a long red tail", "another long caption with more words today"],
    )
    assert long_enough["brevity_penalty"] == pytest.approx(1.0)
    assert long_enough["unique_caption_ratio"] == pytest.approx(1.0)

    repeated = length_diagnostics(references, ["a bird"] * 10)
    assert repeated["unique_caption_ratio"] == pytest.approx(0.1)
    empty = length_diagnostics(references, ["", "a bird"])
    assert empty["empty_caption_ratio"] == pytest.approx(0.5)


def test_caption_trainer_resumes_from_checkpoint(tmp_path):
    """An interrupted run continues instead of restarting (see the runner)."""
    vocab = Vocabulary(min_freq=1)
    vocab.build(["a bird is brown", "a red bird"])
    output_dir = tmp_path / "caption"

    def make_trainer(epochs):
        model = build_captioning_model(
            vocab_size=len(vocab),
            encoder_name="scratch_cnn",
            encoder_feature_dim=8,
            encoder_kwargs={"feature_dim": 8},
            decoder_kwargs={"embed_dim": 16, "hidden_dim": 32},
            verbose=False,
        )
        return CaptionTrainer(
            model,
            _FakeCaptionLoader(vocab_size=len(vocab)),
            _FakeCaptionLoader(vocab_size=len(vocab)),
            {
                "epochs": epochs,
                "run_name": "unit",
                "output_dir": str(output_dir),
                "optimizer": "adam",
                "lr": 1e-3,
                "scheduler": "none",
                "progress": False,
            },
            vocab=vocab,
        )

    make_trainer(1).fit()
    assert (output_dir / "last.pt").exists()

    history = make_trainer(2).fit(resume_from=str(output_dir / "last.pt"))
    assert len(history["train_loss"]) == 2


# ---------------------------------------------------------------------------
# Visualization (G6)
# ---------------------------------------------------------------------------


def test_caption_samples_figure(tmp_path):
    samples = [
        {
            "image": np.zeros((8, 8, 3), dtype=np.uint8),
            "generated": "a bird",
            "references": ["a bird is brown", "a red bird"],
        }
    ]
    path = tmp_path / "captions.png"
    figure = plot_caption_samples(samples, save_path=str(path))
    assert path.exists()
    assert len(figure.axes) == 2


def test_caption_samples_figure_without_images(tmp_path):
    """The captioning pipeline works on cached embeddings, not on images."""
    samples = [
        {"generated": "a bird", "references": ["a bird is brown"]},
        {"generated": "a red bird", "references": ["a bird is brown"]},
    ]
    path = tmp_path / "captions_no_image.png"
    figure = plot_caption_samples(samples, save_path=str(path))
    assert path.exists()
    assert len(figure.axes) == 2
