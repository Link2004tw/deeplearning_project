"""Known-answer tests. No torch, no dataset."""
import pytest

from src.evaluation.caption_metrics import caption_diagnostics, evaluate_captions, rouge_l, bleu_scores

REFS = [["the red bird sings loudly", "a small red bird"], ["a blue bird on a branch"]]


def test_identical_captions_score_one():
    hyps = ["the red bird sings loudly", "a blue bird on a branch"]
    out = evaluate_captions(REFS, hyps)
    for k in ("bleu1", "bleu2", "bleu3", "bleu4", "rougeL"):
        assert out[k] == pytest.approx(1.0, abs=1e-6), k


def test_rouge_l_partial_match():
    # LCS("the red bird sings", "the red bird flies") = 3 words -> P = R = 3/4 -> F1 = 0.75
    assert rouge_l([["the red bird sings"]], ["the red bird flies"]) == pytest.approx(0.75)


def test_rouge_uses_best_reference():
    refs = [["completely unrelated words here", "the red bird sings"]]
    assert rouge_l(refs, ["the red bird sings"]) == pytest.approx(1.0)


def test_different_captions_score_low():
    out = bleu_scores([["the red bird sings loudly"]], ["zebra giraffe tractor window"])
    assert out["bleu4"] < 0.1


def test_diagnostics_detect_repeated_caption():
    d = caption_diagnostics(["a bird"] * 10)
    assert d["unique_caption_ratio"] == pytest.approx(0.1) and d["mean_length"] == 2
