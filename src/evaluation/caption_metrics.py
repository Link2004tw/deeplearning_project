from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

_WEIGHTS = {"bleu1": (1, 0, 0, 0), "bleu2": (0.5, 0.5, 0, 0),
            "bleu3": (1 / 3, 1 / 3, 1 / 3, 0), "bleu4": (0.25, 0.25, 0.25, 0.25)}


def bleu_scores(references, hypotheses):
    refs = [[r.split() for r in rs] for rs in references]
    hyps = [h.split() for h in hypotheses]
    smooth = SmoothingFunction().method1
    return {name: corpus_bleu(refs, hyps, weights=w, smoothing_function=smooth)
            for name, w in _WEIGHTS.items()}


def rouge_l(references, hypotheses):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    best = [max(scorer.score(r, h)["rougeL"].fmeasure for r in rs)    # score(reference, prediction)
            for rs, h in zip(references, hypotheses)]
    return sum(best) / len(best)


def caption_diagnostics(hypotheses):
    """Catches a model that repeats one generic caption ('a bird with a brown body') for everything."""
    lengths = [len(h.split()) for h in hypotheses]
    return {"mean_length": sum(lengths) / len(lengths),
            "unique_caption_ratio": len(set(hypotheses)) / len(hypotheses)}


def evaluate_captions(references, hypotheses):
    assert len(references) == len(hypotheses) and len(hypotheses) > 0
    out = bleu_scores(references, hypotheses)
    out["rougeL"] = rouge_l(references, hypotheses)
    out.update(caption_diagnostics(hypotheses))
    out["n_images"] = len(hypotheses)
    return out
