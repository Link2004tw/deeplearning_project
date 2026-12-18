from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence

import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu


def tokenize(caption: str) -> List[str]:

    return caption.lower().split()


def corpus_bleu_scores(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[str],
) -> Dict[str, float]:


    if not hypotheses:
        return {"bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0}
    ref_tokens = [[tokenize(r) for r in refs] for refs in references]
    hyp_tokens = [tokenize(h) for h in hypotheses]
    smoothing = SmoothingFunction().method1
    scores = {}
    for n in (1, 2, 3, 4):
        weights = tuple([1.0 / n] * n)
        scores[f"bleu{n}"] = float(
            corpus_bleu(ref_tokens, hyp_tokens, weights=weights, smoothing_function=smoothing)
        )
    return scores


def length_diagnostics(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[str],
) -> Dict[str, float]:

    ref_lengths = []
    for refs in references:
        token_lists = [tokenize(r) for r in refs]
        if token_lists:
            ref_lengths.append(min(len(t) for t in token_lists))
    hyp_lengths = [len(tokenize(h)) for h in hypotheses]
    hyp_total = sum(hyp_lengths)
    ref_total = sum(ref_lengths)
    brevity_penalty = 1.0
    if hyp_total and ref_total and hyp_total < ref_total:
        brevity_penalty = math.exp(1 - ref_total / hyp_total)
    unique_caption_ratio = (
        len(set(hypotheses)) / len(hypotheses) if hypotheses else 0.0
    )
    empty_caption_ratio = (
        sum(not tokenize(h) for h in hypotheses) / len(hypotheses)
        if hypotheses
        else 0.0
    )
    return {
        "mean_generated_length": float(sum(hyp_lengths) / len(hyp_lengths))
        if hyp_lengths
        else 0.0,
        "mean_reference_length": float(sum(ref_lengths) / len(ref_lengths))
        if ref_lengths
        else 0.0,
        "brevity_penalty": brevity_penalty,
        "generated_length_total": float(hyp_total),
        "reference_length_total": float(ref_total),
        "unique_caption_ratio": float(unique_caption_ratio),
        "empty_caption_ratio": float(empty_caption_ratio),
    }


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b):
            if token_a == token_b:
                current.append(previous[j] + 1)
            else:
                current.append(max(current[j], previous[j + 1]))
        previous = current
    return previous[-1]


def rouge_l(reference: str, hypothesis: str) -> float:
    ref_tokens = tokenize(reference)
    hyp_tokens = tokenize(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0
    lcs = _lcs_length(ref_tokens, hyp_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def rouge_l_multi(references: Sequence[str], hypothesis: str) -> float:
    if not references:
        return 0.0
    return max(rouge_l(reference, hypothesis) for reference in references)


@torch.no_grad()
def generate_captions(
    model,
    image_loader,
    device,
    vocab=None,
    max_len: int = 30,
    beam_size: int = 1,
    length_norm_alpha: float = 1.0,
) -> List[str]:
    model.eval()
    device = torch.device(device)
    generated: List[str] = []
    for embeddings, _ in image_loader:
        embeddings = embeddings.to(device, non_blocking=True).float()
        token_ids = model.generate(
            embeddings,
            max_len=max_len,
            beam_size=beam_size,
            length_norm_alpha=length_norm_alpha,
        )
        for row in token_ids.cpu().tolist():
            generated.append(_decode_ids(row, vocab))
    return generated


def _decode_ids(token_ids: Sequence[int], vocab=None) -> str:
    from src.data.captions import EOS, EOS_IDX, PAD_IDX, SOS_IDX

    if vocab is not None:
        pad_idx, sos_idx, eos_idx = (
            vocab.stoi.get("<pad>", PAD_IDX),
            vocab.stoi.get("<sos>", SOS_IDX),
            vocab.stoi.get("<eos>", EOS_IDX),
        )
    else:
        pad_idx, sos_idx, eos_idx = PAD_IDX, SOS_IDX, EOS_IDX

    words: List[str] = []
    for token in token_ids:
        if token in (pad_idx, sos_idx):
            continue
        if token == eos_idx:
            break
        if vocab is not None and 0 <= token < len(vocab.itos):
            words.append(vocab.itos[token])
        else:
            words.append(str(token))
    return " ".join(words)


@torch.no_grad()
def most_frequent_caption(train_references: Sequence[Sequence[str]]) -> str:

    counter: Counter = Counter()
    for references in train_references:
        counter.update(references)
    if not counter:
        return ""
    return counter.most_common(1)[0][0]


def evaluate_trivial_baseline(
    references_per_image: Sequence[Sequence[str]],
    baseline_caption: str,
) -> Dict[str, float]:


    references = [list(refs) for refs in references_per_image]
    hypotheses = [baseline_caption] * len(references)
    scores = corpus_bleu_scores(references, hypotheses)
    rouge_scores = [
        rouge_l_multi(refs, hypothesis) for refs, hypothesis in zip(references, hypotheses)
    ]
    scores["rouge_l"] = float(sum(rouge_scores) / len(rouge_scores)) if rouge_scores else 0.0
    scores["n_samples"] = float(len(hypotheses))
    scores.update(length_diagnostics(references, hypotheses))
    return scores


def evaluate_captioning(
    model,
    image_loader,
    references_per_image: Sequence[Sequence[str]],
    vocab=None,
    device="cpu",
    max_len: int = 30,
    beam_size: int = 1,
    length_norm_alpha: float = 1.0,
) -> Dict[str, float]:


    device = torch.device(device)
    model.eval()
    generated: List[str] = []
    for embeddings, _ in image_loader:
        embeddings = embeddings.to(device, non_blocking=True).float()
        token_ids = model.generate(
            embeddings,
            max_len=max_len,
            beam_size=beam_size,
            length_norm_alpha=length_norm_alpha,
        )
        for row in token_ids.cpu().tolist():
            generated.append(_decode_ids(row, vocab))

    references = [list(refs) for refs in references_per_image]
    scores = corpus_bleu_scores(references, generated)
    rouge_scores = [
        rouge_l_multi(refs, hypothesis) for refs, hypothesis in zip(references, generated)
    ]
    scores["rouge_l"] = float(sum(rouge_scores) / len(rouge_scores)) if rouge_scores else 0.0
    scores["n_samples"] = float(len(generated))
    scores.update(length_diagnostics(references, generated))
    return scores
