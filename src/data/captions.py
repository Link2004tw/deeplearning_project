"""Caption cleaning and the train-only word vocabulary."""

from __future__ import annotations

import json
import re
from collections import Counter
from difflib import get_close_matches
from pathlib import Path
from typing import Iterable, Optional

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL_TOKENS = (PAD, SOS, EOS, UNK)

# Numeric ids of the special tokens. The vocabulary always inserts them in
# this order, so these ids are valid for any Vocabulary instance. Keep these
# constants for callers that only have a vocabulary size and no Vocabulary
# object; new code should prefer ``vocab.pad_idx`` and friends.
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


def split_description(description: str):
    """Split the description into a list of non-empty stripped lines."""
    return [caption.strip() for caption in description.splitlines() if caption.strip()]


def clean_caption(caption: str) -> str:
    """Lower-case a caption and normalise punctuation and whitespace."""
    caption = caption.lower().replace("'", "")
    caption = re.sub(r"[^a-z0-9 ]", " ", caption)
    return re.sub(r"\s+", " ", caption).strip()


def clean_captions(captions: Iterable[str], deduplicate: bool = True):
    """Clean captions and optionally remove exact duplicates."""
    seen, result = set(), []
    for caption in captions:
        caption = clean_caption(caption)
        if not caption:
            continue
        if deduplicate:
            if caption in seen:
                continue
            seen.add(caption)
        result.append(caption)
    return result


def find_typos(captions, rare_max=2, common_min=20, cutoff=0.85):
    """
    Typo = a rare word that looks almost identical to a common word.
    Returns {typo: correction}. REVIEW this map by eye before using it.
    """
    counts = Counter(w for c in captions for w in c.split())
    common = [w for w, n in counts.items() if n >= common_min]
    typo_map = {}
    for word, n in counts.items():
        if n <= rare_max and len(word) >= 5 and not word.isdigit():
            match = get_close_matches(word, common, n=1, cutoff=cutoff)
            if match:
                typo_map[word] = match[0]
    return typo_map


def fix_typos(caption: str, typo_map: dict):
    return " ".join(typo_map.get(w, w) for w in caption.split())


class Vocabulary:
    """Word <-> id mapping. Build it from TRAIN captions only (no leakage).

    The four special tokens always occupy ids 0..3. ``max_size`` limits the
    number of ordinary tokens, not the total vocabulary size.
    """

    def __init__(self, min_freq: int = 3, max_size: Optional[int] = None):
        min_freq = int(min_freq)
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1")
        if max_size is not None and int(max_size) < 0:
            raise ValueError("max_size must be non-negative or None")
        self.min_freq = min_freq
        self.max_size = None if max_size is None else int(max_size)
        self.itos = list(SPECIAL_TOKENS)
        self.stoi = {word: index for index, word in enumerate(self.itos)}

    @property
    def pad_idx(self) -> int:
        return self.stoi[PAD]

    @property
    def sos_idx(self) -> int:
        return self.stoi[SOS]

    @property
    def eos_idx(self) -> int:
        return self.stoi[EOS]

    @property
    def unk_idx(self) -> int:
        return self.stoi[UNK]

    def build(self, captions: Iterable[str]):
        """Add words that meet the frequency and size limits to the vocabulary."""
        counts = Counter(word for caption in captions for word in caption.split())
        for word, count in counts.most_common():
            if count < self.min_freq:
                break
            if word in self.stoi:
                continue
            if self.max_size is not None and len(self.itos) - len(SPECIAL_TOKENS) >= self.max_size:
                break
            self.stoi[word] = len(self.itos)
            self.itos.append(word)
        return self

    def encode(self, caption: str, max_len: Optional[int] = None):
        """Encode a caption as ``[SOS] + word ids + [EOS]``.

        ``max_len`` is the maximum length of the returned sequence, including
        both special tokens. Truncation always keeps the final ``EOS`` token.
        """
        word_ids = [self.stoi.get(word, self.stoi[UNK]) for word in caption.split()]
        ids = [self.stoi[SOS]] + word_ids + [self.stoi[EOS]]
        if max_len is not None:
            max_len = int(max_len)
            if max_len < 2:
                raise ValueError("max_len must be at least 2 to include SOS and EOS")
            if len(ids) > max_len:
                ids = ids[: max_len - 1] + [self.stoi[EOS]]
        return ids

    def decode(self, ids, stop_at_eos: bool = True):
        """Decode ids to text, removing special tokens."""
        words = []
        for index in ids:
            token = self.itos[int(index)]
            if stop_at_eos and token == EOS:
                break
            if token in (PAD, SOS, EOS):
                continue
            words.append(token)
        return " ".join(words)

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        """Save a versioned vocabulary file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "min_freq": int(self.min_freq),
            "max_size": None if self.max_size is None else int(self.max_size),
            "itos": self.itos,
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    @classmethod
    def from_itos(
        cls,
        itos,
        min_freq: int = 3,
        max_size: Optional[int] = None,
    ) -> "Vocabulary":
        """Build a validated vocabulary from an existing token list."""
        if not isinstance(itos, list):
            raise ValueError("Vocabulary tokens must be a list")
        if len(itos) < len(SPECIAL_TOKENS):
            raise ValueError("Vocabulary must contain the special tokens")
        if tuple(itos[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError(
                "Vocabulary must start with <pad>, <sos>, <eos>, <unk>"
            )
        if len(set(itos)) != len(itos):
            raise ValueError("Vocabulary tokens must be unique")
        vocab = cls(min_freq=min_freq, max_size=max_size)
        vocab.itos = list(itos)
        vocab.stoi = {word: index for index, word in enumerate(vocab.itos)}
        return vocab

    @classmethod
    def load(cls, path) -> "Vocabulary":
        """Load a versioned vocabulary or the legacy plain-list format."""
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            return cls.from_itos(data, min_freq=3, max_size=None)
        if isinstance(data, dict):
            itos = data.get("itos")
            if not isinstance(itos, list):
                raise ValueError("Unsupported vocabulary file format")
            return cls.from_itos(
                itos,
                min_freq=int(data.get("min_freq", 3)),
                max_size=data.get("max_size"),
            )
        raise ValueError("Unsupported vocabulary file format")
