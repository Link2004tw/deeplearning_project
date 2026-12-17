"""Tests for caption cleaning and vocabulary serialization."""

from __future__ import annotations

import json

import pytest

from src.data.captions import (
    EOS,
    PAD,
    SOS,
    SPECIAL_TOKENS,
    UNK,
    Vocabulary,
    clean_caption,
    clean_captions,
    find_typos,
    fix_typos,
    split_description,
)


def test_split_description_drops_empty_lines_and_strips_edges():
    description = "this bird is brown.\n\n  aquatic large bird.  \n"
    assert split_description(description) == [
        "this bird is brown.",
        "aquatic large bird.",
    ]


def test_clean_caption_normalises_whitespace_and_punctuation():
    assert clean_caption("  This bird is Brown, with a long-tailed  body. ") == (
        "this bird is brown with a long tailed body"
    )
    assert clean_caption("The bird's wing") == "the birds wing"


def test_clean_captions_can_keep_exact_duplicates():
    captions = ["A red bird.", "a red bird", "a  red,  bird", "!!!"]
    assert clean_captions(captions) == ["a red bird"]
    assert clean_captions(captions, deduplicate=False) == [
        "a red bird",
        "a red bird",
        "a red bird",
    ]


def test_find_and_fix_typos():
    captions = ["a bird with brown feathers"] * 40 + ["a bird with brown feathrs"]
    typo_map = find_typos(captions, common_min=20)
    assert typo_map == {"feathrs": "feathers"}
    assert fix_typos("brown feathrs", typo_map) == "brown feathers"


def test_vocabulary_special_token_properties_and_frequency_limit():
    vocab = Vocabulary(min_freq=2)
    vocab.build(["a red bird", "a red bird", "a blue bird"])
    assert vocab.pad_idx == vocab.stoi[PAD] == 0
    assert vocab.sos_idx == vocab.stoi[SOS] == 1
    assert vocab.eos_idx == vocab.stoi[EOS] == 2
    assert vocab.unk_idx == vocab.stoi[UNK] == 3
    assert "red" in vocab.stoi
    assert "blue" not in vocab.stoi


def test_vocabulary_max_size_counts_only_ordinary_tokens():
    vocab = Vocabulary(min_freq=1, max_size=2)
    vocab.build(["one two three four"])
    assert len(vocab) == len(SPECIAL_TOKENS) + 2
    assert set(vocab.itos[len(SPECIAL_TOKENS) :]) == {"one", "two"}


def test_vocabulary_encode_uses_unknown_and_bounds_length_with_eos():
    vocab = Vocabulary(min_freq=1)
    vocab.build(["red bird"])
    encoded = vocab.encode("red unseen bird")
    assert encoded[0] == vocab.sos_idx
    assert encoded[-1] == vocab.eos_idx
    assert vocab.unk_idx in encoded

    bounded = vocab.encode("one two three four", max_len=3)
    assert len(bounded) == 3
    assert bounded[-1] == vocab.eos_idx
    assert bounded == [vocab.sos_idx, vocab.unk_idx, vocab.eos_idx]

    with pytest.raises(ValueError, match="max_len"):
        vocab.encode("red bird", max_len=1)


def test_vocabulary_decode_stops_at_eos_by_default():
    vocab = Vocabulary(min_freq=1)
    vocab.build(["red bird"])
    encoded = vocab.encode("red bird")
    assert vocab.decode(encoded) == "red bird"
    assert vocab.decode(encoded + [vocab.stoi["red"]]) == "red bird"
    assert vocab.decode(encoded + [vocab.stoi["red"]], stop_at_eos=False) == (
        "red bird red"
    )


def test_vocabulary_save_load_round_trip(tmp_path):
    vocab = Vocabulary(min_freq=2, max_size=7)
    vocab.build(["red bird red bird"])
    path = tmp_path / "vocab.json"
    vocab.save(path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format_version"] == 1
    assert payload["min_freq"] == 2
    assert payload["max_size"] == 7

    loaded = Vocabulary.load(path)
    assert loaded.itos == vocab.itos
    assert loaded.stoi == vocab.stoi
    assert loaded.min_freq == 2
    assert loaded.max_size == 7


def test_vocabulary_loads_the_legacy_plain_list_format(tmp_path):
    path = tmp_path / "legacy-vocab.json"
    path.write_text(json.dumps(list(SPECIAL_TOKENS) + ["red", "bird"]), encoding="utf-8")
    loaded = Vocabulary.load(path)
    assert loaded.itos == list(SPECIAL_TOKENS) + ["red", "bird"]
    assert loaded.decode(loaded.encode("red bird")) == "red bird"


def test_vocabulary_rejects_invalid_special_tokens(tmp_path):
    path = tmp_path / "bad-vocab.json"
    path.write_text(json.dumps(["<sos>", "<pad>", "<eos>", "<unk>"]), encoding="utf-8")
    with pytest.raises(ValueError, match="must start"):
        Vocabulary.load(path)


def test_from_itos_validates_and_preserves_token_order():
    vocab = Vocabulary.from_itos(list(SPECIAL_TOKENS) + ["red"])
    assert vocab.pad_idx == 0
    assert vocab.stoi["red"] == 4
    with pytest.raises(ValueError, match="unique"):
        Vocabulary.from_itos(list(SPECIAL_TOKENS) + ["red", "red"])
