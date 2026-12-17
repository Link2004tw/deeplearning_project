from pathlib import Path

import numpy as np
import pytest

from src.data.captions import (Vocabulary, clean_caption, clean_captions, find_typos,
                               fix_typos, split_description)
from src.data.splits import load_split, make_split, save_split


# ---------- captions ----------
def test_split_description_drops_empty_lines():
    assert split_description("a b c\n\nd e f \n") == ["a b c", "d e f"]


def test_clean_caption():
    assert clean_caption("This bird is Brown, with a long-tailed  body.") == "this bird is brown with a long tailed body"
    assert clean_caption("The bird's wing") == "the birds wing"        # apostrophes are removed


def test_clean_captions_removes_duplicates_and_empty():
    out = clean_captions(["A red bird.", "a red bird", "a  red,  bird", "!!!"])
    assert out == ["a red bird"]


def test_find_and_fix_typos():
    caps = ["a bird with brown feathers"] * 40 + ["a bird with brown feathrs"]
    typo_map = find_typos(caps, common_min=20)
    assert typo_map == {"feathrs": "feathers"}
    assert fix_typos("brown feathrs", typo_map) == "brown feathers"
    caps = ["a bird on a puddle"] * 40 + ["a bird on a poodle"]
    assert "poodle" not in find_typos(caps, common_min=20)   # known limitation: too different to detect


def test_vocabulary(tmp_path):
    v = Vocabulary(min_freq=2)
    v.build(["a red bird", "a red bird", "a blue bird"])
    assert "blue" not in v.stoi and "red" in v.stoi          # rare word is left out
    ids = v.encode("a blue bird")
    assert ids[0] == v.stoi["<sos>"] and ids[-1] == v.stoi["<eos>"] and v.stoi["<unk>"] in ids
    assert v.decode(v.encode("a red bird")) == "a red bird"
    assert v.decode(v.encode("a red bird") + [v.stoi["a"]]) == "a red bird"   # stops at <eos>
    assert len(v.encode("a red bird " * 20, max_len=10)) == 10
    assert v.encode("a red bird " * 20, max_len=10)[-1] == v.stoi["<eos>"]
    assert v.pad_id == 0
    v.save(tmp_path / "v.json")
    assert Vocabulary.load(tmp_path / "v.json").itos == v.itos


def test_vocabulary_built_from_train_only_ignores_val_words():
    train_caps, val_caps = ["a red bird"] * 5, ["a zebra finch"] * 5
    v = Vocabulary(min_freq=1)
    v.build(train_caps)
    assert "zebra" not in v.stoi and v.stoi["<unk>"] in v.encode(val_caps[0])


# ---------- splits ----------
def test_split_is_stratified_disjoint_and_deterministic(tmp_path):
    labels = list(np.repeat(np.arange(20), 30))
    tr, va = make_split(labels, 0.1, 42)
    assert set(tr).isdisjoint(va) and len(tr) + len(va) == len(labels)
    counts = np.bincount(np.array(labels)[va], minlength=20)
    assert (counts == 3).all()                                # 10% of 30, for EVERY class
    tr2, va2 = make_split(labels, 0.1, 42)
    assert tr == tr2 and va == va2
    assert make_split(labels, 0.1, 7)[1] != va                # different seed -> different split
    save_split(tr, va, tmp_path / "s.json")
    assert load_split(tmp_path / "s.json") == (tr, va)


# ---------- transforms (need torch) ----------
def test_transforms():
    pytest.importorskip("torch")
    from PIL import Image
    import torch
    from src.data.transform import denormalize, get_test_transform, get_train_transform

    img = Image.fromarray(np.random.randint(0, 255, (301, 500, 3), dtype=np.uint8))
    for tf in (get_train_transform(64), get_test_transform(64)):
        x = tf(img)
        assert x.shape == (3, 64, 64) and x.dtype == torch.float32
    t = get_test_transform(64)
    assert torch.equal(t(img), t(img))                        # eval transform is deterministic
    assert 0 <= float(denormalize(x).min()) and float(denormalize(x).max()) <= 1
    off = get_train_transform(64, {"flip_prob": 0, "rotation_deg": 0, "color_jitter": 0})
    assert len(off.transforms) == 3                           # crop + ToTensor + Normalize only


# ---------- real data (needs the dataset on disk) ----------
@pytest.mark.skipif(not Path("data/cub").exists(), reason="dataset not downloaded")
def test_real_loaders_one_batch():
    torch = pytest.importorskip("torch")
    from src.data import build_dataloaders
    train, val, test, meta = build_dataloaders({"root": "data/cub", "image_size": 64,
                                                "batch_size": 4, "num_workers": 0})
    assert meta["num_classes"] == 200 and len(meta["class_names"]) == 200
    assert set(train.dataset.indices).isdisjoint(val.dataset.indices)
    for loader in (train, val, test):
        x, y = next(iter(loader))
        assert tuple(x.shape[1:]) == (3, 64, 64) and y.dtype == torch.int64
        assert 0 <= int(y.min()) and int(y.max()) <= 199
