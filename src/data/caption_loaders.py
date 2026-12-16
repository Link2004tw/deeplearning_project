import json
from pathlib import Path

from src.data.caption_dataset import CaptionCollate, CaptionDataset
from src.data.captions import EOS, SOS, Vocabulary
from src.data.dataset import make_loader
from src.data.load_data import load_data
from src.data.splits import make_split
from src.data.transform import get_test_transform, get_train_transform


def build_caption_dataloaders(data_cfg, caption_cfg=None):
    c = caption_cfg or {}
    art = Path(c.get("artifacts_dir", "outputs"))
    for name in ("captions_train.json", "captions_test.json", "vocab.json"):
        if not (art / name).exists():
            raise FileNotFoundError(f"{art / name} not found. Run first: python -m src.data.eda --config <your yaml>")

    vocab = Vocabulary.load(art / "vocab.json")
    with open(art / "captions_train.json") as f:
        train_caps = json.load(f)
    with open(art / "captions_test.json") as f:
        test_caps = json.load(f)

    train_hf, test_hf = load_data(data_cfg.get("root", "data/cub"))
    assert len(train_caps) == len(train_hf) and len(test_caps) == len(test_hf), \
        "caption files do not match the dataset: re-run the EDA"

    labels = list(train_hf["label"])
    train_idx, val_idx = make_split(labels, data_cfg.get("val_split", 0.1), data_cfg.get("seed", 42))
    if data_cfg.get("subset"):
        train_idx = train_idx[: data_cfg["subset"]]

    size = data_cfg.get("image_size", 128)
    eval_tf = get_test_transform(size)
    train_tf = get_train_transform(size, data_cfg.get("augmentation")) if c.get("augment_images", False) else eval_tf
    max_len = c.get("max_len", 30)

    train_ds = CaptionDataset(train_hf, train_idx, train_caps, vocab, train_tf, max_len, train=True)
    val_ds = CaptionDataset(train_hf, val_idx, train_caps, vocab, eval_tf, max_len, train=False)
    test_ds = CaptionDataset(test_hf, range(len(test_hf)), test_caps, vocab, eval_tf, max_len, train=False)

    collate = CaptionCollate(vocab.pad_id)
    bs, nw, seed = data_cfg.get("batch_size", 32), data_cfg.get("num_workers", 0), data_cfg.get("seed", 42)
    meta = {"vocab": vocab, "vocab_size": len(vocab), "pad_id": vocab.pad_id,
            "sos_id": vocab.stoi[SOS], "eos_id": vocab.stoi[EOS], "max_len": max_len}
    return (make_loader(train_ds, bs, True, nw, seed, collate),
            make_loader(val_ds, bs, False, nw, seed, collate),
            make_loader(test_ds, bs, False, nw, seed, collate),
            meta)
    # For BLEU/ROUGE use  loader.dataset.references(i)  = all cleaned reference captions of item i.