import argparse
import hashlib
import json
import textwrap
import yaml
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ``imagehash`` is imported lazily in ``scan_images`` so importing the EDA
# module and testing its pure hash helpers does not require the dependency.

from src.data.captions import (Vocabulary, clean_captions, find_typos,
                               fix_typos, split_description)
from src.data.load_data import get_class_names, load_data
from src.data.splits import make_split, save_split
from src.data.transform import denormalize, get_train_transform


def save_fig(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(Path(out_dir) / name, dpi=150)
    plt.close(fig)


# ---------- classes ----------
def class_distribution(labels, class_names, out_dir):
    counts = np.bincount(labels, minlength=len(class_names))
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(counts)), np.sort(counts))
    ax.set_xlabel("class (sorted by size)")
    ax.set_ylabel("images")
    ax.set_title("Class distribution (train)")
    save_fig(fig, out_dir, "class_distribution.png")
    return {"classes": len(counts), "min": int(counts.min()),
            "max": int(counts.max()), "mean": float(counts.mean())}


# ---------- images ----------
# Perceptual hashing: a 64-bit fingerprint of what the picture looks like.
# The exact MD5 hash detects byte-identical thumbnails; the phash also catches
# re-encoded or slightly changed copies. Hamming distance 0 means identical
# phash values, while <=4 of 64 bits is treated as a near duplicate to review.
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def scan_images(ds):
    """Decode every image: record size/mode, exact and perceptual hashes."""
    import imagehash

    records, corrupt = [], []
    for i in range(len(ds)):
        try:
            img = ds[i]["image"]
            img.load()
            thumb = img.convert("L").resize((16, 16)).tobytes()
            records.append({
                "i": i,
                "w": img.size[0],
                "h": img.size[1],
                "mode": img.mode,
                "hash": hashlib.md5(thumb).hexdigest(),
                "phash": int(str(imagehash.phash(img.convert("RGB"))), 16),
            })
        except Exception:
            corrupt.append(i)
    return records, corrupt


def image_stats(records, out_dir):
    w = np.array([r["w"] for r in records])
    h = np.array([r["h"] for r in records])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(w, h, s=3, alpha=0.4)
    axes[0].set_title("Width vs height")
    axes[1].hist(w / h, bins=40)
    axes[1].set_title("Aspect ratio (w/h)")
    axes[2].hist(w * h / 1e3, bins=40)
    axes[2].set_title("Area (thousand pixels)")
    save_fig(fig, out_dir, "image_stats.png")
    return {"width": [int(w.min()), int(w.mean()), int(w.max())],
            "height": [int(h.min()), int(h.mean()), int(h.max())],
            "modes": dict(Counter(r["mode"] for r in records))}


def hamming_matches(a, b=None, max_dist=4, chunk_size=512):
    """Return (i, j, distance) pairs whose 64-bit hashes are close.

    ``a`` is compared with itself when ``b is None``; each unordered pair is
    returned once. The comparison is chunked so a 10k-image split does not
    materialise the full pairwise distance matrix in memory.
    """
    hashes_a = np.asarray(a, dtype=np.uint64)
    hashes_b = hashes_a if b is None else np.asarray(b, dtype=np.uint64)
    if hashes_a.ndim != 1 or hashes_b.ndim != 1:
        raise ValueError("hashes must be one-dimensional")
    max_dist = int(max_dist)
    if max_dist < 0:
        raise ValueError("max_dist must be non-negative")

    matches = []
    for start in range(0, len(hashes_a), int(chunk_size)):
        stop = min(start + int(chunk_size), len(hashes_a))
        xor = hashes_a[start:stop, None] ^ hashes_b[None, :]
        bytes_view = xor.view(np.uint8).reshape(xor.shape[0], xor.shape[1], 8)
        distances = POPCOUNT[bytes_view].sum(axis=2)
        rows, cols = np.nonzero(distances <= max_dist)
        for row, col in zip(rows.tolist(), cols.tolist()):
            global_row = start + row
            if b is None and col <= global_row:
                continue
            matches.append((global_row, int(col), int(distances[row, col])))
    return matches


def find_duplicates(records_a, records_b=None, max_dist=4):
    """Dataset-index pairs of exact or near-duplicate images.

    With ``records_b is None`` the search is inside one split. Supplying a
    second record list searches between two splits. Exact duplicates have a
    phash distance of 0; near duplicates have distance <= ``max_dist``.
    """
    other = records_a if records_b is None else records_b
    pairs = hamming_matches(
        [record["phash"] for record in records_a],
        None if records_b is None else [record["phash"] for record in other],
        max_dist=max_dist,
    )
    return [
        (records_a[i]["i"], other[j]["i"], distance)
        for i, j, distance in pairs
    ]


def plot_duplicate_pairs(ds_a, ds_b, pairs, out_dir, name, n=6):
    """Show the closest duplicate pairs for a visual leakage review."""
    if not pairs:
        return
    pairs = sorted(pairs, key=lambda pair: pair[2])[:n]
    fig, axes = plt.subplots(2, len(pairs), figsize=(3 * len(pairs), 6), squeeze=False)
    for column, (i, j, distance) in enumerate(pairs):
        axes[0, column].imshow(ds_a[i]["image"].convert("RGB"))
        axes[0, column].set_title(f"#{i}  hash distance {distance}", fontsize=8)
        axes[1, column].imshow(ds_b[j]["image"].convert("RGB"))
        axes[1, column].set_title(f"#{j}", fontsize=8)
    for row, label in enumerate(("first split", "second split")):
        axes[row, 0].set_ylabel(label, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    save_fig(fig, out_dir, name)


# ---------- captions ----------
def caption_stats(descriptions, out_dir, typo_map=None):
    raw = [split_description(d) for d in descriptions]
    cleaned = [clean_captions(c) for c in raw]
    flat = [c for caps in cleaned for c in caps]

    if typo_map is None:
        typo_map = find_typos(flat)
    flat_fixed = [fix_typos(c, typo_map) for c in flat]

    lengths = [len(c.split()) for c in flat_fixed]
    words = Counter(w for c in flat_fixed for w in c.split())
    raw_vocab = {w for caps in raw for c in caps for w in c.lower().split()}

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].hist(lengths, bins=range(0, max(lengths) + 2))
    axes[0].set_title("Caption length (words)")
    top = words.most_common(20)
    axes[1].barh([w for w, _ in top][::-1], [n for _, n in top][::-1])
    axes[1].set_title("Top 20 words")
    save_fig(fig, out_dir, "caption_stats.png")

    return {
        "images_without_10_captions": sum(len(c) != 10 for c in raw),
        "captions_removed_as_duplicate_or_empty":
            sum(len(r) for r in raw) - sum(len(c) for c in cleaned),
        "length_min_mean_max": [min(lengths), float(np.mean(lengths)), max(lengths)],
        "vocab_raw": len(raw_vocab),
        "vocab_cleaned": len(words),
        "words_seen_once": sum(n == 1 for n in words.values()),
        "captions_with_3_or_fewer_words": sum(n <= 3 for n in lengths),
        "typos_fixed": len(typo_map),
    }, typo_map


# ---------- augmentation ----------
def augmentation_examples(ds, out_dir, image_size=128, n_images=4, n_aug=5, aug=None):
    tf = get_train_transform(image_size, aug)
    fig, axes = plt.subplots(n_images, n_aug + 1, figsize=(2.5 * (n_aug + 1), 2.5 * n_images))
    for r in range(n_images):
        img = ds[r * 100]["image"].convert("RGB")
        axes[r, 0].imshow(img.resize((image_size, image_size)))
        axes[r, 0].set_title("original" if r == 0 else "")
        for c in range(1, n_aug + 1):
            aug_img = denormalize(tf(img)).permute(1, 2, 0).numpy()
            axes[r, c].imshow(aug_img)
            axes[r, c].set_title(f"aug {c}" if r == 0 else "")
    for ax in axes.ravel():
        ax.axis("off")
    save_fig(fig, out_dir, "augmentation_examples.png")

def sample_images(ds, class_names, out_dir, n=8):
    """Grid of random-ish photos with label + first caption."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    step = max(1, len(ds) // n)
    for ax, i in zip(axes.ravel(), range(0, len(ds), step)):
        row = ds[i]
        ax.imshow(row["image"].convert("RGB"))
        caption = split_description(row["description"])[0]
        ax.set_title(class_names[row["label"]] + "\n" + textwrap.fill(caption, 35), fontsize=8)
        ax.axis("off")
    save_fig(fig, out_dir, "sample_images.png")


def save_clean_captions(descriptions, typo_map, path):
    """Final cleaned captions: list (one entry per image, same order as the dataset) of lists of strings."""
    cleaned = [[fix_typos(c, typo_map) for c in clean_captions(split_description(d))]
               for d in descriptions]
    with open(path, "w") as f:
        json.dump(cleaned, f)


# ---------- run everything ----------
def run_eda(cache_dir="data/cub", out_dir="outputs/figures", data_dir="outputs", image_size=128,
            aug=None, val_split=0.1, seed=42):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    train, test = load_data(cache_dir)
    names = get_class_names(train)
    labels = list(train["label"])
    descs = list(train["description"]) 
    test_descs = list(test["description"])
    summary = {}

    summary["classes"] = class_distribution(labels, names, out_dir)
    sample_images(train, names, out_dir)       

    tr_records, tr_corrupt = scan_images(train)
    te_records, te_corrupt = scan_images(test)
    summary["images"] = image_stats(tr_records, out_dir)
    summary["corrupt"] = {"train": tr_corrupt, "test": te_corrupt}

    train_hashes = {record["hash"] for record in tr_records}
    test_hashes = {record["hash"] for record in te_records}
    exact_train_groups = {}
    for record in tr_records:
        exact_train_groups.setdefault(record["hash"], []).append(record["i"])
    exact_train_duplicate_groups = [
        indices for indices in exact_train_groups.values() if len(indices) > 1
    ]
    exact_train_test_overlap = len(train_hashes & test_hashes)

    duplicate_train = find_duplicates(tr_records)
    duplicate_cross = find_duplicates(tr_records, te_records)
    summary["duplicate_pairs_in_train"] = len(duplicate_train)
    summary["train_test_overlap_pairs"] = len(duplicate_cross)
    # Keep the original summary names for existing report consumers. They now
    # report near-duplicate pairs, the more sensitive of the two audits.
    summary["duplicates_in_train"] = len(duplicate_train)
    summary["train_test_overlap"] = len(duplicate_cross)
    summary["exact_duplicate_groups_in_train"] = len(exact_train_duplicate_groups)
    summary["exact_train_test_overlap"] = exact_train_test_overlap
    with open(Path(data_dir) / "duplicates.json", "w") as handle:
        json.dump({
            "train_pairs": duplicate_train,
            "train_vs_test_pairs": duplicate_cross,
            "exact_train_groups": exact_train_duplicate_groups,
            "exact_train_test_overlap": exact_train_test_overlap,
        }, handle)
    plot_duplicate_pairs(train, train, duplicate_train, out_dir, "duplicates_in_train.png")
    plot_duplicate_pairs(train, test, duplicate_cross, out_dir, "duplicates_train_vs_test.png")

    typo_path = Path(data_dir) / "typo_map.json"
    reviewed = None
    if typo_path.exists():
        with open(typo_path) as f:
            reviewed = json.load(f)
    summary["captions"], typo_map = caption_stats(descs, out_dir, reviewed)
    if reviewed is None:
        with open(typo_path, "w") as f:
            json.dump(typo_map, f, indent=2)


    save_clean_captions(descs, typo_map, Path(data_dir) / "captions_train.json")
    save_clean_captions(test_descs, typo_map, Path(data_dir) / "captions_test.json")

    # Use the exact split settings as the training loaders, so EDA artefacts
    # and model data always describe the same train/validation partition.
    train_idx, val_idx = make_split(labels, val_fraction=val_split, seed=seed)
    save_split(train_idx, val_idx, Path(data_dir) / "split.json")
    vocab_caps = [fix_typos(c, typo_map)
                  for i in train_idx
                  for c in clean_captions(split_description(descs[i]))]
    vocab = Vocabulary(min_freq=3)
    vocab.build(vocab_caps)
    vocab.save(Path(data_dir) / "vocab.json")
    summary["vocab_size_min_freq_3"] = len(vocab)

    augmentation_examples(train, out_dir, image_size, aug=aug)

    with open(Path(data_dir) / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="e.g. configs/cls_scratch.yaml")
    p.add_argument("--cache_dir", default="data/cub")
    p.add_argument("--out_dir", default="outputs/figures")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))["data"] if args.config else {}
    run_eda(cfg.get("root", args.cache_dir), args.out_dir,
            image_size=cfg.get("image_size", 128), aug=cfg.get("augmentation"),
            val_split=cfg.get("val_split", 0.1), seed=cfg.get("seed", 42))