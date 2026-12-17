"""Captioning data pipeline: frozen encoder features + caption pairs.

Design (ADR-0015, ADR-0017)
----------------------------
The visual encoder is frozen, so its pooled output is a constant per image.
We therefore compute those embeddings **once** and cache them to disk; every
training and tuning trial then operates on cached vectors, which turns a
captioning trial from minutes into seconds and makes the full-budget tuning
protocol (ADR-0002) affordable.

Training samples are every ``(image, caption)`` pair - all 10 captions of
every training image (ADR-0017). The vocabulary is built from **training
captions only** (no leakage, ADR-0011).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from src.data.captions import PAD, Vocabulary, clean_caption, split_description
from src.data.dataloader import make_loader
from src.data.load_data import get_class_names, load_data
from src.data.splits import make_split
from src.data.transform import get_test_transform


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------


def image_captions(row) -> List[str]:
    """Cleaned captions of one dataset row (one per newline in ``description``)."""
    try:
        description = row["description"]
    except TypeError:
        description = row.description
    return [clean_caption(c) for c in split_description(description) if c.strip()]


def build_vocabulary(
    hf_dataset,
    indices: Sequence[int],
    min_freq: int = 3,
) -> Vocabulary:
    """Build the caption vocabulary from the given (training) indices only."""
    captions: List[str] = []
    for index in indices:
        captions.extend(image_captions(hf_dataset[index]))
    vocab = Vocabulary(min_freq=min_freq)
    vocab.build(captions)
    return vocab


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class ImageOnlyDataset(Dataset):
    """Returns transformed images; used to extract encoder embeddings."""

    def __init__(self, hf_dataset, indices, transform=None):
        self.data = hf_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        row = self.data[self.indices[i]]
        image = row["image"].convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image


class CaptionPairDataset(Dataset):
    """Yields ``(image_embedding, token_ids)`` for every caption of every image.

    Args:
        embeddings: ``[N, D]`` tensor, one row per image in ``image_indices``.
        image_indices: the dataset indices of those images.
        hf_dataset: the source dataset (for the captions).
        vocab: caption vocabulary.
        max_len: maximum token sequence length (truncated).
    """

    def __init__(
        self,
        embeddings: torch.Tensor,
        image_indices: Sequence[int],
        hf_dataset,
        vocab: Vocabulary,
        max_len: int = 30,
    ):
        self.embeddings = embeddings
        self.image_indices = list(image_indices)
        self.vocab = vocab
        self.max_len = int(max_len)
        if self.max_len < 1:
            raise ValueError("max_len must be at least 1")
        self.caption_tokens: List[List[List[int]]] = []
        for index in self.image_indices:
            captions = image_captions(hf_dataset[index])
            self.caption_tokens.append(
                [self._encode(caption) for caption in captions]
            )

    def _encode(self, caption: str) -> List[int]:
        # ``Vocabulary.encode`` includes both <sos> and <eos>. The dataset
        # stores the model inputs without <sos> (the trainer adds it), so ask
        # for one extra slot and remove only <sos>. This keeps the stored
        # sequence within max_len while preserving the final <eos> marker.
        ids = self.vocab.encode(caption, max_len=self.max_len + 1)[1:]
        return ids

    def __len__(self) -> int:
        return sum(len(tokens) for tokens in self.caption_tokens)

    def __getitem__(self, i: int):
        image_position = 0
        remaining = i
        for position, tokens in enumerate(self.caption_tokens):
            if remaining < len(tokens):
                image_position = position
                break
            remaining -= len(tokens)
        token_ids = self.caption_tokens[image_position][remaining]
        embedding = self.embeddings[image_position]
        return embedding, torch.tensor(token_ids, dtype=torch.long)


class CaptionImageDataset(Dataset):
    """Yields one ``(image_embedding, image_position)`` sample per image.

    Used for generation-based metrics (BLEU/ROUGE-L): one caption is
    generated per image and scored against all 10 references.
    """

    def __init__(self, embeddings: torch.Tensor, image_indices: Sequence[int]):
        self.embeddings = embeddings
        self.image_indices = list(image_indices)

    def __len__(self) -> int:
        return len(self.image_indices)

    def __getitem__(self, i: int):
        return self.embeddings[i], i


# ---------------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------------


def _cache_key(
    encoder_name: str,
    checkpoint: Optional[str],
    image_size: int,
    split: str,
    indices: Sequence[int],
) -> str:
    payload = json.dumps(
        {
            "encoder": encoder_name,
            "checkpoint": checkpoint,
            "image_size": image_size,
            "split": split,
            "n_indices": len(indices),
            "index_hash": hashlib.sha1(
                ",".join(str(int(i)) for i in indices).encode()
            ).hexdigest()[:12],
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


@torch.no_grad()
def extract_embeddings(
    encoder,
    hf_dataset,
    indices: Sequence[int],
    image_size: int,
    device,
    batch_size: int = 32,
    num_workers: int = 2,
) -> torch.Tensor:
    """Run the frozen encoder over a split and return ``[N, D]`` embeddings."""
    encoder.eval()
    encoder.to(device)
    transform = get_test_transform(image_size)
    dataset = ImageOnlyDataset(hf_dataset, indices, transform)
    loader = make_loader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=42,
    )
    chunks: List[torch.Tensor] = []
    for images in loader:
        images = images.to(device, non_blocking=True)
        features = encoder(images)
        if features.dim() != 2:
            raise ValueError(
                "The captioning encoder must return a pooled 2D feature vector; "
                f"got shape {tuple(features.shape)}"
            )
        chunks.append(features.float().cpu())
    return torch.cat(chunks, dim=0) if chunks else torch.zeros(0, 0)


@torch.no_grad()
def extract_feature_maps(
    encoder,
    hf_dataset,
    indices: Sequence[int],
    image_size: int,
    device,
    batch_size: int = 32,
    num_workers: int = 2,
) -> torch.Tensor:
    """Run the frozen encoder over a split and return ``[N, C, H, W]`` maps.

    The attention decoder (ADR-0027) reads the encoder's **spatial** feature
    map instead of its pooled vector, so the cache has to hold the map. The
    maps are stored in half precision: the encoder is frozen, so no precision
    is lost by the decoder's own float32 arithmetic, and the cache stays a
    quarter of the size it would be in float32.
    """
    encoder.eval()
    encoder.to(device)
    transform = get_test_transform(image_size)
    dataset = ImageOnlyDataset(hf_dataset, indices, transform)
    loader = make_loader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=42,
    )
    chunks: List[torch.Tensor] = []
    for images in loader:
        images = images.to(device, non_blocking=True)
        maps = encoder.feature_maps(images)
        if not maps:
            raise ValueError("The captioning encoder returned no feature maps.")
        feature_map = maps[-1]
        if feature_map.dim() != 4:
            raise ValueError(
                "The captioning encoder must return 4D feature maps [B, C, H, W]; "
                f"got shape {tuple(feature_map.shape)}"
            )
        chunks.append(feature_map.half().cpu())
    return torch.cat(chunks, dim=0) if chunks else torch.zeros(0, 0, 0, 0)


def load_or_build_embeddings(
    encoder,
    hf_dataset,
    indices: Sequence[int],
    encoder_name: str,
    checkpoint: Optional[str],
    image_size: int,
    device,
    cache_dir: str = "outputs/cache/captioning",
    batch_size: int = 32,
    num_workers: int = 2,
) -> Tuple[torch.Tensor, bool]:
    """Return ``(embeddings, from_cache)`` for a split.

    The cache is keyed by encoder, checkpoint, image size, split and the exact
    index list, so switching backbone or split can never mix up features.
    """
    key = _cache_key(encoder_name, checkpoint, image_size, "split", indices)
    path = Path(cache_dir) / f"embeddings_{encoder_name}_{key}.pt"
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return payload["embeddings"], True

    embeddings = extract_embeddings(
        encoder,
        hf_dataset,
        indices,
        image_size=image_size,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": embeddings,
            "indices": list(map(int, indices)),
            "encoder": encoder_name,
            "checkpoint": checkpoint,
            "image_size": image_size,
        },
        path,
    )
    return embeddings, False


def _spatial_cache_key(
    encoder_name: str,
    checkpoint: Optional[str],
    image_size: int,
    split: str,
    indices: Sequence[int],
) -> str:
    """Cache key of the *spatial* feature maps.

    The key carries the kind ("spatial"), so the pooled-vector cache of the
    round-1 runs and the feature-map cache of the attention runs can never be
    mixed up.
    """
    payload = json.dumps(
        {
            "kind": "spatial",
            "encoder": encoder_name,
            "checkpoint": checkpoint,
            "image_size": image_size,
            "split": split,
            "n_indices": len(indices),
            "index_hash": hashlib.sha1(
                ",".join(str(int(i)) for i in indices).encode()
            ).hexdigest()[:12],
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def load_or_build_feature_maps(
    encoder,
    hf_dataset,
    indices: Sequence[int],
    encoder_name: str,
    checkpoint: Optional[str],
    image_size: int,
    device,
    cache_dir: str = "outputs/cache/captioning",
    batch_size: int = 32,
    num_workers: int = 2,
) -> Tuple[torch.Tensor, bool]:
    """Return ``(feature_maps, from_cache)`` for a split.

    The feature maps are the attention decoder's input (ADR-0027); they are
    cached exactly like the pooled embeddings, so every trial of the attention
    search reuses one encoder pass.
    """
    key = _spatial_cache_key(encoder_name, checkpoint, image_size, "split", indices)
    path = Path(cache_dir) / f"featuremaps_{encoder_name}_{key}.pt"
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return payload["feature_maps"], True

    feature_maps = extract_feature_maps(
        encoder,
        hf_dataset,
        indices,
        image_size=image_size,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "feature_maps": feature_maps,
            "indices": list(map(int, indices)),
            "encoder": encoder_name,
            "checkpoint": checkpoint,
            "image_size": image_size,
        },
        path,
    )
    return feature_maps, False


def caption_collate(batch):
    """Collate ``(embedding, token_ids)`` samples, padding the token sequences.

    Captions have different lengths, so the default collate cannot stack them.
    Sequences are padded with ``<pad>`` (index 0) on the right, which the
    cross-entropy loss ignores (``ignore_index``).
    """
    embeddings = torch.stack([sample[0] for sample in batch], dim=0)
    token_ids = [sample[1] for sample in batch]
    max_len = max(int(tokens.shape[0]) for tokens in token_ids)
    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    for row, tokens in enumerate(token_ids):
        padded[row, : tokens.shape[0]] = tokens
    return embeddings, padded


# ---------------------------------------------------------------------------
# Dataloaders
# ---------------------------------------------------------------------------


def build_captioning_dataloaders(cfg: Dict):
    """Build train/val/test loaders for captioning.

    Args:
        cfg: the ``data:`` section of the YAML. Keys: ``root``, ``image_size``,
            ``batch_size``, ``num_workers``, ``val_split``, ``seed``,
            ``subset``, ``max_len``, ``min_freq``, ``encoder``,
            ``encoder_checkpoint``, ``cache_dir``, ``features``.

    Returns:
        ``(train_loader, val_loader, test_loader, meta)``. Batches are
        ``(embedding[D], token_ids[T])``. ``meta`` additionally carries the
        vocabulary, the image-level loaders used for generation metrics and
        the embedding dimension.

    ``features: spatial`` swaps the pooled embedding for the encoder's
    feature map, which the attention decoder needs (ADR-0027). The batches
    are then ``(map[C, H, W], token_ids[T])``.
    """
    train_data, test_data = load_data(cfg.get("root", "data/cub"))
    size = int(cfg.get("image_size", 224))
    max_len = int(cfg.get("max_len", 30))
    feature_kind = str(cfg.get("features", "pooled")).lower()
    if feature_kind not in {"pooled", "spatial"}:
        raise ValueError(
            f"Unknown data.features '{feature_kind}'. Use 'pooled' or 'spatial'."
        )

    labels = list(train_data["label"])
    train_idx, val_idx = make_split(
        labels, cfg.get("val_split", 0.1), cfg.get("seed", 42)
    )
    if cfg.get("subset"):
        train_idx = train_idx[: int(cfg["subset"])]

    encoder_name = cfg.get("encoder", "resnet50")
    checkpoint = cfg.get("encoder_checkpoint")
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not cfg.get("force_cpu") else "cpu"
    )

    from src.models import build_encoder
    from src.models.colorization import load_m1_encoder_weights

    encoder_kwargs = dict(cfg.get("encoder_kwargs") or {})
    if encoder_name != "scratch_cnn":
        encoder_kwargs.setdefault("pretrained", False)
    encoder = build_encoder(encoder_name, **encoder_kwargs)
    if checkpoint:
        load_m1_encoder_weights(encoder, checkpoint, verbose=False)
    for param in encoder.parameters():
        param.requires_grad_(False)
    encoder.eval()

    cache_dir = cfg.get("cache_dir", "outputs/cache/captioning")
    embedding_batch_size = int(cfg.get("embedding_batch_size", 32))
    num_workers = int(cfg.get("num_workers", 2))

    loader_fn = (
        load_or_build_feature_maps if feature_kind == "spatial" else load_or_build_embeddings
    )
    train_features, _ = loader_fn(
        encoder,
        train_data,
        train_idx,
        encoder_name,
        checkpoint,
        size,
        device,
        cache_dir=cache_dir,
        batch_size=embedding_batch_size,
        num_workers=num_workers,
    )
    val_features, _ = loader_fn(
        encoder,
        train_data,
        val_idx,
        encoder_name,
        checkpoint,
        size,
        device,
        cache_dir=cache_dir,
        batch_size=embedding_batch_size,
        num_workers=num_workers,
    )
    test_features, _ = loader_fn(
        encoder,
        test_data,
        range(len(test_data)),
        encoder_name,
        checkpoint,
        size,
        device,
        cache_dir=cache_dir,
        batch_size=embedding_batch_size,
        num_workers=num_workers,
    )

    vocab = build_vocabulary(
        train_data, train_idx, min_freq=int(cfg.get("min_freq", 3))
    )

    train_ds = CaptionPairDataset(train_features, train_idx, train_data, vocab, max_len)
    val_ds = CaptionPairDataset(val_features, val_idx, train_data, vocab, max_len)
    test_ds = CaptionPairDataset(test_features, range(len(test_data)), test_data, vocab, max_len)

    val_image_ds = CaptionImageDataset(val_features, val_idx)
    test_image_ds = CaptionImageDataset(test_features, range(len(test_data)))

    bs = int(cfg.get("batch_size", 64))
    seed = int(cfg.get("seed", 42))
    train_loader = make_loader(
        train_ds,
        bs,
        shuffle=True,
        num_workers=0,
        seed=seed,
        collate_fn=caption_collate,
    )
    val_loader = make_loader(
        val_ds,
        bs,
        shuffle=False,
        num_workers=0,
        seed=seed,
        collate_fn=caption_collate,
    )
    test_loader = make_loader(
        test_ds,
        bs,
        shuffle=False,
        num_workers=0,
        seed=seed,
        collate_fn=caption_collate,
    )
    val_image_loader = make_loader(
        val_image_ds, bs, shuffle=False, num_workers=0, seed=seed
    )
    test_image_loader = make_loader(
        test_image_ds, bs, shuffle=False, num_workers=0, seed=seed
    )

    class_names = get_class_names(train_data)
    references = {
        "val": [image_captions(train_data[index]) for index in val_idx],
        "test": [image_captions(test_data[index]) for index in range(len(test_data))],
    }
    # The training captions are needed for the trivial "most frequent caption"
    # baseline the evaluation reports next to the model.
    train_references = [image_captions(train_data[index]) for index in train_idx]
    feature_shape = (
        tuple(int(v) for v in train_features.shape[1:])
        if train_features.dim() > 1
        else ()
    )
    meta = {
        "vocab": vocab,
        "vocab_size": len(vocab),
        "image_size": size,
        "max_len": max_len,
        "embedding_dim": int(train_features.shape[1]) if train_features.numel() else 0,
        "feature_kind": feature_kind,
        "feature_shape": feature_shape,
        "encoder": encoder_name,
        "encoder_checkpoint": checkpoint,
        "num_classes": len(class_names),
        "class_names": class_names,
        "image_loaders": {"val": val_image_loader, "test": test_image_loader},
        "references": references,
        "train_references": train_references,
        "train_indices": list(map(int, train_idx)),
        "val_indices": list(map(int, val_idx)),
    }
    return train_loader, val_loader, test_loader, meta
