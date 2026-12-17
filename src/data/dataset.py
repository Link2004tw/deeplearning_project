import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.load_data import get_class_names, load_data
from src.data.splits import make_split
from src.data.transform import get_test_transform, get_train_transform


class CUBDataset(Dataset):
    """Wraps the HuggingFace dataset; returns (image_tensor, label)."""

    def __init__(self, hf_dataset, indices, transform=None):
        self.data = hf_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.data[self.indices[i]]
        image = row["image"].convert("RGB")   
        if self.transform:
            image = self.transform(image)
        return image, row["label"]


def _seed_worker(worker_id):
    """Give every DataLoader worker its own reproducible seed (augmentation uses random/numpy)."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(ds, batch_size, shuffle, num_workers=0, seed=42, collate_fn=None):
    """The ONE place where DataLoaders are built (classification, colorization, captioning all use it)."""
    g = torch.Generator()
    g.manual_seed(seed)                       # same seed -> same shuffling order on every run
    return DataLoader(ds, batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), generator=g,
                      worker_init_fn=_seed_worker, persistent_workers=num_workers > 0,
                      collate_fn=collate_fn)


def build_dataloaders(cfg: dict):
    """
    cfg = the `data:` section of the YAML. Keys (all optional):
      root, image_size, batch_size, num_workers, val_split, seed, subset, augmentation
    Returns: train_loader, val_loader, test_loader, meta
    meta = {"num_classes": int, "class_names": list[str]}
    """
    train_data, test_data = load_data(cfg.get("root", "data/cub"))
    size = cfg.get("image_size", 128)

    labels = list(train_data["label"])        
    train_idx, val_idx = make_split(labels, cfg.get("val_split", 0.1), cfg.get("seed", 42))

    if cfg.get("subset"):
        train_idx = train_idx[: cfg["subset"]]

    train_tf = get_train_transform(size, cfg.get("augmentation"))
    eval_tf = get_test_transform(size)

    train_ds = CUBDataset(train_data, train_idx, train_tf)
    val_ds = CUBDataset(train_data, val_idx, eval_tf)      
    test_ds = CUBDataset(test_data, range(len(test_data)), eval_tf)

    bs, nw, seed = cfg.get("batch_size", 32), cfg.get("num_workers", 0), cfg.get("seed", 42)
    train_loader = make_loader(train_ds, bs, True, nw, seed)
    val_loader = make_loader(val_ds, bs, False, nw, seed)
    test_loader = make_loader(test_ds, bs, False, nw, seed)

    class_names = get_class_names(train_data)
    meta = {"num_classes": len(class_names), "class_names": class_names}
    return train_loader, val_loader, test_loader, meta