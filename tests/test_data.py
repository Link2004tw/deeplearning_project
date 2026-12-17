"""Reproducibility and data-contract tests."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from src.data.dataloader import make_loader, reset_loader_seed, seed_worker
from src.data.eda import find_duplicates, hamming_matches, scan_images
from src.data.splits import make_split


class _RandomRows(Dataset):
    """A dataset whose augmentation-style draws expose worker RNG state."""

    def __init__(self, size: int):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.tensor(
            [index, random.random(), float(np.random.rand()), float(torch.rand(1))],
            dtype=torch.float32,
        )


def test_same_seed_produces_the_same_shuffled_order():
    dataset = _RandomRows(64)
    first = make_loader(dataset, batch_size=8, shuffle=True, seed=123)
    second = make_loader(dataset, batch_size=8, shuffle=True, seed=123)

    first_orders = [batch[:, 0].tolist() for batch in first]
    second_orders = [batch[:, 0].tolist() for batch in second]
    assert first_orders == second_orders
    assert len(first_orders) == 8


def test_different_seeds_produce_different_orders():
    dataset = _RandomRows(256)
    first = [batch[:, 0].tolist() for batch in make_loader(dataset, 16, shuffle=True, seed=1)]
    second = [batch[:, 0].tolist() for batch in make_loader(dataset, 16, shuffle=True, seed=2)]
    assert first != second


def test_worker_rng_is_reproducible():
    dataset = _RandomRows(32)
    first = [batch.flatten().tolist() for batch in make_loader(
        dataset, batch_size=4, shuffle=True, num_workers=2, seed=7
    )]
    second = [batch.flatten().tolist() for batch in make_loader(
        dataset, batch_size=4, shuffle=True, num_workers=2, seed=7
    )]
    assert first == second


def test_loader_validates_configuration():
    dataset = _RandomRows(4)
    with pytest.raises(ValueError, match="batch_size"):
        make_loader(dataset, batch_size=0)
    with pytest.raises(ValueError, match="num_workers"):
        make_loader(dataset, batch_size=2, num_workers=-1)


def test_reset_loader_seed_restores_a_sampler_stream():
    dataset = _RandomRows(128)
    loader = make_loader(dataset, batch_size=8, shuffle=True, seed=11)
    first = [batch[:, 0].tolist() for batch in loader]
    reset_loader_seed(loader, 11)
    second = [batch[:, 0].tolist() for batch in loader]
    assert first == second


def test_seed_worker_seeds_python_and_numpy():
    torch.manual_seed(123)
    # The worker initializer reads the process generator when called directly.
    seed_worker(0)
    first = (random.random(), float(np.random.rand()))
    torch.manual_seed(123)
    seed_worker(0)
    second = (random.random(), float(np.random.rand()))
    assert first == second


def test_make_split_is_stratified_and_deterministic():
    labels = [index % 4 for index in range(400)]
    train_a, val_a = make_split(labels, val_fraction=0.2, seed=17)
    train_b, val_b = make_split(labels, val_fraction=0.2, seed=17)
    assert train_a == train_b
    assert val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert len(train_a) + len(val_a) == len(labels)
    for label in range(4):
        assert sum(labels[index] == label for index in val_a) == 20


def test_hamming_matches_uses_known_bit_distances():
    matches = hamming_matches([0, 1, 3], max_dist=1)
    assert matches == [(0, 1, 1), (1, 2, 1)]


def test_find_duplicates_maps_hashes_to_dataset_indices():
    records = [
        {"i": 10, "phash": 0},
        {"i": 20, "phash": 1},
        {"i": 30, "phash": 15},
    ]
    assert find_duplicates(records, max_dist=1) == [(10, 20, 1)]


def test_scan_images_records_exact_and_perceptual_hashes():
    class _FakeImages:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            from PIL import Image

            generator = np.random.default_rng(100 + index)
            array = generator.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            return {"image": Image.fromarray(array)}

    records, corrupt = scan_images(_FakeImages())
    assert corrupt == []
    assert records[0]["hash"] != records[1]["hash"]
    assert records[0]["phash"] != records[1]["phash"]

    identical = _FakeImages()
    records_again, _ = scan_images(identical)
    assert [record["hash"] for record in records_again] == [
        record["hash"] for record in records
    ]
    assert [record["phash"] for record in records_again] == [
        record["phash"] for record in records
    ]
