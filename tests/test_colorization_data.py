import numpy as np
import torch
from PIL import Image

from src.data.colorization_dataset import MEAN, STD, ColorizationDataset


def _fake_ds(n=4):
    rng = np.random.default_rng(0)
    return [{"image": Image.fromarray(rng.integers(0, 255, (301, 500, 3), dtype=np.uint8)), "label": 0}
            for _ in range(n)]


def _undo_norm(gray):
    return gray * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)


def _check_pair(gray, color, size):
    assert gray.shape == color.shape == (3, size, size)
    assert gray.dtype == color.dtype == torch.float32
    assert 0.0 <= float(color.min()) and float(color.max()) <= 1.0
    g = _undo_norm(gray)
    assert torch.allclose(g[0], g[1], atol=1e-5) and torch.allclose(g[0], g[2], atol=1e-5)  
    expected = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]                      
    assert torch.allclose(g[0], expected, atol=0.01)                                         


def test_train_pairs_are_aligned_despite_random_aug():
    ds = ColorizationDataset(_fake_ds(), range(4), image_size=64, train=True, rotation_degrees=10)
    for _ in range(5):                       
        for i in range(4):
            _check_pair(*ds[i], 64)


def test_eval_pairs_are_deterministic():
    ds = ColorizationDataset(_fake_ds(), range(4), image_size=64, train=False)
    (g1, c1), (g2, c2) = ds[0], ds[0]
    assert torch.equal(g1, g2) and torch.equal(c1, c2)
    _check_pair(g1, c1, 64)
    ds = ColorizationDataset(_fake_ds(), range(4), image_size=64, train=False, resize_mode="center_crop")
    _check_pair(*ds[0], 64)