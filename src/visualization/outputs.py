import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _denorm(x):
    """[3,H,W] ImageNet-normalized -> [H,W,3] in [0,1]."""
    from src.data.transform import MEAN, STD          # imported here so this file works without torch
    x = _np(x) * np.array(STD).reshape(3, 1, 1) + np.array(MEAN).reshape(3, 1, 1)
    return np.clip(x, 0, 1).transpose(1, 2, 0)


def _hwc01(x):
    """[3,H,W] already in [0,1] -> [H,W,3]."""
    return np.clip(_np(x), 0, 1).transpose(1, 2, 0)


def plot_colorization_results(gray, pred, target, save_path, n=8):
    """Rows: gray input / model prediction / ground truth. gray is normalized, pred and target are in [0,1].
    The title of each prediction shows that image's PSNR (dB)."""
    n = min(n, len(gray))
    fig, axes = plt.subplots(3, n, figsize=(2.4 * n, 7.5), squeeze=False)
    for k in range(n):
        p, t = _hwc01(pred[k]), _hwc01(target[k])
        mse = max(float(((p - t) ** 2).mean()), 1e-10)
        axes[0, k].imshow(_denorm(gray[k]))
        axes[1, k].imshow(p); axes[1, k].set_title(f"{10 * np.log10(1 / mse):.1f} dB", fontsize=9)
        axes[2, k].imshow(t)
    for r, name in enumerate(["gray input", "prediction", "ground truth"]):
        axes[r, 0].set_ylabel(name, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    _save(fig, save_path)


def plot_caption_results(images, generated, references, save_path, n=6, cols=3, max_refs=2):
    """Each cell: the image, the generated caption, and the first `max_refs` reference captions.
    images are normalized tensors [B,3,H,W]; generated = list[str]; references = list of list[str]."""
    n = min(n, len(images))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k in range(n):
        ax = axes.ravel()[k]
        ax.imshow(_denorm(images[k]))
        text = "GENERATED: " + textwrap.fill(generated[k], 45)
        for r in references[k][:max_refs]:
            text += "\nREF: " + textwrap.fill(r, 45)
        ax.set_title(text, fontsize=8, loc="left")
    _save(fig, save_path)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")
