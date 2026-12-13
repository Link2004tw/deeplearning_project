"""Visualization for captioning: generated caption next to the references.

Row layout mirrors the colorization figure so the two tasks read the same
way in the report: image on top, generated caption below it, reference
captions listed underneath.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_caption_samples(
    samples: Sequence[Dict],
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    max_references: int = 3,
):
    """Build the "generated vs reference captions" figure.

    Args:
        samples: each item is ``{"generated": str, "references": list[str]}``
            and may carry an ``"image"`` (HWC uint8 array). When no sample
            has an image the figure is a single row of caption panels - the
            captioning pipeline works on cached embeddings and does not hold
            the images themselves.
        save_path: optional path to save the figure.
        title: optional figure title.
        max_references: how many references to show per sample.

    Returns:
        The matplotlib ``Figure``.
    """
    count = len(samples)
    if count == 0:
        raise ValueError("plot_caption_samples needs at least one sample")

    has_images = any(sample.get("image") is not None for sample in samples)
    rows = 2 if has_images else 1
    fig, axes = plt.subplots(rows, count, figsize=(3.2 * count, 5.2 if has_images else 2.6), squeeze=False)

    for col, sample in enumerate(samples):
        if has_images:
            image = sample.get("image")
            if image is not None:
                axes[0][col].imshow(np.asarray(image))
            axes[0][col].set_xticks([])
            axes[0][col].set_yticks([])
            axes[0][col].set_title(f"#{col + 1}", fontsize=10)
            text_axis = axes[1][col]
        else:
            text_axis = axes[0][col]

        text_axis.axis("off")
        text = f"generated: {sample.get('generated', '')}\n"
        references = list(sample.get("references", []))[:max_references]
        for reference in references:
            text += f"ref: {reference}\n"
        text_axis.text(
            0.0,
            1.0,
            text,
            va="top",
            ha="left",
            fontsize=8,
            wrap=True,
            transform=text_axis.transAxes,
        )

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
