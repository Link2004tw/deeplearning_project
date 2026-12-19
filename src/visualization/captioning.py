from __future__ import annotations

from pathlib import Path
import textwrap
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


    count = len(samples)
    if count == 0:
        raise ValueError("plot_caption_samples needs at least one sample")

    has_images = any(sample.get("image") is not None for sample in samples)
    rows = 2 if has_images else 1
    wrap_width = 38
    fig, axes = plt.subplots(
        rows,
        count,
        figsize=(3.4 * count, 5.8 if has_images else 3.2),
        gridspec_kw={"height_ratios": [1.0, 1.15]} if has_images else None,
        squeeze=False,
    )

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
        lines: List[str] = [
            textwrap.fill(f"Pred: {sample.get('generated', '')}", width=wrap_width)
        ]
        references = list(sample.get("references", []))[:max_references]
        for idx, reference in enumerate(references, start=1):
            lines.append(textwrap.fill(f"Ref {idx}: {reference}", width=wrap_width))
        text = "\n\n".join(lines)
        text_axis.text(
            0.0,
            0.98,
            text,
            va="top",
            ha="left",
            fontsize=8,
            transform=text_axis.transAxes,
        )

    if title:
        fig.suptitle(title, y=1.01)
    fig.tight_layout()
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig
