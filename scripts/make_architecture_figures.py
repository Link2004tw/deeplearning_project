#!/usr/bin/env python3
"""Draw the two architecture diagrams referenced by ``docs/report.tex``.

Writes:
    docs/figures/colorization_architecture.png
    docs/figures/captioning_architecture.png

The generated PNGs are committed, so this script only has to be re-run if
the architecture changes. Run before building the PDF:

    PYTHONPATH=. .venv/bin/python scripts/make_architecture_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "figures"

# palette (soft fills, dark edges)
ENC = "#dbeafe"   # blue    - encoder blocks
DEC = "#fde68a"   # amber   - decoder / trainable blocks
DATA = "#e5e7eb"  # grey    - inputs / intermediate tensors
OUT = "#bbf7d0"   # green   - outputs
FROZEN = "#e0e7ff"  # indigo - frozen encoder
EDGE = "#374151"
NOTE = "#4b5563"


def box(ax, x, y, w, h, text, fc, fontsize=9, weight="normal"):
    """Draw a rounded box centred on (x + w/2, y + h/2) and return its rect."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=0.8",
            linewidth=1.3, edgecolor=EDGE, facecolor=fc,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight)
    return x, y, w, h


def arrow(ax, p1, p2, ls="-", color=EDGE, lw=1.5, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p1, p2, arrowstyle="-|>", mutation_scale=13, linewidth=lw,
            linestyle=ls, color=color, shrinkA=0, shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def _canvas(width, height):
    # Boxes and notes are laid out on a 0-100 grid on both axes; ``figsize``
    # sets the aspect ratio of the final image.
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def colorization_architecture() -> Path:
    """Task 2.1: grayscale L -> frozen/partial M1 encoder -> U-Net -> ab."""
    fig, ax = _canvas(13, 5.2)
    Y, H = 42, 20  # main row

    box(ax, 1, Y, 11, H, "Grayscale input\n$L$ (1×H×W)", DATA)
    box(ax, 17, Y - 3, 19, H + 6, "M1 encoder\nResNet-50 (M1 weights)\nlayer4 + decoder trained", ENC)
    box(ax, 41, Y - 3, 19, H + 6, "U-Net decoder\nupsampling blocks\n+ skip concatenation", DEC)
    box(ax, 65, Y, 9, H, "predicted\n$ab$ (2×H×W)", DEC)
    box(ax, 77, Y, 9, H, "Lab → RGB\nreconstruction", DATA)
    box(ax, 89, Y, 10, H, "Colorized\noutput", OUT)

    arrow(ax, (12.6, Y + H / 2), (16.6, Y + H / 2))
    arrow(ax, (36.6, Y + H / 2), (40.6, Y + H / 2))
    arrow(ax, (60.6, Y + H / 2), (64.6, Y + H / 2))
    arrow(ax, (74.6, Y + H / 2), (76.6, Y + H / 2))
    arrow(ax, (86.6, Y + H / 2), (88.6, Y + H / 2))

    # skip connections: encoder stage feature maps (F1..F4) -> decoder blocks
    enc_x = [19.5, 24.0, 28.5, 33.0]
    dec_x = [43.5, 48.0, 52.5, 57.0]
    for sx, dx in zip(enc_x, dec_x):
        arrow(ax, (sx, Y - 3.6), (dx, Y - 3.6), ls="--", color=NOTE, lw=1.2, rad=-0.28)
    ax.text(38.0, 6.5, "skip connections: feature maps $F_1 \\ldots F_4$",
            ha="center", va="center", fontsize=8, color=NOTE, style="italic")

    # training / loss note
    ax.text(70.0, 85, "Training target: ground-truth $ab$",
            ha="center", va="center", fontsize=8.5, color=NOTE)
    ax.text(70.0, 76, "loss: class-rebalanced L1 on $ab$",
            ha="center", va="center", fontsize=8, color=NOTE)
    ax.text(70.0, 67, "evaluation: PSNR / SSIM / L1, compared against the grayscale input",
            ha="center", va="center", fontsize=8, color=NOTE)

    out = OUT_DIR / "colorization_architecture.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def captioning_architecture() -> Path:
    """Task 2.2: frozen M1 encoder -> cached vector -> LSTM -> beam search."""
    fig, ax = _canvas(14, 5.4)
    Y, H = 46, 20

    box(ax, 1, Y, 9, H, "Image\n3×224×224", DATA)
    box(ax, 12, Y - 3, 15, H + 6, "Frozen M1 encoder\nResNet-50\n(no gradients)", FROZEN)
    box(ax, 29, Y, 12, H, "Pooled vector\n2048-d (cached\nonce per split)", DATA)
    box(ax, 43, Y, 11, H, "Linear projection\n→ initial LSTM\nstate $(h_0, c_0)$", DEC)
    box(ax, 56, Y - 3, 13, H + 6, "LSTM decoder\n512 hidden\n256-d embedding", DEC)
    box(ax, 71, Y, 11, H, "Linear + softmax\nover vocabulary\n(1,568 tokens)", DEC)
    box(ax, 84, Y, 15, H, "Beam search ($k=5$)\nscore / length\n→ generated caption", OUT)

    arrow(ax, (10.6, Y + H / 2), (11.6, Y + H / 2))
    arrow(ax, (27.6, Y + H / 2), (28.6, Y + H / 2))
    arrow(ax, (41.6, Y + H / 2), (42.6, Y + H / 2))
    arrow(ax, (54.6, Y + H / 2), (55.6, Y + H / 2))
    arrow(ax, (69.6, Y + H / 2), (70.6, Y + H / 2))
    arrow(ax, (82.6, Y + H / 2), (83.6, Y + H / 2))

    # autoregressive loop: predicted token -> embedding -> next LSTM step
    y_loop = 22
    ax.plot([76.5, 76.5], [Y - 0.4, y_loop], color=NOTE, lw=1.3, ls="--")
    ax.plot([76.5, 62.5], [y_loop, y_loop], color=NOTE, lw=1.3, ls="--")
    arrow(ax, (62.5, y_loop), (62.5, Y - 3.6), color=NOTE, lw=1.3, ls="--")
    ax.text(69.5, y_loop - 5.5,
            "previous token → embedding (teacher forcing in training,\n"
            "own prediction at inference) — autoregressive decoding",
            ha="center", va="center", fontsize=8, color=NOTE, style="italic")

    ax.text(50.0, 90, "Encoder frozen; only the embedding / projection / LSTM / linear head are trained",
            ha="center", va="center", fontsize=8.5, color=NOTE)
    ax.text(50.0, 80, "Training: cross-entropy on all 10 captions per image, teacher forcing",
            ha="center", va="center", fontsize=8, color=NOTE)
    ax.text(50.0, 70, "Inference: beam search (k=5), length-normalised score",
            ha="center", va="center", fontsize=8, color=NOTE)

    out = OUT_DIR / "captioning_architecture.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (colorization_architecture(), captioning_architecture()):
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
