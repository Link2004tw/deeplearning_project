"""Diagnostic: how fast is the colorization data pipeline on its own?

Run: PYTHONPATH=. .venv/bin/python scripts/bench_dataloader.py [batch_size] [num_workers]

The `__main__` guard matters: Python 3.14 starts DataLoader workers with
`forkserver`, which re-imports the parent's __main__ module in the child.
"""

import sys
import time


def main() -> None:
    from src.data.colorization import build_colorization_dataloaders

    batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    cfg = {
        "root": "data/cub",
        "image_size": 224,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "val_split": 0.1,
        "seed": 42,
        "rebalance_bins": 10,
        "rebalance_gamma": 0.5,
        "histogram_max_images": 200,
    }

    t0 = time.time()
    train_loader, _, _, _ = build_colorization_dataloaders(cfg)
    print(f"loader build: {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    count = 0
    for index, (lightness, ab) in enumerate(train_loader):
        count += lightness.shape[0]
        if index == 60:
            break
    elapsed = time.time() - t0
    print(
        f"data only (bs={batch_size}, workers={num_workers}): "
        f"{count} images in {elapsed:.1f}s -> {count / elapsed:.0f} img/s",
        flush=True,
    )


if __name__ == "__main__":
    main()
