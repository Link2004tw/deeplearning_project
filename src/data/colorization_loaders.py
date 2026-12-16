from torch.utils.data import DataLoader
from src.data.colorization_dataset import MEAN, STD, ColorizationDataset
from src.data.load_data import load_data
from src.data.splits import make_split


def build_colorization_dataloaders(data_cfg: dict, colorization_cfg: dict | None = None):
    c = colorization_cfg or {}
    size = data_cfg.get("image_size", 128)
    mode = data_cfg.get("resize_mode", "squash")

    train_hf, test_hf = load_data(data_cfg.get("root", "data/cub"))
    labels = list(train_hf["label"])
    train_idx, val_idx = make_split(labels, data_cfg.get("val_split", 0.1), data_cfg.get("seed", 42))
    if data_cfg.get("subset"):
        train_idx = train_idx[: data_cfg["subset"]]

    aug = dict(crop_scale=c.get("crop_scale", (0.6, 1.0)), flip_p=c.get("flip_p", 0.5),
               rotation_degrees=c.get("rotation_degrees", 0))
    train_ds = ColorizationDataset(train_hf, train_idx, size, True, mode, **aug)
    val_ds = ColorizationDataset(train_hf, val_idx, size, False, mode)
    test_ds = ColorizationDataset(test_hf, range(len(test_hf)), size, False, mode)

    bs, nw = data_cfg.get("batch_size", 32), data_cfg.get("num_workers", 0)
    return (DataLoader(train_ds, bs, shuffle=True, num_workers=nw),
            DataLoader(val_ds, bs, shuffle=False, num_workers=nw),
            DataLoader(test_ds, bs, shuffle=False, num_workers=nw))


if __name__ == "__main__":
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    train, _, _ = build_colorization_dataloaders(
        {"root": "data/cub", "image_size": 128, "batch_size": 8, "num_workers": 0, "val_split": 0.1, "seed": 42})
    gray, color = next(iter(train))
    print(gray.shape, color.shape, "color range:", float(color.min()), float(color.max()))

    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(2, 8, figsize=(20, 5))
    for k in range(8):
        axes[0, k].imshow((gray[k] * std + mean).clamp(0, 1).permute(1, 2, 0)); axes[0, k].axis("off")
        axes[1, k].imshow(color[k].permute(1, 2, 0)); axes[1, k].axis("off")
    axes[0, 0].set_title("gray input"); axes[1, 0].set_title("colour target")
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("outputs/figures/colorization_pairs.png", dpi=120)
    print("saved outputs/figures/colorization_pairs.png  (each column must be the SAME bird, same pose)")