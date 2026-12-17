import torch

from src.data.transform import MEAN, STD

PSNR_CAP_DB = 100.0


def mae_per_image(pred, target):
    return (pred - target).abs().flatten(1).mean(dim=1)


def psnr_per_image(pred, target, max_val=1.0):
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return (10 * torch.log10(max_val ** 2 / mse)).clamp_max(PSNR_CAP_DB)


@torch.no_grad()
def evaluate_colorization(model, loader, device, postprocess=None):
    """Run the model on (gray, color) batches. `postprocess` maps the raw model output to [0, 1]
    (default: clamp). If the model ends with tanh (range -1..1) pass  lambda x: (x + 1) / 2."""
    model.eval()
    post = postprocess or (lambda x: x.clamp(0, 1))
    maes, psnrs = [], []
    for gray, color in loader:
        pred = post(model(gray.to(device))).cpu()
        maes.append(mae_per_image(pred, color))
        psnrs.append(psnr_per_image(pred, color))
    maes, psnrs = torch.cat(maes), torch.cat(psnrs)
    return {"mae": maes.mean().item(), "psnr": psnrs.mean().item(), "n_images": len(maes)}


@torch.no_grad()
def evaluate_gray_baseline(loader):
    """Score of 'just show the gray image as the answer'. A trained model must beat this."""
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    maes, psnrs = [], []
    for gray, color in loader:
        pred = (gray * std + mean).clamp(0, 1)          # undo the ImageNet normalization
        maes.append(mae_per_image(pred, color))
        psnrs.append(psnr_per_image(pred, color))
    maes, psnrs = torch.cat(maes), torch.cat(psnrs)
    return {"mae": maes.mean().item(), "psnr": psnrs.mean().item(), "n_images": len(maes)}
