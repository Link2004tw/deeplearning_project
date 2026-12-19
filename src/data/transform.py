from torchvision import transforms
import torch

DEFAULT_AUG = {
    "crop_min_scale": 0.6,
    "flip_prob": 0.5,       
    "rotation_deg": 15,
    "color_jitter": 0.2,
    "random_erasing": 0.0,
}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

_EVAL_RESIZE_RATIO = 8 / 7


def get_train_transform(image_size=128,aug=None):
    aug = {**DEFAULT_AUG, **(aug or {})}
    steps = [transforms.RandomResizedCrop(image_size, scale=(aug["crop_min_scale"], 1.0))]
    if aug["flip_prob"] > 0:
        steps.append(transforms.RandomHorizontalFlip(aug["flip_prob"]))
    if aug["rotation_deg"] > 0:
        steps.append(transforms.RandomRotation(aug["rotation_deg"]))
    if aug["color_jitter"] > 0:
        j = aug["color_jitter"]
        steps.append(transforms.ColorJitter(brightness=j, contrast=j, saturation=j))
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    erasing_p = float(aug.get("random_erasing") or 0.0)
    if erasing_p > 0:
        steps.append(
            transforms.RandomErasing(
                p=erasing_p,
                scale=(0.02, 0.33),
                ratio=(0.3, 3.3),
            )
        )
    return transforms.Compose(steps)


def get_test_transform(image_size=128):

    resize_to = int(round(image_size * _EVAL_RESIZE_RATIO))
    return transforms.Compose([
        transforms.Resize(resize_to),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

def denormalize(tensor):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)
