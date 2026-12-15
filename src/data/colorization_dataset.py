import random

import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ColorizationDataset(Dataset):
    def __init__(self, hf_ds, indices, image_size=128, train=True, resize_mode="squash",
                 crop_scale=(0.6, 1.0), flip_p=0.5, rotation_degrees=0):
        self.ds = hf_ds
        self.indices = [int(i) for i in indices]
        self.image_size = image_size
        self.train = train
        self.resize_mode = resize_mode
        self.crop_scale = tuple(crop_scale)
        self.flip_p = flip_p
        self.rotation_degrees = rotation_degrees

    def __len__(self):
        return len(self.indices)

    def _geometry(self, img):
        """Shape/position changes only, applied ONCE to the colour image."""
        s = self.image_size
        if not self.train:                              # val/test: deterministic
            if self.resize_mode == "center_crop":
                return TF.center_crop(TF.resize(img, s), s)
            return TF.resize(img, [s, s])
        i, j, h, w = T.RandomResizedCrop.get_params(img, scale=self.crop_scale, ratio=(0.75, 1.333))
        img = TF.resized_crop(img, i, j, h, w, [s, s])
        if random.random() < self.flip_p:
            img = TF.hflip(img)
        if self.rotation_degrees:                     
            img = TF.rotate(img, random.uniform(-self.rotation_degrees, self.rotation_degrees))
        return img

    def __getitem__(self, i):
        img = self.ds[self.indices[i]]["image"].convert("RGB")
        color_img = self._geometry(img)
        gray_img = TF.rgb_to_grayscale(color_img, num_output_channels=3)   
        color = TF.to_tensor(color_img)                                   
        gray = TF.normalize(TF.to_tensor(gray_img), MEAN, STD)
        return gray, color