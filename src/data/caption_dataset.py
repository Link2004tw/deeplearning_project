import random

import torch
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    def __init__(self, hf_dataset, indices, captions, vocab, transform=None, max_len=30, train=True):
        self.data = hf_dataset
        self.indices = [int(i) for i in indices]
        self.captions = captions
        self.vocab = vocab
        self.transform = transform
        self.max_len = max_len
        self.train = train

    def __len__(self):
        return len(self.indices)

    def references(self, i):
        """All cleaned reference captions of item i"""
        return self.captions[self.indices[i]]

    def __getitem__(self, i):
        row = self.indices[i]
        image = self.data[row]["image"].convert("RGB")
        if self.transform:
            image = self.transform(image)
        caps = self.captions[row]
        text = random.choice(caps) if self.train else caps[0]
        return image, torch.tensor(self.vocab.encode(text, self.max_len), dtype=torch.long)


class CaptionCollate:

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        images = torch.stack([b[0] for b in batch])
        lengths = torch.tensor([len(b[1]) for b in batch])
        caps = torch.full((len(batch), int(lengths.max())), self.pad_id, dtype=torch.long)
        for k, (_, c) in enumerate(batch):
            caps[k, : len(c)] = c
        return images, caps, lengths