"""Datasets.

Image layout   : <root>/{train,val,test}/{real,fake}/*.jpg|png
Text layout    : <dir>/{train,val,test}.csv with columns `text,label`
Label convention (both modalities): 0 = authentic / reliable, 1 = fake / misinformation.
"""
import io
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABELS = {"real": 0, "fake": 1}


class RandomJPEG:
    """Random re-compression + blur: a cheap, effective cross-dataset generalisation aid."""

    def __init__(self, p: float = 0.5, quality=(40, 95)):
        self.p, self.quality = p, quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(*self.quality))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        if random.random() < self.p / 3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
        return img


class FolderDataset(Dataset):
    def __init__(self, root: str, split: str, size: int = 224, train: bool = False):
        self.items = []
        for cls, idx in LABELS.items():
            d = Path(root) / split / cls
            if d.exists():
                for p in sorted(d.rglob("*")):
                    if p.suffix.lower() in IMG_EXT:
                        self.items.append((p, idx))
        if not self.items:
            raise FileNotFoundError(f"No images found under {Path(root) / split}/(real|fake)")
        ops = [T.Resize((size, size))]
        if train:
            ops = [RandomJPEG(), T.RandomHorizontalFlip(), *ops]
        ops.append(T.ToTensor())  # [0,1]; normalisation lives inside the model
        self.tf = T.Compose(ops)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), y


def image_loader(root, split, batch=32, size=224, workers=2, train=False):
    ds = FolderDataset(root, split, size=size, train=train)
    return DataLoader(ds, batch_size=batch, shuffle=train, num_workers=workers, drop_last=False)


class TextDataset(Dataset):
    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path).dropna(subset=["text", "label"])
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


def make_collate(tokenizer, max_len: int = 128):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_len,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        enc["texts"] = list(texts)
        return dict(enc)
    return collate


def text_loader(csv_path, tokenizer, batch=16, max_len=128, shuffle=False):
    return DataLoader(TextDataset(csv_path), batch_size=batch, shuffle=shuffle,
                      collate_fn=make_collate(tokenizer, max_len))
