"""Datasets and transforms."""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.common import INPUT_SIZE


def eval_transform(mean, std):
    return T.Compose([
        T.ToImage(), T.Resize((INPUT_SIZE, INPUT_SIZE), antialias=True),
        T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std),
    ])


def train_transform(mean, std):
    """Augmentations that preserve DR lesions (no blur, no heavy colour shifts).

    Fundus images have no canonical orientation within a dataset (left/right
    eyes, camera rotation), so full rotations and flips are label-preserving.
    """
    return T.Compose([
        T.ToImage(),
        T.RandomResizedCrop(INPUT_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05), antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomRotation(180),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std),
    ])


def load_split(splits_csv, split):
    df = pd.read_csv(splits_csv)
    return df[df.split == split].reset_index(drop=True)


class FundusDataset(Dataset):
    """Reads the cached 256x256 cropped fundus images.

    If ``view_seed`` is given, the random augmentation for (index, view) is
    seeded deterministically, so every model sees identical augmented views.
    """

    def __init__(self, df, img_dir, transform, view=0, view_seed=None):
        self.df, self.img_dir, self.transform = df, img_dir, transform
        self.view, self.view_seed = view, view_seed

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.img_dir, f"{r.id_code}.png")).convert("RGB")
        if self.view_seed is not None:
            torch.manual_seed(self.view_seed + i * 1000 + self.view)
        return self.transform(img), int(r.diagnosis)


class CachedFeatureDataset(Dataset):
    """Serves cached trunk activations; picks a random augmented view per call."""

    def __init__(self, feats, labels, random_view=True):
        self.feats, self.labels, self.random_view = feats, labels, random_view

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        k = np.random.randint(self.feats.shape[1]) if self.random_view else 0
        return torch.from_numpy(np.asarray(self.feats[i, k], dtype=np.float32)), int(self.labels[i])
