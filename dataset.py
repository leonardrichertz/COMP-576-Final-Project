"""Shared data code: class names, transforms, split loading, and the Dataset.

train.py, evaluate.py, and demo.py all import from here, so the webcam sees exactly
the same preprocessing as the model did during training.
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = [
    "safe driving",          # c0
    "texting - right",       # c1
    "phone - right",         # c2
    "texting - left",        # c3
    "phone - left",          # c4
    "operating radio",       # c5
    "drinking",              # c6
    "reaching behind",       # c7
    "hair and makeup",       # c8
    "talking to passenger",  # c9
]
SAFE = 0  # binary alert: everything except c0 counts as distracted

IMG_SIZE = (224, 224)  # (height, width) fed to the model
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet stats (needed for pretrained ResNet)


def eval_transform() -> T.Compose:
    return T.Compose([T.Resize(IMG_SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform(augment: bool) -> T.Compose:
    if not augment:
        return eval_transform()
    # No RandomHorizontalFlip: flipping turns "texting - right" into "texting - left".
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(1.1, 1.45)),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def load_split(splits_csv: str, split: str, fold: int) -> dict[str, pd.DataFrame]:
    """Fold `fold` is test, fold `fold+1` is validation, the remaining folds are training."""
    df = pd.read_csv(splits_csv)
    col = {"driver": "driver_fold", "random": "random_fold"}[split]
    n_folds = df[col].nunique()
    if not 0 <= fold < n_folds:
        raise ValueError(f"--fold must be in [0, {n_folds - 1}]")
    val_fold = (fold + 1) % n_folds
    return {
        "train": df[~df[col].isin([fold, val_fold])].reset_index(drop=True),
        "val": df[df[col] == val_fold].reset_index(drop=True),
        "test": df[df[col] == fold].reset_index(drop=True),
    }


class DriverDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: str, transform):
        self.paths = [Path(root) / p for p in df.path]
        self.labels = df.label.tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.labels[i]
