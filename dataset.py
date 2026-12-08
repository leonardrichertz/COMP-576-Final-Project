"""Shared data code: class names, transforms, split loading, and the Dataset.

train.py, evaluate.py, and demo.py all import from here, so the webcam sees exactly
the same preprocessing as the model did during training.
"""
import random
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


MIRROR_SWAP = {1: 3, 3: 1, 2: 4, 4: 2}  # in a mirrored image, right-hand texting/phone looks like left-hand
FILL = tuple(round(255 * m) for m in MEAN)  # border colour for zoom-out / shift / perspective (0 after Normalize)


def mirror_label(label: int) -> int:
    return MIRROR_SWAP.get(label, label)


def train_transform(augment) -> T.Compose:
    """augment: False/None = none, True or "standard" = the original recipe, "robust" = camera-placement robust.

    "robust" targets the failures measured on unseen drivers under webcam-like changes: the person
    closer or farther, the frame shifted, tilted, seen from another angle, squashed from 16:9, blurred
    or grey. Mirroring is done by DriverDataset (mirror_p), because it must also swap left/right labels.
    """
    if not augment:
        return eval_transform()
    if augment == "robust":
        return T.Compose([
            T.RandomResizedCrop(IMG_SIZE, scale=(0.45, 1.0), ratio=(1.0, 1.9)),  # closer; 4:3 or 16:9 squashed
            T.RandomApply([T.RandomAffine(degrees=15, translate=(0.12, 0.12), scale=(0.7, 1.05), fill=FILL)], p=0.7),
            T.RandomPerspective(distortion_scale=0.3, p=0.5, fill=FILL),  # camera at a different angle
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.5))], p=0.3),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    # No plain RandomHorizontalFlip: flipping turns "texting - right" into "texting - left".
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0), ratio=(1.1, 1.45)),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def split_frames(df: pd.DataFrame, split: str, fold: int) -> dict[str, pd.DataFrame]:
    """Fold `fold` is test, fold `fold+1` is validation, the remaining folds are training."""
    col = {"driver": "driver_fold", "random": "random_fold"}[split]
    n_folds = df[col].nunique()
    if not 0 <= fold < n_folds:
        raise ValueError(f"--fold must be in [0, {n_folds - 1}]")
    val_fold = (fold + 1) % n_folds
    sets = {
        "train": df[~df[col].isin([fold, val_fold])].reset_index(drop=True),
        "val": df[df[col] == val_fold].reset_index(drop=True),
        "test": df[df[col] == fold].reset_index(drop=True),
    }
    check_split(sets, split, n_images=len(df))
    return sets


def check_split(sets: dict[str, pd.DataFrame], split: str, n_images: int) -> None:
    """Leakage checks: every image in exactly one set; for the driver split, every driver too."""
    paths = {name: set(s.path) for name, s in sets.items()}
    assert sum(len(p) for p in paths.values()) == n_images, "images missing or duplicated across sets"
    assert not (paths["train"] & paths["val"] or paths["train"] & paths["test"] or paths["val"] & paths["test"]), \
        "an image appears in more than one set"
    if split == "driver":
        subj = {name: set(s.subject) for name, s in sets.items()}
        shared = (subj["train"] & subj["val"]) | (subj["train"] & subj["test"]) | (subj["val"] & subj["test"])
        assert not shared, f"drivers in more than one set: {sorted(shared)}"


def load_split(splits_csv: str, split: str, fold: int) -> dict[str, pd.DataFrame]:
    """Read splits.csv and return the leakage-checked train/val/test frames for one split and fold."""
    return split_frames(pd.read_csv(splits_csv), split, fold)


class DriverDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: str, transform, mirror_p: float = 0.0):
        """mirror_p: chance of flipping an image left-right and swapping its left/right label (training only)."""
        self.paths = [Path(root) / p for p in df.path]
        self.labels = df.label.tolist()
        self.transform = transform
        self.mirror_p = mirror_p

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        label = self.labels[i]
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            if self.mirror_p and random.random() < self.mirror_p:
                im, label = im.transpose(Image.FLIP_LEFT_RIGHT), mirror_label(label)
            x = self.transform(im)
        return x, label
