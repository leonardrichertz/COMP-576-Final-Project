"""Poster figure: what training-time augmentation does to one image.

Row 1 shows each augmentation step on its own, labeled with the random values drawn;
row 2 shows four samples of the full pipeline, as the model sees the image in four epochs.
The steps and their ranges are taken from dataset.train_transform(True), so the figure
always matches the training code.

Usage:
    python augmentation_figure.py                       # default example image
    python augmentation_figure.py --image c6/img_123.jpg --seed 3
Writes figures/augmentation_examples.png (300 dpi) and .pdf.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from dataset import IMG_SIZE, train_transform

FONT = 10
mpl.rcParams.update({"font.size": FONT, "axes.titlesize": FONT, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.edgecolor": "black", "axes.linewidth": 0.6})


def steps():
    """The three random steps of the training pipeline, in order."""
    crop, rotate, jitter = train_transform(True).transforms[:3]
    assert isinstance(crop, T.RandomResizedCrop) and isinstance(rotate, T.RandomRotation)
    assert isinstance(jitter, T.ColorJitter)
    return crop, rotate, jitter


# The single-step panels redraw until the effect is large enough to see; every value they show
# is still one the training pipeline can draw.
def random_crop(img, crop, max_area=0.8):
    area = 1.0
    while area > max_area:
        i, j, h, w = T.RandomResizedCrop.get_params(img, crop.scale, crop.ratio)
        area = h * w / (img.width * img.height)
    out = F.resized_crop(img, i, j, h, w, list(IMG_SIZE), crop.interpolation, antialias=crop.antialias)
    return out, f"Random Crop\n{area:.0%} of Area"


def random_rotation(img, rotate, min_abs=6.0):
    angle = 0.0
    while abs(angle) < min_abs:
        angle = T.RandomRotation.get_params(rotate.degrees)
    out = F.rotate(img, angle, rotate.interpolation, rotate.expand, rotate.center, rotate.fill)
    return out, f"Rotation\n{angle:+.0f}°"


def color_jitter(img, jitter, min_change=0.25):
    b = c = 1.0
    while max(abs(b - 1), abs(c - 1)) < min_change:
        order, b, c, s, h = T.ColorJitter.get_params(jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue)
    ops = {0: (F.adjust_brightness, b), 1: (F.adjust_contrast, c), 2: (F.adjust_saturation, s), 3: (F.adjust_hue, h)}
    for k in order.tolist():  # same random order ColorJitter uses
        fn, v = ops[k]
        img = fn(img, v)
    return img, f"Color Jitter\nBrightness ×{b:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/train_320")
    ap.add_argument("--image", default=None, help="path inside --data, e.g. c1/img_100026.jpg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="figures/augmentation_examples")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    path = Path(args.data) / args.image if args.image else sorted((Path(args.data) / "c1").glob("*.jpg"))[0]
    img = Image.open(path).convert("RGB")
    crop, rotate, jitter = steps()
    resize = T.Resize(IMG_SIZE)

    panels = [(resize(img), "Original\n(No Augmentation)")]
    panels.append(random_crop(img, crop))
    panels.append(random_rotation(resize(img), rotate))
    panels.append(color_jitter(resize(img), jitter))
    full = T.Compose([crop, rotate, jitter])
    panels += [(full(img), f"All Steps Combined\nSample {k}") for k in range(1, 5)]

    # The model sees 224x224; panels are drawn at the camera's 4:3 shape so people look natural.
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.3), gridspec_kw=dict(wspace=0.04, hspace=0.3))
    for ax, (im, title) in zip(axes.flat, panels):
        ax.imshow(im, aspect="auto")
        ax.set_box_aspect(3 / 4)
        ax.set_title(title, pad=3)
        ax.set_xticks([]), ax.set_yticks([])
    fig.subplots_adjust(left=0.005, right=0.995, top=0.885, bottom=0.005)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"{path} -> {out.with_suffix('.png')} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
