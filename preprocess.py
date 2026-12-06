"""Resize the raw Kaggle training images once so data loading is fast during training.

The originals are 640x480 JPEGs; decoding them every epoch is often slower than the
GPU itself. We store 320x240 copies (same 4:3 aspect ratio), which leaves room for
random crops before the final resize to the model input size.

Usage:
    python preprocess.py --src state-farm/imgs/train --dst data/train_320
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def resize_one(src: Path, dst: Path, size: tuple[int, int]) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file and rename, so an interrupted run never leaves a truncated
    # JPEG behind that later runs would skip as "already done".
    tmp = dst.with_name(dst.name + ".tmp")
    with Image.open(src) as im:
        im.convert("RGB").resize(size, Image.BILINEAR).save(tmp, format="JPEG", quality=95)
    tmp.replace(dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder containing c0 ... c9 subfolders")
    ap.add_argument("--dst", default="data/train_320")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    files = sorted(src.glob("c[0-9]/*.jpg"))
    if not files:
        raise SystemExit(f"No images found under {src}/c0..c9 - check --src")

    size = (args.width, args.height)
    with ThreadPoolExecutor(args.threads) as pool:
        jobs = [pool.submit(resize_one, f, dst / f.parent.name / f.name, size) for f in files]
        for j in tqdm(jobs, desc="resizing"):
            j.result()

    out = sorted(dst.glob("c[0-9]/*.jpg"))
    if len(out) != len(files):
        raise SystemExit(f"Expected {len(files)} images in {dst}, found {len(out)}")
    with Image.open(out[0]) as im:
        if im.size != size:
            raise SystemExit(f"{out[0]} is {im.size}, expected {size}: delete {dst} and rerun")
    print(f"{len(files)} images ready in {dst} at {size[0]}x{size[1]}")


if __name__ == "__main__":
    main()
