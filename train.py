"""Train one model on one split/fold and keep the checkpoint with the best validation macro-F1.

Each run writes to runs/<name>/:  config.json, history.csv, best.pt

Examples:
    python train.py --model resnet18 --split driver --fold 0
    python train.py --model resnet18 --split random --fold 0
    python train.py --model simple   --split driver --fold 0 --augment --epochs 30
    python train.py --model resnet18 --split driver --fold 0 --augment robust
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CLASSES, DriverDataset, eval_transform, load_split, train_transform
from models import build_model

DEFAULT_LR = {"simple": 1e-3, "resnet18": 1e-4}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["simple", "resnet18"], default="resnet18")
    ap.add_argument("--split", choices=["driver", "random"], default="driver")
    ap.add_argument("--fold", type=int, default=0, help="which fold is the test set (validation is fold+1)")
    ap.add_argument("--augment", nargs="?", const="standard", default=None, choices=["standard", "robust"],
                    help="augment training images: --augment (standard recipe) or --augment robust "
                         "(camera-placement robust, adds mirroring with left/right label swap)")
    ap.add_argument("--mirror-p", type=float, default=None,
                    help="chance of mirroring a training image (default: 0.5 with --augment robust, else 0)")
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                    help="ImageNet weights for resnet18 (--no-pretrained to train it from scratch)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 for simple, 1e-4 for resnet18")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                    help="fp16 mixed precision. Off by default: about 3x SLOWER on a GTX 1650 "
                         "(no tensor cores), but usually faster on RTX cards - benchmark before using")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data", default="data/train_320", help="output folder of preprocess.py")
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--name", default=None, help="run folder name (default: built from the settings)")
    return ap.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, loss_fn, opt=None, scaler=None, use_amp=False, desc=""):
    """One pass over `loader`. Trains if `opt` is given, otherwise just evaluates."""
    training = opt is not None
    model.train(training)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, desc=desc, leave=False, unit="batch", dynamic_ncols=True):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            if training:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            total_loss += loss.item() * len(y)
            preds.append(logits.argmax(1).cpu())
            labels.append(y.cpu())
    p, t = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return total_loss / len(t), float((p == t).mean()), float(f1_score(t, p, average="macro"))


def main() -> None:
    args = parse_args()
    args.lr = args.lr or DEFAULT_LR[args.model]
    if args.mirror_p is None:
        args.mirror_p = 0.5 if args.augment == "robust" else 0.0
    aug_tag = {None: "noaug", "standard": "aug", "robust": "robustaug"}[args.augment]
    model_tag = args.model + ("" if args.pretrained or args.model != "resnet18" else "-scratch")
    args.name = args.name or f"{model_tag}_{aug_tag}_{args.split}_f{args.fold}_s{args.seed}"
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU (this will be slow)'}")
    use_amp = args.amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = True  # input size is fixed, so let cuDNN pick its fastest kernels

    parts = load_split(args.splits, args.split, args.fold)
    print("images: " + ", ".join(f"{k}={len(v)}" for k, v in parts.items()))
    if args.split == "driver":
        print("val drivers:", sorted(parts["val"].subject.unique()))

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_dl = DataLoader(DriverDataset(parts["train"], args.data, train_transform(args.augment), args.mirror_p),
                          shuffle=True, drop_last=True, **loader_kw)
    val_dl = DataLoader(DriverDataset(parts["val"], args.data, eval_transform()), shuffle=False, **loader_kw)

    model = build_model(args.model, len(CLASSES), args.pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    run_dir = Path(args.runs) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"run folder: {run_dir}")
    if args.workers > 0:
        print(f"starting {args.workers} data-loading workers (takes ~30s on Windows the first time)...")
    print()

    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_dl, device, loss_fn, opt, scaler, use_amp,
                                           desc=f"epoch {epoch}/{args.epochs} train")
        va_loss, va_acc, va_f1 = run_epoch(model, val_dl, device, loss_fn, use_amp=use_amp,
                                           desc=f"epoch {epoch}/{args.epochs} val")
        sched.step()

        improved = va_f1 > best_f1
        if improved:
            best_f1 = va_f1
            torch.save(model.state_dict(), run_dir / "best.pt")
        history.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_loss=tr_loss, train_acc=tr_acc,
                            train_f1=tr_f1, val_loss=va_loss, val_acc=va_acc, val_f1=va_f1))
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"epoch {epoch:2d}/{args.epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} F1 {va_f1:.3f} | {time.time() - t0:.0f}s"
              + ("  *saved*" if improved else ""))

    print(f"\nBest val macro-F1: {best_f1:.3f}  ->  {run_dir / 'best.pt'}")
    print(f"Next: python evaluate.py --run {run_dir}")


if __name__ == "__main__":  # required on Windows when DataLoader uses worker processes
    main()
