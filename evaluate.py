"""Evaluate a trained run: 10-class metrics, binary safe/distracted metrics, alert threshold.

The alert threshold is always tuned on the VALIDATION set (highest threshold that still
reaches --recall-target), then applied unchanged to the test set.

By default only the validation set is scored. Add --test for final numbers once you
have finished choosing models and settings - looking at test results earlier turns the
test set into a second validation set.

Writes to the run folder: metrics.json, confusion_<subset>.png, preds_<subset>.csv,
and updates runs/summary.csv (one row per run, for the results table).

Usage:
    python evaluate.py --run runs/resnet18_noaug_driver_f0_s0
    python evaluate.py --run runs/resnet18_noaug_driver_f0_s0 --test
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score)
from torch.utils.data import DataLoader

from dataset import CLASSES, SAFE, DriverDataset, eval_transform, load_split
from models import build_model


@torch.no_grad()
def predict(model, df, cfg, device, batch_size, workers) -> np.ndarray:
    dl = DataLoader(DriverDataset(df, cfg["data"], eval_transform()), batch_size=batch_size,
                    num_workers=workers, pin_memory=device.type == "cuda")
    model.eval()
    return torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in dl]).numpy()


def choose_threshold(p_distracted, is_distracted, recall_target) -> float:
    """Highest threshold whose distracted-recall is still >= recall_target."""
    _, recall, thresholds = precision_recall_curve(is_distracted, p_distracted)
    ok = np.where(recall[:-1] >= recall_target)[0]
    return float(thresholds[ok.max()]) if len(ok) else float(thresholds.min())


def score(probs, labels, threshold) -> dict:
    pred = probs.argmax(1)
    p_dist = 1.0 - probs[:, SAFE]
    is_dist = labels != SAFE
    alert = p_dist >= threshold
    tp, fp = int((alert & is_dist).sum()), int((alert & ~is_dist).sum())
    both_classes = is_dist.any() and (~is_dist).any()
    return {
        "n": int(len(labels)),
        "acc": float((pred == labels).mean()),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "per_class_f1": dict(zip(CLASSES, f1_score(labels, pred, average=None, labels=range(len(CLASSES))).round(4).tolist())),
        "binary": {
            "threshold": threshold,
            "recall": tp / max(int(is_dist.sum()), 1),           # distracted frames caught
            "precision": tp / max(tp + fp, 1),
            "false_alarm_rate": fp / max(int((~is_dist).sum()), 1),  # safe frames wrongly flagged
            "roc_auc": float(roc_auc_score(is_dist, p_dist)) if both_classes else None,
            "pr_auc": float(average_precision_score(is_dist, p_dist)) if both_classes else None,
        },
    }


def save_confusion(probs, labels, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        labels, probs.argmax(1), labels=range(len(CLASSES)),
        display_labels=[f"c{i}" for i in range(len(CLASSES))],
        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(name: str, m: dict) -> None:
    b = m["binary"]
    print(f"[{name}] n={m['n']}  10-class acc {m['acc']:.3f}  macro-F1 {m['macro_f1']:.3f}")
    print(f"        binary @ t={b['threshold']:.3f}: recall {b['recall']:.3f}  precision {b['precision']:.3f}  "
          f"false-alarm rate {b['false_alarm_rate']:.3f}  ROC-AUC {b['roc_auc'] or float('nan'):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder created by train.py")
    ap.add_argument("--test", action="store_true", help="also score the held-out test set")
    ap.add_argument("--recall-target", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    model.to(device)

    parts = load_split(cfg["splits"], cfg["split"], cfg["fold"])
    subsets = ["val", "test"] if args.test else ["val"]
    metrics, threshold = {"recall_target": args.recall_target}, None
    for subset in subsets:
        df = parts[subset]
        probs, labels = predict(model, df, cfg, device, args.batch_size, args.workers), df.label.to_numpy()
        if subset == "val":
            threshold = choose_threshold(1.0 - probs[:, SAFE], labels != SAFE, args.recall_target)
        metrics[subset] = score(probs, labels, threshold)
        report(subset, metrics[subset])
        save_confusion(probs, labels, run / f"confusion_{subset}.png", f"{run.name} ({subset})")
        out = df[["subject", "path", "label"]].copy()
        out["pred"] = probs.argmax(1)
        out["p_distracted"] = 1.0 - probs[:, SAFE]
        out.to_csv(run / f"preds_{subset}.csv", index=False)

    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # One row per run in runs/summary.csv (re-evaluating a run replaces its row).
    row = {"run": run.name, **{k: cfg[k] for k in ("model", "split", "fold", "augment", "seed")}}
    for subset in subsets:
        m = metrics[subset]
        row.update({f"{subset}_acc": m["acc"], f"{subset}_macro_f1": m["macro_f1"],
                    f"{subset}_recall": m["binary"]["recall"],
                    f"{subset}_false_alarm": m["binary"]["false_alarm_rate"]})
    row["threshold"] = threshold
    summary_path = run.parent / "summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    if not summary.empty:
        summary = summary[summary.run != run.name]
    pd.concat([summary, pd.DataFrame([row])], ignore_index=True).to_csv(summary_path, index=False)
    print(f"\nSaved {run / 'metrics.json'} and updated {summary_path}")


if __name__ == "__main__":
    main()
