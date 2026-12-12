"""Figures for the Results section of the final report.

    python report_figures.py

Writes to figures/:
  generalization_gap.pdf/.png  test macro-F1 on a random image split vs unseen drivers (5 folds).
                               Numbers are the notebook's key results (figures/key_results.md on Drive).
  live_demo_timeline.pdf/.png  one labeled webcam session: performed behaviour, distraction score,
                               threshold and alert state, read from demo_logs.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WIDTH, FONT = 6.5, 9
mpl.rcParams.update({
    "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT, "xtick.labelsize": FONT,
    "ytick.labelsize": FONT, "legend.fontsize": FONT, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#D3D3D3", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "axes.edgecolor": "black", "axes.linewidth": 0.6,
    "legend.frameon": False, "figure.constrained_layout.use": True,
})
OUT = Path("figures")
SESSION = Path("demo_logs/bright_leonard/20261209-145048_resnet18_aug_driver_f2_s0")
SHORT = ["Safe", "Text\nR", "Call\nR", "Text\nL", "Call\nL", "Radio", "Drink",
         "Reach\nBehind", "Hair", "Talk to\nPassenger"]

# Test macro-F1, mean and std over 5 folds (notebook key results).
GAP = {  # setup: (random mean, random std, driver mean, driver std)
    "Simple CNN": (0.997, 0.001, 0.769, 0.035),
    "ResNet-18\n(ImageNet)": (0.997, 0.000, 0.836, 0.057),
    "ResNet-18\n(ImageNet) + Aug": (0.996, 0.001, 0.862, 0.059),
}


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def generalization_gap():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.2))
    x = np.arange(len(GAP))
    w = 0.34
    styles = [("Random Image Split", "#CFD8DC", "//", 0), ("Unseen Drivers", "#0D1B2A", "", 2)]
    for k, (label, color, hatch, col) in enumerate(styles):
        means = [v[col] for v in GAP.values()]
        stds = [v[col + 1] for v in GAP.values()]
        offs = (k - 0.5) * w
        bars = ax.bar(x + offs, means, w, yerr=stds, capsize=3, color=color, hatch=hatch,
                      edgecolor="black", linewidth=0.6, label=label, zorder=3,
                      error_kw=dict(elinewidth=0.8, capthick=0.8, zorder=4))
        for b, m, s in zip(bars, means, stds):
            ax.annotate(f"{m:.3f}", (b.get_x() + b.get_width() / 2, m + s), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom")
    for i, v in enumerate(GAP.values()):  # drop from random split to unseen drivers, inside the dark bar
        ax.annotate(f"−{v[0] - v[2]:.2f}", (i + 0.5 * w, 0.4), ha="center", color="white", fontweight="bold")
    ax.set_xticks(x, list(GAP))
    ax.set_xlim(-0.6, len(GAP) - 0.4)
    ax.set_ylim(0, 1.32)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Test Macro-F1")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    save(fig, "generalization_gap")


def live_demo_timeline():
    d = pd.read_csv(SESSION / "frames.csv")
    threshold = json.loads((SESSION / "summary.json").read_text())["settings"]["threshold"]
    t = d.t.to_numpy()
    fig, (top, ax) = plt.subplots(2, 1, figsize=(WIDTH, 2.9), sharex=True,
                                  gridspec_kw=dict(height_ratios=[0.6, 2.2]))

    # Performed behaviour (the manual labels), one block per labeled stretch.
    lab = d.label.fillna(-1).astype(int)
    seg = (lab != lab.shift()).cumsum()
    for k, (_, g) in enumerate(d.groupby(seg)):
        c = int(lab[g.index[0]])
        t0, t1 = g.t.iloc[0], g.t.iloc[-1]
        top.axvspan(t0, t1, color="#E0E0E0" if c < 0 else ("#90A4AE" if k % 2 else "#546E7A"), lw=0)
        name = "Unlabeled" if c < 0 else SHORT[c]
        top.text((t0 + t1) / 2, 0.5, name, ha="center", va="center", linespacing=0.9,
                 color="black" if c < 0 else "white")
    top.set_yticks([])
    top.set_ylabel("Activity")
    top.grid(False)

    alert = d.alerting.astype(bool).to_numpy()
    ax.fill_between(t, 0, 1.05, where=alert, color="#E57373", alpha=0.3, lw=0, label="Alert On", step="post")
    ax.plot(t, d.p_distracted, color="#90A4AE", lw=0.5, label="Per-Frame Score")
    ax.plot(t, d.smooth, color="#0D1B2A", lw=1.2, label="Smoothed Score")
    ax.axhline(threshold, color="black", ls="--", lw=0.8, label=f"Threshold ({threshold:.2f})")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("P(Distracted)")
    ax.legend(loc="lower right", ncol=2, framealpha=0.9, frameon=True, edgecolor="none")
    save(fig, "live_demo_timeline")


if __name__ == "__main__":
    generalization_gap()
    live_demo_timeline()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*") if p.stem in ("generalization_gap", "live_demo_timeline"))))
