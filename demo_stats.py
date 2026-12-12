"""Statistics for the webcam demo sessions that demo.py logs.

demo.py saves each session to demo_logs/<time>_<run>/ (frames.csv: one row per frame;
summary.json: settings and these statistics) and prints the statistics when it stops.
Run this script to print them again, or to pool sessions that used the same model and settings:

    python demo_stats.py                                    # every session in demo_logs/
    python demo_stats.py demo_logs/bright_leonard/20261209-145048_resnet18_aug_driver_f2_s0

Always reported: frames, duration, FPS, model time per frame, alerts per minute, the share of
time spent alerting, and how often each class was predicted.

Frames labeled during the session (keys 0-9 in demo.py) also give:
- accuracy and macro-F1 over the labeled frames (macro-F1 over the classes that were performed)
- distracted recall and false-alarm rate per frame at the alert threshold, for the raw and the
  smoothed score
- false alerts: an alert that starts when no frame in the preceding alert_seconds was labeled
  distracted, also per minute of labeled safe driving
- distraction episodes (a labeled distracted stretch at least alert_seconds long): how many
  triggered an alert, and how long after the episode started
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from dataset import CLASSES, SAFE


def summarize(frames: pd.DataFrame, threshold: float, alert_seconds: float) -> dict:
    """Statistics for one session's frames.csv, or several concatenated with a 'session' column."""
    if frames.empty:
        return {"frames": 0}
    if "session" not in frames:
        frames = frames.assign(session=0)
    frames = frames.sort_values(["session", "frame"]).reset_index(drop=True)
    sessions = [g for _, g in frames.groupby("session", sort=False)]
    alerting = frames.alerting.astype(bool)

    step = frames.loop_ms[frames.loop_ms > 0]  # time between frames; 0 on each session's first frame
    frame_s = step.mean() / 1000 if len(step) else None
    minutes = sum(g.t.iloc[-1] - g.t.iloc[0] for g in sessions) / 60
    onsets = []  # index of the frame where each alert starts
    for g in sessions:
        a = g.alerting.astype(bool).to_numpy()
        onsets += list(g.index[a & ~np.r_[False, a[:-1]]])

    stats = {
        "frames": len(frames),
        "minutes": minutes,
        "fps": 1 / frame_s if frame_s else None,
        "frame_ms_p95": step.quantile(0.95) if len(step) else None,
        "model_ms_mean": frames.model_ms.mean(),
        "model_ms_p95": frames.model_ms.quantile(0.95),
        "alerts": len(onsets),
        "alerts_per_minute": len(onsets) / minutes if minutes else None,
        "alerting_share": alerting.mean(),
        "predicted_share": {CLASSES[k]: v for k, v in frames.pred.value_counts(normalize=True).sort_index().items()},
        "labeled_frames": int(frames.label.notna().sum()),
    }
    labeled = frames[frames.label.notna()]
    if labeled.empty:
        return _clean(stats)

    # Per frame, 10 classes.
    y, pred = labeled.label.astype(int), labeled.pred
    performed = sorted(y.unique())
    stats["accuracy"] = (y == pred).mean()
    stats["macro_f1"] = f1_score(y, pred, labels=performed, average="macro", zero_division=0)
    stats["per_class_recall"] = {CLASSES[c]: (pred[y == c] == c).mean() for c in performed}
    stats["confusion"] = confusion_matrix(y, pred, labels=list(range(len(CLASSES)))).tolist()

    # Per frame, safe vs distracted, at the alert threshold.
    distracted = y != SAFE
    for score, suffix in (("p_distracted", ""), ("smooth", "_smoothed")):
        flagged = labeled[score] >= threshold
        stats["distracted_recall" + suffix] = flagged[distracted].mean() if distracted.any() else None
        stats["false_alarm_rate" + suffix] = flagged[~distracted].mean() if (~distracted).any() else None

    # Alerts: correct if someone was labeled distracted in the alert_seconds before it started.
    kinds = {"correct": 0, "false": 0, "unlabeled": 0}
    for i in onsets:
        g = frames[frames.session == frames.session[i]]
        before = g[(g.t >= frames.t[i] - alert_seconds) & (g.t <= frames.t[i])].label.dropna()
        kinds["correct" if (before != SAFE).any() else "false" if len(before) else "unlabeled"] += 1
    safe_minutes = (y == SAFE).sum() * frame_s / 60 if frame_s else 0
    stats["alerts_correct"], stats["alerts_false"], stats["alerts_unlabeled"] = kinds.values()
    stats["false_alerts_per_safe_minute"] = kinds["false"] / safe_minutes if safe_minutes else None

    # Distraction episodes long enough that an alert should have fired.
    delays = []
    for g in sessions:
        d = (g.label.notna() & (g.label != SAFE)).astype(int).to_numpy()
        edges = np.flatnonzero(np.diff(np.r_[0, d, 0]))
        for a, b in zip(edges[::2], edges[1::2]):  # frames a .. b-1 of this session
            episode = g.iloc[a:b]
            if episode.t.iloc[-1] - episode.t.iloc[0] < alert_seconds:
                continue
            hit = episode[episode.alerting.astype(bool)]
            delays.append(hit.t.iloc[0] - episode.t.iloc[0] if len(hit) else None)
    found = [d for d in delays if d is not None]
    stats["episode_min_seconds"] = alert_seconds
    stats["distraction_episodes"] = len(delays)
    stats["episodes_alerted"] = len(found)
    stats["alert_delay_median_s"] = float(np.median(found)) if found else None
    stats["alert_delay_max_s"] = max(found) if found else None
    return _clean(stats)


def _clean(x):
    """numpy -> plain Python, floats rounded, NaN -> None, so the result is valid JSON."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 4)
    return x


def _f(value, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def print_summary(stats: dict) -> None:
    if not stats.get("frames"):
        print("No frames logged.")
        return
    print(f"{stats['frames']} frames, {stats['minutes']:.1f} min, {_f(stats['fps'], '.1f')} FPS "
          f"(model {stats['model_ms_mean']:.0f} ms/frame, p95 {stats['model_ms_p95']:.0f} ms)")
    print(f"Alerts: {stats['alerts']} ({_f(stats['alerts_per_minute'], '.2f')}/min), "
          f"alerting {stats['alerting_share']:.0%} of frames")
    shares = sorted(stats["predicted_share"].items(), key=lambda kv: -kv[1])
    print("Predicted: " + ", ".join(f"{c} {v:.0%}" for c, v in shares))
    if not stats["labeled_frames"]:
        print("No labeled frames (press 0-9 during a session for accuracy and false alerts).")
        return
    s = stats
    print(f"Labeled: {s['labeled_frames']} frames | accuracy {s['accuracy']:.1%}, "
          f"macro-F1 {s['macro_f1']:.3f} over {len(s['per_class_recall'])} performed classes")
    print("Recall per class: " + ", ".join(f"{c} {v:.0%}" for c, v in s["per_class_recall"].items()))
    print(f"Per frame: distracted recall {_f(s['distracted_recall'], '.1%')}, "
          f"false-alarm rate {_f(s['false_alarm_rate'], '.1%')} "
          f"(smoothed: {_f(s['distracted_recall_smoothed'], '.1%')}, {_f(s['false_alarm_rate_smoothed'], '.1%')})")
    print(f"Alerts: {s['alerts_correct']} correct, {s['alerts_false']} false "
          f"({_f(s['false_alerts_per_safe_minute'], '.2f')} per minute of safe driving), "
          f"{s['alerts_unlabeled']} during unlabeled time")
    print(f"Distraction episodes >= {s['episode_min_seconds']:g}s: {s['episodes_alerted']}/{s['distraction_episodes']} "
          f"alerted, delay median {_f(s['alert_delay_median_s'], '.1f')}s, max {_f(s['alert_delay_max_s'], '.1f')}s")


def load_session(folder: Path) -> tuple[dict, pd.DataFrame]:
    settings = json.loads((folder / "summary.json").read_text())["settings"]
    return settings, pd.read_csv(folder / "frames.csv")


def finish_session(folder: Path) -> dict:
    """Called by demo.py when a session ends: add the statistics to summary.json and return them."""
    summary = json.loads((folder / "summary.json").read_text())
    _, frames = load_session(folder)
    summary["stats"] = summarize(frames, summary["settings"]["threshold"], summary["settings"]["alert_seconds"])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary["stats"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", default=["demo_logs"],
                    help="session folders, or a folder containing them (default: demo_logs)")
    args = ap.parse_args()

    folders = []
    for p in map(Path, args.sessions):
        if (p / "frames.csv").is_file():
            folders.append(p)
        elif p.is_dir():
            folders += sorted(sub for sub in p.iterdir() if (sub / "frames.csv").is_file())
    if not folders:
        raise SystemExit(f"no sessions found in {', '.join(args.sessions)}")

    loaded = []
    for folder in folders:
        settings, frames = load_session(folder)
        print(f"\n== {folder.name} (model {settings['run'] or 'untrained'}, threshold {settings['threshold']:.3f})")
        print_summary(summarize(frames, settings["threshold"], settings["alert_seconds"]))
        loaded.append((folder.name, settings, frames))

    if len(loaded) > 1:
        keys = ("run", "threshold", "window", "alert_seconds")
        if len({tuple(s[k] for k in keys) for _, s, _ in loaded}) == 1:
            s = loaded[0][1]
            pooled = pd.concat([f.assign(session=name) for name, _, f in loaded], ignore_index=True)
            print(f"\n== All {len(loaded)} sessions pooled")
            print_summary(summarize(pooled, s["threshold"], s["alert_seconds"]))
        else:
            print("\nNot pooled: the sessions use different models or alert settings.")


if __name__ == "__main__":
    main()
