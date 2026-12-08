"""Live webcam demo: classify each frame and beep when distraction is sustained.

An alert fires when the distraction probability, averaged over the last --window frames,
stays at or above the threshold for --alert-seconds. The threshold comes from the run's
metrics.json (tuned on validation by evaluate.py) unless --threshold is given.

The trained model is the one in --run: train.py's best.pt (weights) and config.json (which
architecture). Without --run, an untrained ResNet-18 is used so you can build and test the
loop before a trained checkpoint exists (its predictions are meaningless).

Every session is saved to demo_logs/<time>_<run>/: frames.csv (one row per frame: time,
speed, all 10 probabilities, smoothed score, alert state, label) and summary.json (settings
and the statistics from demo_stats.py, which are also printed when the demo stops).

While the window is open, press 0-9 to record what the person in front of the camera is
actually doing (the dataset's classes c0-c9, listed at start-up), u when unknown, q to quit.
Labeled frames add accuracy, false alerts and alert delay to the statistics.

Camera placement matters more than anything else: the model only knows the dataset's view (camera
high on the passenger side, about 45 degrees to the driver, steering wheel visible). Moving the
camera, zooming in or out, or mirroring the view sharply raises false alarms. To help:
  - the window shows exactly what the model sees; press g to overlay a dataset image and line the
    camera up with it (--guide picks the image)
  - each frame is centre-cropped to 4:3 like the training images (--no-aspect-crop to turn off)
  - camera on the driver's LEFT? use --mirror: the frame is flipped to match the dataset and the
    left/right classes are swapped back, so predictions still name the real hand

Usage:
    python demo.py --run export                                  # webcam 0, press q to quit
    python demo.py --run export --mirror                         # camera on the driver's left
    python demo.py --run runs/... --source clip.mp4              # a recorded video, played at its real speed
    python demo.py --run runs/... --no-display --max-frames 300  # just measure FPS
    python demo_stats.py                                         # statistics of every saved session
"""
import argparse
import csv
import json
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from dataset import CLASSES, IMG_SIZE, SAFE, eval_transform, mirror_label
from demo_stats import finish_session, print_summary
from models import build_model

FRAME_COLUMNS = ["frame", "t", "loop_ms", "model_ms", "label", "pred", "p_distracted", "smooth", "alerting",
                 *(f"p_c{i}" for i in range(len(CLASSES)))]
MIRROR_ORDER = [mirror_label(c) for c in range(len(CLASSES))]  # probs[MIRROR_ORDER]: mirrored view -> real hands
GUIDE_DIRS = ["data/train_320/c0", "cache/train_320/c0"]  # where a default guide image is looked for


def model_view(frame: np.ndarray, aspect_crop: bool, mirror: bool) -> np.ndarray:
    """The part of the camera frame the model sees: centre-cropped to 4:3 (the training images' shape,
    which the model then squashes to 224x224 exactly as in training) and flipped if --mirror."""
    if aspect_crop:
        h, w = frame.shape[:2]
        if w * 3 > h * 4:  # wider than 4:3 (e.g. 16:9): trim the sides
            cw = h * 4 // 3
            frame = frame[:, (w - cw) // 2:(w - cw) // 2 + cw]
        elif w * 3 < h * 4:  # taller than 4:3: trim top and bottom
            ch = w * 3 // 4
            frame = frame[(h - ch) // 2:(h - ch) // 2 + ch]
    if mirror:
        frame = frame[:, ::-1]
    return np.ascontiguousarray(frame)


def load_guide(path: str | None) -> np.ndarray | None:
    """A dataset image (BGR) to overlay with g, for lining the camera up with the training view."""
    if path is None:
        found = [p for d in GUIDE_DIRS for p in sorted(Path(d).glob("*.jpg"))[:1]]
        path = str(found[0]) if found else None
    image = cv2.imread(path) if path else None
    if path and image is None:
        print(f"could not read guide image {path}")
    return image


def beep() -> None:
    if sys.platform == "win32":
        import winsound
        threading.Thread(target=winsound.Beep, args=(1000, 300), daemon=True).start()
    else:
        print("\a", end="", flush=True)


def load(run: str | None, device):
    if run is None:
        print("WARNING: no --run given, using an UNTRAINED resnet18 (predictions are random)")
        return build_model("resnet18", len(CLASSES), pretrained=False).to(device).eval(), None
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    model = build_model(cfg["model"], len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    metrics_path = run / "metrics.json"
    threshold = json.loads(metrics_path.read_text())["val"]["binary"]["threshold"] if metrics_path.exists() else None
    return model.to(device).eval(), threshold


def start_session(args, device, threshold: float) -> Path:
    """Create the session folder and write its settings, so even a crashed session can be analysed."""
    started = datetime.now()
    session = Path(args.log_dir) / f"{started:%Y%m%d-%H%M%S}_{Path(args.run).name if args.run else 'untrained'}"
    session.mkdir(parents=True)
    settings = dict(run=args.run, source=args.source, device=device.type, threshold=threshold,
                    window=args.window, alert_seconds=args.alert_seconds, mirror=args.mirror,
                    aspect_crop=args.aspect_crop, started=started.isoformat(timespec="seconds"))
    (session / "summary.json").write_text(json.dumps({"settings": settings}, indent=2))
    return session


def draw(frame, pred, conf, smooth, threshold, fps, alerting, label) -> None:
    h, w = frame.shape[:2]
    color = (0, 0, 255) if alerting else (0, 200, 0)
    cv2.putText(frame, f"{pred} ({conf:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"FPS {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if label is not None:  # what the person is actually doing, set with keys 0-9
        cv2.putText(frame, f"label: {CLASSES[label]}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    # distraction meter with threshold marker
    x0, y0, bw, bh = 10, h - 30, w - 20, 16
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (80, 80, 80), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bw * smooth), y0 + bh), color, -1)
    tx = x0 + int(bw * threshold)
    cv2.line(frame, (tx, y0 - 4), (tx, y0 + bh + 4), (255, 255, 255), 2)
    if alerting:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        cv2.putText(frame, "DISTRACTED", (w // 2 - 110, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="run folder from train.py (omit for an untrained placeholder)")
    ap.add_argument("--source", default="0", help="webcam index or path to a video file")
    ap.add_argument("--threshold", type=float, default=None, help="override the tuned alert threshold")
    ap.add_argument("--window", type=int, default=15, help="frames to average")
    ap.add_argument("--alert-seconds", type=float, default=2.0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until q / end of video)")
    ap.add_argument("--log-dir", default="demo_logs", help="each session is saved in a new folder here")
    ap.add_argument("--no-log", action="store_true", help="save nothing")
    ap.add_argument("--mirror", action="store_true",
                    help="camera on the driver's left: flip frames to match the dataset's passenger-side view")
    ap.add_argument("--aspect-crop", action=argparse.BooleanOptionalAction, default=True,
                    help="centre-crop frames to 4:3 like the training images (default on)")
    ap.add_argument("--guide", default=None,
                    help="image to overlay with g for lining up the camera (default: a dataset safe-driving image)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tuned = load(args.run, device)
    threshold = args.threshold if args.threshold is not None else (tuned if tuned is not None else 0.5)
    print(f"device {device.type}, alert threshold {threshold:.3f}, window {args.window} frames, "
          f"alert after {args.alert_seconds}s, 4:3 crop {'on' if args.aspect_crop else 'off'}, "
          f"mirror {'on' if args.mirror else 'off'}")
    guide, show_guide = (None, False) if args.no_display else (load_guide(args.guide), False)

    tf = eval_transform()
    with torch.no_grad():  # the first forward pass is slow (CUDA start-up); keep it out of the timings
        model(torch.zeros(1, 3, *IMG_SIZE, device=device))
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"could not open video source {args.source!r}")
    # Play video files at their recorded speed: alert timing (--alert-seconds) uses the wall clock,
    # so a file processed as fast as possible would never stay distracted long enough to alert.
    file_fps = 0.0 if args.source.isdigit() else cap.get(cv2.CAP_PROP_FPS)
    frame_period = 1.0 / file_fps if file_fps > 0 else 0.0

    session = None if args.no_log else start_session(args, device, threshold)
    log_file = open(session / "frames.csv", "w", newline="") if session else None
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(FRAME_COLUMNS)
        print(f"logging to {session}")
    if not args.no_display:
        print("Label keys: " + ", ".join(f"{i} = {c}" for i, c in enumerate(CLASSES)) + ", u = unknown, q = quit"
              + (", g = camera guide overlay" if guide is not None else ""))

    recent = deque(maxlen=args.window)
    label = None  # what the person is actually doing (keys 0-9), None = not labeled
    above_since, last_beep, was_alerting = None, 0.0, False
    frames, alerts, fps, t_start, t_prev = 0, 0, 0.0, time.perf_counter(), time.perf_counter()
    try:
        while True:
            t_frame = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            t_model = time.perf_counter()
            frame = model_view(frame, args.aspect_crop, args.mirror)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV is BGR; the model was trained on RGB
            x = tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = model(x).softmax(1)[0].cpu().numpy()
            if args.mirror:  # the model saw a mirrored person: its "right hand" is the real left hand
                probs = probs[MIRROR_ORDER]
            now = time.perf_counter()
            model_ms = (now - t_model) * 1000

            p_distracted = float(1.0 - probs[SAFE])
            recent.append(p_distracted)
            smooth = float(np.mean(recent))
            above_since = (above_since or now) if smooth >= threshold else None
            alerting = above_since is not None and now - above_since >= args.alert_seconds
            if alerting and not was_alerting:
                alerts += 1
            if alerting and now - last_beep >= 1.0:
                beep()
                last_beep = now
            was_alerting = alerting

            loop_ms = (now - t_prev) * 1000 if frames else 0.0
            if frames:
                inst = 1000.0 / max(loop_ms, 1e-3)
                fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst
            t_prev = now
            k = int(probs.argmax())
            if log:
                log.writerow([frames, f"{now - t_start:.3f}", f"{loop_ms:.1f}", f"{model_ms:.1f}",
                              "" if label is None else label, k, f"{p_distracted:.4f}", f"{smooth:.4f}",
                              int(alerting), *(f"{p:.4f}" for p in probs)])
            frames += 1

            if not args.no_display:
                if show_guide:
                    ghost = cv2.resize(guide, (frame.shape[1], frame.shape[0]))
                    frame = cv2.addWeighted(frame, 0.6, ghost, 0.4, 0)
                draw(frame, CLASSES[k], probs[k], smooth, threshold, fps, alerting, label)
                cv2.imshow("Distracted driver demo (q to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if ord("0") <= key <= ord("9"):
                    label = key - ord("0")
                elif key == ord("u"):
                    label = None
                elif key == ord("g") and guide is not None:
                    show_guide = not show_guide
            if args.max_frames and frames >= args.max_frames:
                break
            if frame_period:
                time.sleep(max(0.0, t_frame + frame_period - time.perf_counter()))
    except KeyboardInterrupt:  # Ctrl+C still saves the statistics
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if log_file:
            log_file.close()

    elapsed = time.perf_counter() - t_start
    print(f"{frames} frames in {elapsed:.1f}s ({frames / max(elapsed, 1e-6):.1f} FPS avg), {alerts} alert(s)")
    if session:
        print()
        print_summary(finish_session(session))
        print(f"\nSaved {session / 'frames.csv'} and {session / 'summary.json'}")


if __name__ == "__main__":
    main()
