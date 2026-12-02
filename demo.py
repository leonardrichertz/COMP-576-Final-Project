"""Live webcam demo: classify each frame and beep when distraction is sustained.

An alert fires when the distraction probability, averaged over the last --window frames,
stays at or above the threshold for --alert-seconds. The threshold comes from the run's
metrics.json (tuned on validation by evaluate.py) unless --threshold is given.

Without --run, an untrained ResNet-18 is used so you can build and test the loop before
a trained checkpoint exists (its predictions are meaningless).

Usage:
    python demo.py --run runs/resnet18_aug_driver_f0_s0          # webcam 0, press q to quit
    python demo.py --run runs/... --source clip.mp4              # a recorded video instead
    python demo.py --run runs/... --no-display --max-frames 300  # just measure FPS
"""
import argparse
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from dataset import CLASSES, SAFE, eval_transform
from models import build_model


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


def draw(frame, label, conf, smooth, threshold, fps, alerting) -> None:
    h, w = frame.shape[:2]
    color = (0, 0, 255) if alerting else (0, 200, 0)
    cv2.putText(frame, f"{label} ({conf:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"FPS {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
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
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tuned = load(args.run, device)
    threshold = args.threshold if args.threshold is not None else (tuned if tuned is not None else 0.5)
    print(f"device {device.type}, alert threshold {threshold:.3f}, window {args.window} frames, "
          f"alert after {args.alert_seconds}s")

    tf = eval_transform()
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"could not open video source {args.source!r}")

    recent = deque(maxlen=args.window)
    above_since, last_beep, was_alerting = None, 0.0, False
    frames, alerts, fps, t_start, t_prev = 0, 0, 0.0, time.perf_counter(), time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV is BGR; the model was trained on RGB
        x = tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = model(x).softmax(1)[0].cpu().numpy()

        recent.append(1.0 - probs[SAFE])
        smooth = float(np.mean(recent))
        now = time.perf_counter()
        above_since = (above_since or now) if smooth >= threshold else None
        alerting = above_since is not None and now - above_since >= args.alert_seconds
        if alerting and not was_alerting:
            alerts += 1
        if alerting and now - last_beep >= 1.0:
            beep()
            last_beep = now
        was_alerting = alerting

        if frames:
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst
        t_prev = now
        frames += 1

        if not args.no_display:
            k = int(probs.argmax())
            draw(frame, CLASSES[k], probs[k], smooth, threshold, fps, alerting)
            cv2.imshow("Distracted driver demo (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if args.max_frames and frames >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t_start
    print(f"{frames} frames in {elapsed:.1f}s ({frames / max(elapsed, 1e-6):.1f} FPS avg), {alerts} alert(s)")


if __name__ == "__main__":
    main()
