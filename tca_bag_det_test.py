#!/usr/bin/env python3
"""
Run a trained YOLO bag model on one or more videos on CPU, show the result
live and save an annotated copy of each video.

Classes: 0 = dbf, 1 = mnb

Usage
  python test_video.py --model best.pt --source test.mp4
  python test_video.py --model best.pt --source videos_folder/ --out results/
  python test_video.py --model best.pt --source a.mp4 b.mp4 --conf 0.4 --stride 2

Keys while the window is open
  space = pause/resume    n = next video    q / Esc = quit
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg", ".ts"}
CLASS_NAMES = {0: "dbf", 1: "mnb"}
COLORS = {0: (255, 80, 0), 1: (0, 140, 255)}  # BGR: dbf blue, mnb orange


def parse_args():
    p = argparse.ArgumentParser(description="Test YOLO bag detector on videos (CPU)")
    p.add_argument("--model", required=True, help="trained weights, e.g. runs/.../weights/best.pt")
    p.add_argument("--source", nargs="+", required=True, help="video file(s) or folder(s)")
    p.add_argument("--out", default="test_output", help="folder for annotated videos")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="use the same size as training")
    p.add_argument("--stride", type=int, default=1,
                   help="run the model on every Nth frame (2-3 speeds up CPU a lot)")
    p.add_argument("--display-width", type=int, default=1280, help="max width of the window")
    p.add_argument("--no-show", action="store_true", help="don't open a window, only save")
    return p.parse_args()


def find_videos(sources):
    vids = []
    for s in sources:
        p = Path(s)
        if p.is_dir():
            vids += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS)
        elif p.is_file():
            vids.append(p)
        else:
            print(f"Skipping, not found: {s}")
    return vids


def draw(frame, boxes):
    for x1, y1, x2, y2, conf, cls in boxes:
        color = COLORS.get(cls, (0, 255, 0))
        name = CLASS_NAMES.get(cls, str(cls))
        label = f"{name} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y1, th + base + 4)
        cv2.rectangle(frame, (x1, ty - th - base - 4), (x1 + tw + 6, ty), color, -1)
        cv2.putText(frame, label, (x1 + 3, ty - base - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_hud(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)


def run_video(model, path, a, out_dir):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"Cannot open {path}")
        return "next"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = out_dir / f"{path.stem}_pred.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    win = "bag detection"
    print(f"\n{path.name}: {w}x{h} @ {fps:.1f} fps, {total} frames -> {out_path}")

    boxes, i, paused, action = [], 0, False, "next"
    per_class = {0: 0, 1: 0}
    t_infer, n_infer = 0.0, 0
    frame = None

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            if i % a.stride == 0:
                t0 = time.perf_counter()
                r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                                  device="cpu", verbose=False)[0]
                t_infer += time.perf_counter() - t0
                n_infer += 1
                boxes = []
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    cls = int(b.cls[0])
                    boxes.append((x1, y1, x2, y2, float(b.conf[0]), cls))
                    per_class[cls] = per_class.get(cls, 0) + 1
            draw(frame, boxes)
            ms = 1000 * t_infer / max(n_infer, 1)
            draw_hud(frame, f"{path.name}  frame {i}/{total}  {ms:.0f} ms/inference  "
                            f"dbf=blue  mnb=orange")
            writer.write(frame)
            i += 1
            if i % 100 == 0 and a.no_show:
                print(f"  {i}/{total} frames, {ms:.0f} ms/inference")

        if not a.no_show and frame is not None:
            disp = frame
            if frame.shape[1] > a.display_width:
                s = a.display_width / frame.shape[1]
                disp = cv2.resize(frame, None, fx=s, fy=s)
            cv2.imshow(win, disp)
            key = cv2.waitKey(0 if paused else 1) & 0xFF
            if key in (ord("q"), 27):
                action = "quit"
                break
            if key == ord("n"):
                break
            if key == ord(" "):
                paused = not paused

    cap.release()
    writer.release()
    ms = 1000 * t_infer / max(n_infer, 1)
    print(f"  saved {out_path}  ({i} frames, {ms:.0f} ms per inference on CPU)")
    print(f"  detections summed over frames: dbf={per_class.get(0, 0)}  mnb={per_class.get(1, 0)}")
    return action


def main():
    a = parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Install ultralytics first: pip install -U ultralytics")

    videos = find_videos(a.source)
    if not videos:
        sys.exit("No videos found")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(a.model)
    names = getattr(model, "names", {})
    if names and {int(k): v for k, v in names.items()} != CLASS_NAMES:
        print(f"WARNING: model was trained with names {names}, but this script labels "
              f"0=dbf, 1=mnb. Check the class order.")

    for v in videos:
        if run_video(model, v, a, out_dir) == "quit":
            break
    if not a.no_show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
