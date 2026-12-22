#!/usr/bin/env python3
"""
Pre-annotate videos for a single-class "bag" detector using the current
2-class (mnb / dbf) YOLO model. Any mnb or dbf box is saved as class 0 "bag".

Steps
  1. Read each video and keep one frame every --every seconds.
  2. Run the current model on those frames, a small batch at a time (GPU memory friendly).
  3. Merge overlapping boxes regardless of class, so a bag the model saw as
     both mnb and dbf gets ONE "bag" box.
  4. Keep empty frames at most --max-empty-frac of the dataset (extras are not saved).
  5. Save images + YOLO labels, plus CVAT-ready zips.
  6. Save a cropped image of every bag box, sorted by class, for a classifier later.

Output (--out)
  images/train/<video>_<frame>.jpg
  labels/train/<video>_<frame>.txt        "0 cx cy w h" per bag
  data.yaml, train.txt                    (names: {0: bag})
  cvat_ultralytics.zip                    CVAT: Upload annotations -> "Ultralytics YOLO Detection 1.0"
  cvat_yolo11.zip                         CVAT: Upload annotations -> "YOLO 1.1"
  review_list.txt                         frames with low-confidence boxes, check these first
  crops/<class>/<frame>_<n>.jpg           one image per bag (class: see --crop-class)
  crops/crops.csv                         crop file, video, frame, box, model class, confidence,
                                          class used, whether it touches the frame edge

Usage
  python preannotate_bag.py --model tca-bag.pt --videos videos/ --out bag_data
  python preannotate_bag.py --model tca-bag.pt --videos a.mp4 b.mp4 --every 0.5 --batch 4
"""
import argparse
import random
import shutil
import sys
import zipfile
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg", ".ts"}


def parse_args():
    p = argparse.ArgumentParser(description="Pre-annotate videos as a single 'bag' class")
    p.add_argument("--model", required=True, help="current mnb/dbf model weights")
    p.add_argument("--videos", nargs="+", required=True, help="video files and/or folders")
    p.add_argument("--out", default="bag_data")
    p.add_argument("--every", type=float, default=1.0, help="seconds between saved frames")
    p.add_argument("--batch", type=int, default=8, help="frames per model call; lower if out of GPU memory")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.3, help="min confidence to keep a box")
    p.add_argument("--merge-iou", type=float, default=0.5,
                   help="overlapping boxes above this IoU are the same bag, whatever the class")
    p.add_argument("--device", default="0", help="'0' for the GPU, 'cpu' to run without one")
    p.add_argument("--max-empty-frac", type=float, default=0.15,
                   help="max share of saved frames with no bag; 1.0 keeps all")
    p.add_argument("--review-below", type=float, default=0.5,
                   help="frames with a box under this confidence go on the review list")
    p.add_argument("--roi", default=None,
                   help="belt polygon in pixels 'x,y x,y ...'; boxes centred outside it are dropped")
    p.add_argument("--jpg-quality", type=int, default=95)
    p.add_argument("--no-crops", action="store_true", help="don't save bag crops")
    p.add_argument("--crop-class", choices=["auto", "name", "model", "none"], default="auto",
                   help="folder for each crop: 'name' = mnb/dbf from the video file name, "
                        "'model' = the current model's class, 'none' = all in crops/unsorted, "
                        "'auto' = name if the video name contains mnb or dbf, else model")
    p.add_argument("--crop-pad", type=float, default=0.10, help="extra margin around each crop")
    p.add_argument("--crop-min", type=int, default=32, help="skip crops smaller than this (px)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def find_videos(items):
    vids = []
    for s in items:
        p = Path(s)
        if p.is_dir():
            vids += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS)
        elif p.is_file():
            vids.append(p)
        else:
            print(f"Skipping, not found: {s}")
    return vids


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge(boxes, thr):
    """One box per bag: keep the highest score among overlapping boxes, any class."""
    kept = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(b, k) <= thr for k in kept):
            kept.append(b)
    return kept


def inside(poly, x, y):
    hit, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi:
            hit = not hit
        j = i
    return hit


def safe(name):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def free_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main():
    a = parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("pip install -U ultralytics")

    videos = find_videos(a.videos)
    if not videos:
        sys.exit("No videos found")
    roi = [tuple(map(float, pt.split(","))) for pt in a.roi.split()] if a.roi else None

    out = Path(a.out)
    img_dir, lbl_dir = out / "images" / "train", out / "labels" / "train"
    for d in (img_dir, lbl_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)

    model = YOLO(a.model)
    print(f"Model classes {dict(model.names)} -> all saved as class 0 'bag'")

    # ---- pass 1: run the model, keep results in memory (labels only, not images)
    records = []  # (video_path, frame_index, name, lines, min_conf)
    stats = {"frames": 0, "boxes": 0, "merged": 0, "empty": 0}
    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"Cannot open {vp}, skipped")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        step = max(1, round(fps * a.every))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"\n{vp.name}: {total} frames @ {fps:.1f} fps, keeping 1 in {step}")
        stem = safe(vp.stem)
        batch, idx, n_vid = [], 0, 0

        def run(batch):
            results = model.predict([f for _, f in batch], imgsz=a.imgsz, conf=a.conf,
                                    device=a.device, verbose=False)
            for (fi, frame), r in zip(batch, results):
                h, w = frame.shape[:2]
                raw = [(*b.xyxy[0].tolist(), float(b.conf[0]), int(b.cls[0])) for b in r.boxes]
                boxes = merge(raw, a.merge_iou)
                stats["merged"] += len(raw) - len(boxes)
                if roi:
                    boxes = [b for b in boxes if inside(roi, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)]
                lines = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}" for x1, y1, x2, y2, _, _ in boxes]
                min_conf = min((b[4] for b in boxes), default=None)
                records.append((vp, fi, f"{stem}_{fi:06d}", lines, min_conf, boxes))
                stats["boxes"] += len(lines)
                stats["empty"] += not lines
            free_gpu()

        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    batch.append((idx, frame))
                    n_vid += 1
                if len(batch) >= a.batch:
                    run(batch)
                    batch = []
            idx += 1
        if batch:
            run(batch)
        cap.release()
        stats["frames"] += n_vid
        print(f"  {n_vid} frames processed")

    if not records:
        sys.exit("No frames processed")

    # ---- cap empty frames
    rng = random.Random(a.seed)
    empty = [r for r in records if not r[3]]
    labelled = len(records) - len(empty)
    cap_n = len(empty) if a.max_empty_frac >= 1 else int(a.max_empty_frac * labelled / (1 - a.max_empty_frac))
    rng.shuffle(empty)
    drop = {id(r) for r in empty[cap_n:]}
    keep = [r for r in records if id(r) not in drop]

    # ---- crop setup
    model_names = {int(k): str(v).lower() for k, v in model.names.items()}
    crop_root = out / "crops"
    shutil.rmtree(crop_root, ignore_errors=True)
    crop_rows, crop_counts, small = [], {}, 0

    def crop_class(vp, cls):
        if a.crop_class == "none":
            return "unsorted", "none"
        low = vp.stem.lower()
        from_name = [n for n in ("mnb", "dbf") if n in low]
        if a.crop_class in ("name", "auto") and len(from_name) == 1:
            return from_name[0], "video name"
        if a.crop_class == "name":
            return "unsorted", "name not found"
        return model_names.get(cls, str(cls)), "model"

    def save_crops(vp, fi, name, frame, boxes):
        nonlocal_small = 0
        h, w = frame.shape[:2]
        for k, (x1, y1, x2, y2, conf, cls) in enumerate(boxes):
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < a.crop_min:
                nonlocal_small += 1
                continue
            px, py = bw * a.crop_pad, bh * a.crop_pad
            cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
            label, source = crop_class(vp, cls)
            d = crop_root / label
            d.mkdir(parents=True, exist_ok=True)
            fn = f"{name}_{k}.jpg"
            cv2.imwrite(str(d / fn), frame[cy1:cy2, cx1:cx2], [cv2.IMWRITE_JPEG_QUALITY, a.jpg_quality])
            edge = x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2
            crop_rows.append([f"{label}/{fn}", vp.name, fi, int(x1), int(y1), int(x2), int(y2),
                              model_names.get(cls, cls), f"{conf:.3f}", label, source, int(edge)])
            crop_counts[label] = crop_counts.get(label, 0) + 1
        return nonlocal_small

    # ---- pass 2: save the kept frames (re-read only those)
    want = {}
    for r in keep:
        want.setdefault(r[0], {})[r[1]] = r
    for vp, frames in want.items():
        cap = cv2.VideoCapture(str(vp))
        idx, last = 0, max(frames)
        while idx <= last:
            ok = cap.grab()
            if not ok:
                break
            if idx in frames:
                ok, frame = cap.retrieve()
                if ok:
                    r = frames[idx]
                    cv2.imwrite(str(img_dir / f"{r[2]}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, a.jpg_quality])
                    (lbl_dir / f"{r[2]}.txt").write_text("\n".join(r[3]) + ("\n" if r[3] else ""))
                    if not a.no_crops and r[5]:
                        small += save_crops(vp, idx, r[2], frame, r[5])
            idx += 1
        cap.release()

    # ---- dataset files and CVAT zips
    names = sorted(r[2] for r in keep)
    (out / "data.yaml").write_text("path: .\ntrain: train.txt\nnames:\n  0: bag\n")
    (out / "train.txt").write_text("".join(f"images/train/{n}.jpg\n" for n in names))
    with zipfile.ZipFile(out / "cvat_ultralytics.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "data.yaml", "data.yaml")
        z.write(out / "train.txt", "train.txt")
        for n in names:
            z.write(lbl_dir / f"{n}.txt", f"labels/train/{n}.txt")
    with zipfile.ZipFile(out / "cvat_yolo11.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("obj.names", "bag\n")
        z.writestr("obj.data", "classes = 1\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n")
        z.writestr("train.txt", "".join(f"data/obj_train_data/{n}.jpg\n" for n in names))
        for n in names:
            z.write(lbl_dir / f"{n}.txt", f"obj_train_data/{n}.txt")

    review = sorted((r[4], r[2]) for r in keep if r[4] is not None and r[4] < a.review_below)
    (out / "review_list.txt").write_text(
        "# frames with a low-confidence box, lowest first: check these first in CVAT\n"
        + "".join(f"{c:.2f}  {n}.jpg\n" for c, n in review))

    if not a.no_crops and crop_rows:
        import csv
        with open(crop_root / "crops.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["crop", "video", "frame", "x1", "y1", "x2", "y2", "model_class",
                         "confidence", "class_folder", "class_source", "touches_edge"])
            wr.writerows(crop_rows)

    kept_empty = sum(1 for r in keep if not r[3])
    print("\n" + "=" * 56)
    print(f"frames processed : {stats['frames']}")
    print(f"frames saved     : {len(keep)}  (with bags {len(keep) - kept_empty}, empty {kept_empty})")
    print(f"empty left out   : {len(empty) - min(cap_n, len(empty))}")
    print(f"bag boxes saved  : {sum(len(r[3]) for r in keep)}")
    print(f"double boxes merged into one bag: {stats['merged']}")
    print(f"frames to review first: {len(review)}  (review_list.txt)")
    if not a.no_crops:
        parts = ", ".join(f"{k} {v}" for k, v in sorted(crop_counts.items())) or "none"
        print(f"bag crops saved  : {sum(crop_counts.values())}  ({parts}); "
              f"{small} skipped as smaller than {a.crop_min}px")
    print(f"output: {out.resolve()}")
    print("=" * 56)


if __name__ == "__main__":
    main()
