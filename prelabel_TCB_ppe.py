"""
Pre-label frames with your trained PPE detector (e.g. YOLO26-m for TCB) and write CVAT-ready
batches: for each batch an images zip (create the CVAT task from it) and a matching YOLO 1.1
annotations zip (import it into that task). Then correct the boxes in CVAT.

Labels come from the model itself: the CVAT project must have the same label names
(cvat_labels.json is written for you - paste it into Project -> Labels -> Raw).

Usage (dev server GPU)
  pip install -U ultralytics
  python prelabel.py --weights best.pt --images new_frames/ --out prelabels/

  --drop harness                classes NOT to pre-label (default: harness, which the harness
                                classifier now handles; --drop with nothing keeps all classes)
  --conf 0.35                   default confidence; rare / small classes get --low-conf
  --class-conf "no uniform=0.5" per-class confidence (repeatable; names as the model has them)
  --batch-size 400              frames per CVAT task (smaller tasks upload faster;
                                e.g. --batch-size 1000 for a single zip pair)
  --no-overlap-rule             keep both boxes when contradicting classes overlap on one
                                object (helmet+head, boots+non_safety_footwear, mask+face+
                                mask_improper, uniform+non_compliant_clothing); default keeps
                                only the more confident one. vest vs uniform is NOT affected.
  --no-vest-rule                keep uniform / non_compliant_clothing boxes on vest wearers
                                (default removes them, per the labelling guideline)

Output (prelabels/)
  part01_images.zip   part01_annotations.zip   part02_...   one pair per CVAT task
  cvat_labels.json    labels for the CVAT project (Raw tab)
  counts.csv          pre-label boxes per class, per frame and in total (for choosing frames)

In CVAT, for each part: Create task -> upload partNN_images.zip -> Submit; then the task's
Actions -> Upload annotations -> format "YOLO 1.1" -> partNN_annotations.zip.
"""

import argparse
import csv
import json
import logging
import zipfile
from collections import Counter
from pathlib import Path

import torch
from torchvision.ops import nms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Classes that can't be on the same object (if the model has them, by any of these names):
# overlapping boxes of one group keep only the most confident one.
EXCLUSIVE_CANDIDATES = [
    ["helmet", "head", "no_helmet", "no helmet"],
    ["boots", "non_safety_footwear", "no_boots", "no boots"],
    ["uniform", "non_compliant_clothing", "no_uniform", "no uniform"],
    ["mask", "face", "no_mask", "no mask", "mask_improper", "improper_mask", "improper mask"],
]
VEST_NAMES = ["vest"]
CLOTHING_NAMES = ["uniform", "non_compliant_clothing", "no_uniform", "no uniform"]
# Small or rare classes: a lower default threshold (missing a box costs more than deleting one)
LOW_CONF_CANDIDATES = ["boots", "non_safety_footwear", "no_boots", "no boots", "mask", "face",
                       "no_mask", "no mask", "mask_improper", "improper_mask", "improper mask",
                       "vest"]


def resolve(boxes, groups, iou):
    """boxes: list of [x1,y1,x2,y2,conf,name]; keep the most confident box per overlap group."""
    for group in groups:
        idx = [i for i, b in enumerate(boxes) if b[5] in group]
        if len(idx) < 2:
            continue
        t = torch.tensor([boxes[i][:5] for i in idx], dtype=torch.float32)
        keep = set(nms(t[:, :4], t[:, 4], iou).tolist())
        drop = {idx[k] for k in range(len(idx)) if k not in keep}
        boxes = [b for i, b in enumerate(boxes) if i not in drop]
    return boxes


def vest_rule(boxes, share=0.6):
    """Vest wearers get only `vest`: drop clothing boxes that contain most of a vest box."""
    vests = [b for b in boxes if b[5] in VEST_NAMES]
    if not vests:
        return boxes
    out = []
    for b in boxes:
        if b[5] in CLOTHING_NAMES:
            covered = False
            for v in vests:
                ix = max(0, min(b[2], v[2]) - max(b[0], v[0]))
                iy = max(0, min(b[3], v[3]) - max(b[1], v[1]))
                if ix * iy > share * max((v[2] - v[0]) * (v[3] - v[1]), 1e-6):
                    covered = True
                    break
            if covered:
                continue
        out.append(b)
    return out


def write_part(out, part, frames, label_names, results):
    tag = f"part{part:02d}"
    with zipfile.ZipFile(out / f"{tag}_images.zip", "w", zipfile.ZIP_STORED) as zi:
        for p in frames:
            zi.write(p, p.name)                           # JPEGs are already compressed
    with zipfile.ZipFile(out / f"{tag}_annotations.zip", "w", zipfile.ZIP_DEFLATED) as za:
        za.writestr("obj.names", "\n".join(label_names) + "\n")
        za.writestr("obj.data", f"classes = {len(label_names)}\ntrain = data/train.txt\n"
                                "names = data/obj.names\nbackup = backup/\n")
        za.writestr("train.txt", "".join(f"data/obj_train_data/{p.name}\n" for p in frames))
        for p in frames:
            (w, h), boxes = results[p]
            lines = []
            for x1, y1, x2, y2, _, name in boxes:
                x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
                lines.append(f"{label_names.index(name)} {(x1 + x2) / 2 / w:.6f} "
                             f"{(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            za.writestr(f"obj_train_data/{p.stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="trained PPE detector best.pt")
    ap.add_argument("--images", required=True, help="folder of frames (subfolders included)")
    ap.add_argument("--out", default="prelabels")
    ap.add_argument("--imgsz", type=int, default=960, help="same as training")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--low-conf", type=float, default=0.25, help="for small / rare classes")
    ap.add_argument("--class-conf", nargs="*", default=[], metavar="NAME=VALUE")
    ap.add_argument("--drop", nargs="*", default=["harness"], help="classes not to pre-label")
    ap.add_argument("--exclusive-iou", type=float, default=0.4)
    ap.add_argument("--no-overlap-rule", action="store_true",
                    help="keep both boxes when contradicting classes overlap (e.g. helmet + head)")
    ap.add_argument("--no-vest-rule", action="store_true",
                    help="keep clothing boxes on vest wearers")
    ap.add_argument("--batch-size", type=int, default=400, help="frames per CVAT task")
    ap.add_argument("--gpu-batch", type=int, default=8, help="images per GPU forward pass")
    ap.add_argument("--device", default="0", help="GPU index or 'cpu'")
    args = ap.parse_args()

    from ultralytics import YOLO
    from ultralytics.utils import LOGGER
    LOGGER.setLevel(logging.ERROR)
    from tqdm import tqdm

    frames = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not frames:
        raise SystemExit(f"No images under {args.images}")
    dupes = [s for s, n in Counter(p.stem for p in frames).items() if n > 1]
    if dupes:
        raise SystemExit(f"{len(dupes)} file names appear twice (CVAT matches by name), e.g. "
                         f"{dupes[:3]}. Rename them so every frame name is unique.")

    model = YOLO(args.weights)
    names = model.names
    unknown = [d for d in args.drop if d not in names.values()]
    if unknown:
        print(f"Note: --drop {unknown} not in the model; ignored.")
    label_names = [names[i] for i in sorted(names) if names[i] not in args.drop]
    keep_ids = [i for i in sorted(names) if names[i] not in args.drop]

    thr = {n: (args.low_conf if n in LOW_CONF_CANDIDATES else args.conf) for n in label_names}
    for kv in args.class_conf:
        n, _, v = kv.rpartition("=")
        if n not in thr:
            raise SystemExit(f"--class-conf: '{n}' is not a model class. Classes: {label_names}")
        thr[n] = float(v)
    groups = [[n for n in g if n in label_names] for g in EXCLUSIVE_CANDIDATES]
    groups = [g for g in groups if len(g) >= 2] if not args.no_overlap_rule else []
    vest_on = not args.no_vest_rule and any(n in label_names for n in VEST_NAMES)

    on_gpu = args.device != "cpu" and torch.cuda.is_available()
    device = args.device if on_gpu else "cpu"
    print(f"{len(frames)} frames | model {Path(args.weights).name}, {len(label_names)} classes "
          f"(dropped: {[d for d in args.drop if d in names.values()]}) | device {device}")
    print("Thresholds: " + ", ".join(f"{n} {t}" for n, t in thr.items()))
    if groups:
        print("Overlap rule (keep the most confident): " + " | ".join("/".join(g) for g in groups))
    if vest_on:
        print("Vest rule on: no clothing box on vest wearers")

    results, per_frame, totals = {}, {}, Counter()
    for i in tqdm(range(0, len(frames), args.gpu_batch), unit="batch", desc="Pre-labelling"):
        chunk = frames[i:i + args.gpu_batch]
        kw = {"half": True} if on_gpu else {}
        try:
            rs = model.predict([str(p) for p in chunk], conf=min(thr.values()), imgsz=args.imgsz,
                               device=device, classes=keep_ids, verbose=False, **kw)
        except torch.OutOfMemoryError:
            raise SystemExit("GPU out of memory - rerun with --gpu-batch 1 (or close other GPU "
                             "jobs; check nvidia-smi).")
        for p, r in zip(chunk, rs):
            h, w = r.orig_shape
            boxes = [[*b, s, names[int(c)]] for b, s, c in
                     zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
                     if s >= thr[names[int(c)]]]
            boxes = resolve(boxes, groups, args.exclusive_iou)
            if vest_on:
                boxes = vest_rule(boxes)
            results[p] = ((w, h), boxes)
            c = Counter(b[5] for b in boxes)
            per_frame[p] = c
            totals.update(c)
        if on_gpu:
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for k, s in enumerate(range(0, len(frames), args.batch_size), 1):
        parts.append((write_part(out, k, frames[s:s + args.batch_size], label_names, results),
                      len(frames[s:s + args.batch_size])))

    (out / "cvat_labels.json").write_text(json.dumps(
        [{"name": n, "type": "rectangle", "attributes": []} for n in label_names], indent=1))
    with open(out / "counts.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "folder"] + label_names)
        for p in frames:
            wr.writerow([p.name, p.parent.name] + [per_frame[p][n] for n in label_names])

    empty = sum(1 for p in frames if not per_frame[p])
    print(f"\nPre-label boxes per class ({len(frames)} frames, {empty} with no boxes):")
    for n in label_names:
        print(f"  {n:24s} {totals[n]:6d}   in {sum(1 for p in frames if per_frame[p][n]):5d} frames")
    print(f"\nWrote {len(parts)} CVAT batch(es) to {out}/:")
    for tag, n in parts:
        print(f"  {tag}_images.zip + {tag}_annotations.zip   ({n} frames)")
    print(f"Labels for the CVAT project: {out / 'cvat_labels.json'}")
    print(f"Per-frame counts (to pick frames by class or folder): {out / 'counts.csv'}")


if __name__ == "__main__":
    main()
