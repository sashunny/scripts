"""
Fine-tune the PPE detector (YOLO26) on a CVAT project export in YOLO format, without the
classes you drop (default: harness).

Input: the whole CVAT project exported as "YOLO 1.1" (obj.names + obj_*_data/) or as
"Ultralytics YOLO Detection" (data.yaml + images/ + labels/), unzipped, with images
("Save images" ticked). Several exports can be given together. Track IDs (Detection Track
format) are stripped.

What it does
  1. Reads every image + label file, drops the --drop classes (their boxes are removed) and
     renumbers the remaining classes in the export's order.
  2. Splits train / val. Default: by VIDEO (frames of one video never land on both sides; the
     video is the file name before "frame<number>" / "_f<number>"), falling back to a
     random split when the names don't show enough videos. --split random for 90/10 random.
  3. Writes a YOLO dataset and fine-tunes from --weights (your current best.pt). Ultralytics
     keeps every remaining class's learned weights by name; only the dropped ones go.
  4. Prints per-class precision / recall / mAP on val and saves them to a CSV.

Usage (dev server GPU, 6-8 GB)
  pip install -U ultralytics
  python train.py --data cvat_project_export --weights current_best.pt --name tcb_v2

  --drop harness                classes to leave out (default: harness; --drop with nothing
                                keeps everything)
  --split video | random        default video (see above); --val-frac 0.15 by default
  --batch 2 --imgsz 960         fits YOLO26-m on a 6 GB GPU; raise batch on a bigger GPU
  --resume <run>/weights/last.pt   continue an interrupted run

Output
  datasets/<name>/            the built dataset (data.yaml, images/, labels/) - rebuilt each run
  runs/.../<name>/weights/best.pt, per_class_val.csv
  NOTE: class ids change when a class is dropped (e.g. harness 6 removed -> boots 7 becomes 6).
  Anything that uses numeric ids (DeepStream config, rules engine) must use the new list,
  which is printed at the start and saved in data.yaml.
"""

import argparse
import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SKIP_TXT = {"train.txt", "valid.txt", "val.txt", "test.txt", "obj.data", "obj.names"}


# ---------------------------------------------------------------- reading CVAT exports

def read_names_yaml(path):
    names = yaml.safe_load(Path(path).read_text())["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def load_export(folder, image_dirs=()):
    """-> (names {id: name}, [(image_path, label_path or None)], format)"""
    folder = Path(folder)
    ymls, objs = list(folder.rglob("data.yaml")), list(folder.rglob("obj.names"))
    if ymls:
        root, fmt = ymls[0].parent, "Ultralytics YOLO"
        names = read_names_yaml(ymls[0])
        img_root = root / "images" if (root / "images").exists() else root

        def label_for(img):
            try:
                rel = img.relative_to(root / "images")
                lab = root / "labels" / rel.with_suffix(".txt")
                if lab.exists():
                    return lab
            except ValueError:
                pass
            lab = img.with_suffix(".txt")
            return lab if lab.exists() else None
    elif objs:
        root, fmt = objs[0].parent, "YOLO 1.1"
        lines = [l.strip() for l in objs[0].read_text().splitlines() if l.strip()]
        names = dict(enumerate(lines))
        img_root = root

        def label_for(img):
            lab = img.with_suffix(".txt")              # YOLO 1.1: label next to its image
            return lab if lab.exists() else None
    else:
        raise SystemExit(f"{folder}: no data.yaml (Ultralytics YOLO) or obj.names (YOLO 1.1).")

    images = sorted(p for p in img_root.rglob("*") if p.suffix.lower() in IMG_EXTS)
    pairs = [(p, label_for(p)) for p in images]
    if not pairs and image_dirs:                       # export without images: match by name
        labels = {p.stem: p for p in root.rglob("*.txt") if p.name not in SKIP_TXT}
        found = {p.stem: p for d in image_dirs for p in Path(d).rglob("*")
                 if p.suffix.lower() in IMG_EXTS}
        pairs = [(found[s], labels[s]) for s in sorted(labels) if s in found]
        print(f"  {folder}: no images in the export; matched {len(pairs)} of {len(labels)} "
              f"label files by name in --images")
    if not pairs:
        raise SystemExit(f"{folder} ({fmt}): no images. Export with 'Save images' ticked, or "
                         "pass the frames folder with --images.")
    return names, pairs, fmt


def read_boxes(label_path, names, keep):
    """-> [(new_class_idx, cx, cy, w, h)], Counter of dropped / unknown class names"""
    out, dropped = [], Counter()
    if not label_path:
        return out, dropped
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        name = names.get(int(float(parts[0])), f"id{parts[0]}")
        if name not in keep:
            dropped[name] += 1
            continue
        cx, cy, w, h = map(float, parts[1:5])           # parts[5] = track id, if any
        if w > 0 and h > 0:
            out.append((keep.index(name), cx, cy, w, h))
    return out, dropped


# ---------------------------------------------------------------- split

def video_of(stem, pattern):
    m = re.match(pattern, stem, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return re.sub(r"[_-]*\d+$", "", stem) or stem


def split_video(items, val_frac, pattern, seed, trials=5000):
    groups = defaultdict(list)
    for it in items:
        groups[video_of(it["stem"], pattern)].append(it)
    if len(groups) < 5:
        return None, len(groups)
    n_cls = 1 + max((b[0] for it in items for b in it["boxes"]), default=0)
    gcls = {g: Counter(b[0] for it in its for b in it["boxes"]) for g, its in groups.items()}
    total = Counter()
    for c in gcls.values():
        total.update(c)
    rng, keys = random.Random(seed), sorted(groups)
    best, best_score = None, float("inf")
    for _ in range(trials):
        rng.shuffle(keys)
        val, n = set(), 0
        for g in keys:
            if n >= val_frac * len(items):
                break
            val.add(g)
            n += len(groups[g])
        if len(val) == len(keys):
            continue
        vc = Counter()
        for g in val:
            vc.update(gcls[g])
        score = abs(n / len(items) - val_frac) * 2
        for k in range(n_cls):
            if total[k]:
                share = vc[k] / total[k]
                score += abs(share - val_frac) + (1.0 if share in (0, 1) else 0)
        if score < best_score:
            best, best_score = set(val), score
    train = [it for g in groups if g not in best for it in groups[g]]
    val = [it for g in best for it in groups[g]]
    return (train, val), len(groups)


def split_random(items, val_frac, seed):
    rng = random.Random(seed)
    items = sorted(items, key=lambda it: it["name"])
    rng.shuffle(items)
    n_val = max(1, round(len(items) * val_frac))
    return items[n_val:], items[:n_val]


# ---------------------------------------------------------------- dataset + training

def build(args):
    items, keep, dropped, seen_names = [], None, Counter(), Counter()
    for folder in args.data:
        names, pairs, fmt = load_export(folder, args.images)
        export_classes = [names[i] for i in sorted(names)]
        this_keep = [n for n in export_classes if n not in args.drop]
        if keep is None:
            keep = this_keep
        else:                                          # later exports: add new class names
            keep += [n for n in this_keep if n not in keep]
        n_lab = sum(1 for _, l in pairs if l)
        print(f"{folder} ({fmt}): {len(pairs)} images, {n_lab} label files, classes "
              f"{export_classes}")
        for img, lab in pairs:
            boxes, d = read_boxes(lab, names, keep)
            dropped.update(d)
            items.append({"img": img, "stem": img.stem, "boxes": boxes})
    # unique output names (a project export can repeat names across tasks)
    for it in items:
        seen_names[it["img"].name] += 1
    for it in items:
        nm = it["img"].name
        it["name"] = nm if seen_names[nm] == 1 else f"{it['img'].parent.name}_{nm}"

    if args.split == "video":
        res, n_groups = split_video(items, args.val_frac, args.group_regex, args.seed)
        if res is None:
            print(f"Only {n_groups} videos recognisable in the file names - using a random split.")
            train, val = split_random(items, args.val_frac, args.seed)
        else:
            train, val = res
            print(f"Split by video: {n_groups} videos")
    else:
        train, val = split_random(items, args.val_frac, args.seed)

    out = Path(args.dataset_dir)
    if out.exists():
        shutil.rmtree(out)
    for split, its in (("train", train), ("val", val)):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for it in its:
            dst = out / "images" / split / it["name"]
            try:
                if args.link:
                    dst.hardlink_to(it["img"])
                else:
                    shutil.copy2(it["img"], dst)
            except OSError:
                shutil.copy2(it["img"], dst)
            (out / "labels" / split / f"{Path(it['name']).stem}.txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n"
                        for c, x, y, w, h in it["boxes"]))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(keep)))

    tc = Counter(b[0] for it in train for b in it["boxes"])
    vc = Counter(b[0] for it in val for b in it["boxes"])
    print(f"\n{len(train)} train / {len(val)} val images "
          f"({sum(1 for it in items if not it['boxes'])} with no boxes)")
    if dropped:
        print(f"Dropped boxes: {dict(dropped)}")
    print(f"\n  {'id':>3s}  {'class':24s} {'train':>7s} {'val':>6s}")
    for i, n in enumerate(keep):
        flag = "  <- NOT IN VAL" if tc[i] and not vc[i] else ("  <- no boxes" if not tc[i] + vc[i] else "")
        print(f"  {i:3d}  {n:24s} {tc[i]:7d} {vc[i]:6d}{flag}")
    return out, keep


def report(best, data_yaml, args, name):
    from ultralytics import YOLO
    m = YOLO(best).val(data=str(data_yaml), imgsz=args.imgsz, batch=args.batch, device=args.device,
                       plots=True, project="runs/train", name=f"{name}_val", exist_ok=True,
                       verbose=False)
    rows = []
    for i, k in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        rows.append([m.names[int(k)], p, r, ap50, ap])
    print(f"\n{'class':24s} {'P':>6s} {'R':>6s} {'mAP50':>7s} {'mAP50-95':>9s}")
    for n, p, r, a50, a in rows:
        print(f"{n:24s} {p:6.3f} {r:6.3f} {a50:7.3f} {a:9.3f}")
    print(f"{'ALL':24s} {m.box.mp:6.3f} {m.box.mr:6.3f} {m.box.map50:7.3f} {m.box.map:9.3f}")
    out_csv = Path(best).parent.parent / "per_class_val.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "mAP50", "mAP50-95"])
        w.writerows([[n, f"{p:.4f}", f"{r:.4f}", f"{a50:.4f}", f"{a:.4f}"] for n, p, r, a50, a in rows])
    print(f"\nBest weights: {best}\nPer-class results: {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", help="unzipped CVAT export(s), YOLO 1.1 or Ultralytics YOLO")
    ap.add_argument("--images", nargs="*", default=[], help="frames folder(s), if the export has no images")
    ap.add_argument("--weights", help="model to fine-tune from (your current best.pt)")
    ap.add_argument("--drop", nargs="*", default=["harness"], help="classes to leave out")
    ap.add_argument("--name", default="ppe_finetune")
    ap.add_argument("--dataset-dir", default=None, help="default: datasets/<name>")
    ap.add_argument("--split", choices=["video", "random"], default="video")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--group-regex", default=r"^(.+?)[_-]*(?:frame|f)[_-]*\d+(?:_p\d+)?$",
                    help="regex on the file stem; group(1) = video name")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--link", action="store_true", help="hard-link images instead of copying")
    ap.add_argument("--resume", default=None, help="last.pt of an interrupted run")
    args = ap.parse_args()
    args.dataset_dir = args.dataset_dir or f"datasets/{args.name}"

    from ultralytics import YOLO
    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        report(model.trainer.best, Path(args.dataset_dir) / "data.yaml", args, args.name)
        return
    if not (args.data and args.weights):
        ap.error("--data and --weights are required (or --resume)")

    data_dir, classes = build(args)
    old = YOLO(args.weights).names
    print(f"\nStarting model: {len(old)} classes; new model: {len(classes)} classes")
    missing = [c for c in classes if c not in old.values()]
    if missing:
        print(f"  New classes not in the starting model (learned from scratch): {missing}")
    model = YOLO(args.weights)
    model.train(data=str(data_dir / "data.yaml"), imgsz=args.imgsz, epochs=args.epochs,
                patience=args.patience, batch=args.batch, device=args.device,
                workers=args.workers, seed=args.seed, project="runs/train", name=args.name,
                exist_ok=True, amp=True, mixup=0.1, close_mosaic=15, plots=True)
    report(model.trainer.best, data_dir / "data.yaml", args, args.name)


if __name__ == "__main__":
    main()
