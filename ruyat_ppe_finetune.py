"""
Fine-tune the existing plant-2 YOLO model on plant-2 data only.
Classes (default): person, truck, helmet, head, boots, non_safety_footwear

Input
  --data     one or more unzipped CVAT exports in "Ultralytics YOLO Detection 1.0" format
             (data.yaml + images/ + labels/; "Detection Track" also works, track IDs are dropped).
             Export the WHOLE project (old + re-annotated frames) so the model keeps what it knew.
             If you pass several exports and the SAME image (identical file) is in more than one,
             the copy from the export listed LAST is used - so list the re-annotated export last
             and its corrected labels replace the old ones.
  --weights  the old plant-2 best.pt to start from
  --classes  classes to train, by name (labels of any other class, e.g. harness, are ignored)

Split: by video (file name before _f00010 / _frame10), so near-identical frames of one clip
never sit in both train and val. Falls back to a random split if there are < 5 videos.
--split random forces a random split.

Default is a gentle fine-tune (AdamW, lr0 0.0005, 1 warmup epoch, backbone frozen) so the model
keeps its accuracy and learns the corrections. --freeze 0 --lr0 0.001 for a stronger update.

Usage (dev server, 6 GB GPU)
  pip install -U ultralytics pyyaml
  python train_plant2_ft.py --data plant2_export \
      --weights runs/yolo26_plant2/plant2_old/weights/best.pt --name plant2_v3

  Resume after an interruption:
  python train_plant2_ft.py --resume <run folder>/weights/last.pt

Output
  datasets/plant2_ft/                           dataset that was trained on (data.yaml, split.csv)
  .../yolo26_plant2/<name>/weights/best.pt      the new model (full path printed at the end;
                                                newer Ultralytics puts it under runs/detect/runs/)
  .../yolo26_plant2/<name>/per_class_val.csv    per-class P / R / mAP on val
"""

import argparse
import csv
import hashlib
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

DEFAULT_CLASSES = ["person", "truck", "helmet", "head", "boots", "non_safety_footwear"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
GROUP_RE = r"^(.+?)[_-]*(?:frame|f)[_-]*\d+(?:_p\d+)?$"


# ---------------------------------------------------------------- reading CVAT exports

def read_names(data_yaml):
    names = yaml.safe_load(Path(data_yaml).read_text())["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}


def read_labels(txt, names, classes):
    out, dropped = [], Counter()
    if txt is None or not txt.exists():
        return out, dropped
    for line in txt.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        name = names.get(int(float(p[0])))
        if name not in classes:
            dropped[name] += 1
            continue
        out.append((classes.index(name), *map(float, p[1:5])))   # p[5] = track id, dropped
    return out, dropped


def file_hash(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def load_export(folder, classes):
    folder = Path(folder)
    ymls = sorted(folder.rglob("data.yaml"))
    if not ymls:
        raise SystemExit(f"{folder}: no data.yaml - export from CVAT as 'Ultralytics YOLO Detection 1.0' "
                         "and unzip it.")
    root = ymls[0].parent
    names = read_names(ymls[0])
    img_dir, lab_dir = root / "images", root / "labels"
    imgs = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise SystemExit(f"{folder}: no images - tick 'Save images' when exporting from CVAT.")
    labels_all = {p for p in lab_dir.rglob("*.txt")}
    items, dropped, used, missing = [], Counter(), set(), 0
    for img in imgs:
        lab = lab_dir / img.relative_to(img_dir).with_suffix(".txt")
        if lab.exists():
            used.add(lab)
        else:
            missing += 1          # CVAT writes no file for an image with no boxes - that's fine
        labels, d = read_labels(lab, names, classes)
        dropped.update(d)
        items.append({"img": img, "labels": labels, "export": folder.name})
    counts = Counter(l[0] for it in items for l in it["labels"])
    print(f"\n{folder}: {len(items)} images ({missing} with no label file = no boxes), "
          f"CVAT labels {list(names.values())}")
    print("  boxes: " + ", ".join(f"{c} {counts[i]}" for i, c in enumerate(classes)))
    orphan = len(labels_all - used)
    if orphan:
        print(f"  WARNING: {orphan} label files have no image with the same path - check the export.")
    for i, c in enumerate(classes):
        if c not in names.values():
            print(f"  WARNING: no '{c}' label in this export: every {c} in it will be learned as "
                  "background.")
    return items, dropped


def merge(exports):
    """Same image (identical bytes) in several exports -> keep the last export's labels.
    Different images that share a file name -> keep both, renamed with their folder."""
    by_hash, order = {}, []
    replaced = 0
    for items in exports:
        for it in items:
            h = file_hash(it["img"])
            if h in by_hash:
                replaced += 1
            else:
                order.append(h)
            by_hash[h] = it
    items = [by_hash[h] for h in order]
    names = Counter(it["img"].name for it in items)
    renamed = 0
    for it in items:
        if names[it["img"].name] > 1:
            it["out"] = f"{it['img'].parent.name}_{it['img'].name}"
            renamed += 1
        else:
            it["out"] = it["img"].name
    if replaced:
        print(f"\n{replaced} images appear in more than one export: used the labels of the export "
              "listed last.")
    if renamed:
        print(f"{renamed} different images shared a file name: kept all, renamed with folder name.")
    return items


# ---------------------------------------------------------------- split

def group_of(name, pattern):
    stem = Path(name).stem
    m = re.match(pattern, stem, flags=re.IGNORECASE)
    return m.group(1) if m else stem


def split_items(items, mode, val_frac, pattern, seed, trials=3000):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for it in items:
        groups[group_of(it["img"].name, pattern)].append(it)
    if mode == "video" and len(groups) < 5:
        print(f"Only {len(groups)} videos found in file names -> random split instead.")
        mode = "random"
    if mode == "random":
        idx = list(range(len(items)))
        rng.shuffle(idx)
        n_val = max(1, round(val_frac * len(items)))
        val = set(idx[:n_val])
        return ([it for i, it in enumerate(items) if i not in val],
                [it for i, it in enumerate(items) if i in val], "random")

    gcls = {g: Counter(l[0] for it in its for l in it["labels"]) for g, its in groups.items()}
    total = Counter()
    for c in gcls.values():
        total.update(c)
    names = sorted(groups)
    best, best_score = None, float("inf")
    for _ in range(trials):
        rng.shuffle(names)
        val, n = set(), 0
        for g in names:
            if n >= val_frac * len(items):
                break
            val.add(g)
            n += len(groups[g])
        if len(val) == len(names):
            continue
        vc = Counter()
        for g in val:
            vc.update(gcls[g])
        score = abs(n / len(items) - val_frac) * 2
        for k in total:
            share = vc[k] / total[k]
            score += abs(share - val_frac) + (1.0 if share in (0, 1) else 0)
        if score < best_score:
            best, best_score = set(val), score
    train = [it for g in groups if g not in best for it in groups[g]]
    val = [it for g in best for it in groups[g]]
    print(f"Split by video: {len(groups) - len(best)} videos train, {len(best)} videos val")
    return train, val, "video"


# ---------------------------------------------------------------- write dataset

def write_dataset(out, train, val, classes, link):
    if out.exists():
        shutil.rmtree(out)
    rows = []
    for split, items in (("train", train), ("val", val)):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for it in items:
            dst = out / "images" / split / it["out"]
            if link:
                try:
                    dst.hardlink_to(it["img"])
                except OSError:
                    shutil.copy2(it["img"], dst)
            else:
                shutil.copy2(it["img"], dst)
            (out / "labels" / split / f"{dst.stem}.txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in it["labels"]))
            rows.append((split, it["out"], it["export"], len(it["labels"])))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(classes))
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\n"
                                   f"val: images/val\nnames:\n{names}\n")
    with open(out / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "image", "export", "boxes"])
        w.writerows(rows)

    ct = Counter(l[0] for it in train for l in it["labels"])
    cv = Counter(l[0] for it in val for l in it["labels"])
    print(f"\n  {'class':22s}{'train':>8s}{'val':>8s}")
    for i, n in enumerate(classes):
        warn = "   <- no val boxes, no score for this class" if cv[i] == 0 else ""
        print(f"  {n:22s}{ct[i]:8d}{cv[i]:8d}{warn}")
    empty = sum(1 for it in train if not it["labels"])
    print(f"  {'images':22s}{len(train):8d}{len(val):8d}   ({empty} train images with no boxes)")
    return out / "data.yaml"


# ---------------------------------------------------------------- report

def per_class_report(metrics, csv_path):
    rows = []
    print(f"\n{'class':22s} {'P':>6s} {'R':>6s} {'mAP50':>7s} {'mAP50-95':>9s}")
    for i, k in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(i)
        rows.append((metrics.names[int(k)], p, r, ap50, ap))
    rows.append(("ALL", metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map))
    for n, p, r, a50, a in rows:
        print(f"{n:22s} {p:6.3f} {r:6.3f} {a50:7.3f} {a:9.3f}")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "mAP50", "mAP50-95"])
        w.writerows([(n, f"{p:.4f}", f"{r:.4f}", f"{a50:.4f}", f"{a:.4f}") for n, p, r, a50, a in rows])
    print(f"Saved {csv_path}")


def evaluate(best, data_yaml, args):
    from ultralytics import YOLO
    run_dir = Path(best).parent.parent
    m = YOLO(best).val(data=str(data_yaml), imgsz=args.imgsz, batch=args.batch, device=args.device,
                       plots=True, project=str(run_dir), name="val_best", exist_ok=True,
                       verbose=False)
    per_class_report(m, run_dir / "per_class_val.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", help="unzipped CVAT export(s), Ultralytics YOLO Detection 1.0")
    ap.add_argument("--weights", help="old plant-2 best.pt to fine-tune")
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--out", default="datasets/plant2_ft")
    ap.add_argument("--split", choices=["video", "random"], default="video")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--group-regex", default=GROUP_RE)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2, help="2 for YOLO26-m at 960 on a 6 GB GPU")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="plant2_ft")
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--freeze", type=int, default=10, help="freeze first N layers (0 = none)")
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--link", action="store_true", help="hard-link images instead of copying")
    ap.add_argument("--resume", default=None, help="last.pt of an interrupted run")
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        evaluate(model.trainer.best, Path(args.out) / "data.yaml", args)
        return
    if not args.data or not args.weights:
        ap.error("--data and --weights are required (or use --resume)")

    old = YOLO(args.weights)
    old_names = list(old.names.values())
    print(f"Starting model {args.weights}: classes {old_names}")
    new = [c for c in args.classes if c not in old_names]
    if new:
        print(f"  Note: {new} not in the old model - those start from scratch.")

    exports, dropped = [], Counter()
    for d in args.data:
        items, dr = load_export(d, args.classes)
        exports.append(items)
        dropped.update(dr)
    if dropped:
        print(f"\nIgnored boxes of classes not trained: {dict(dropped)}")
    items = merge(exports)
    train, val, mode = split_items(items, args.split, args.val_frac, args.group_regex, args.seed)
    data_yaml = write_dataset(Path(args.out), train, val, args.classes, args.link)

    old.train(
        data=str(data_yaml), imgsz=args.imgsz, epochs=args.epochs, patience=args.patience,
        batch=args.batch, device=args.device, workers=args.workers, seed=args.seed,
        project="runs/yolo26_plant2", name=args.name, exist_ok=True, amp=True,
        optimizer=args.optimizer, lr0=args.lr0, warmup_epochs=args.warmup_epochs,
        freeze=args.freeze or None, mixup=0.1, close_mosaic=10, plots=True,
    )
    best = old.trainer.best
    print(f"\nBest weights: {best}")
    evaluate(best, data_yaml, args)


if __name__ == "__main__":
    main()
