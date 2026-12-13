#!/usr/bin/env python3
"""
Train YOLO26s for bag counting (classes dbf / mnb) on a balanced dataset.

What it does
  1. Collects every image + YOLO label under --src. Works with CVAT "YOLO 1.1"
     exports (label .txt next to each image, obj.names), Ultralytics
     images/ + labels/ folders, and Roboflow exports. Several exports
     (e.g. one per CVAT task) can sit side by side under --src.
  2. Splits train/val BY VIDEO (frames of one video never land on both sides).
     A class that comes from only one video (e.g. your single night MNB clip)
     is split by time instead: first part -> train, last part -> val, with a gap.
  3. Balances the training set: if one class has more instances than the
     other, the extra frames go to validation (whole videos first, then the
     tail end of videos).
     Empty (no-bag) frames are capped at --max-empty-frac (15%) of each split;
     the extra empty frames are left out.
  4. Prints class counts per split and how many images are smaller than imgsz.
  5. Writes data.yaml and trains with colour-preserving augmentation.

Usage
  python train_yolo26.py --src /data/bag_dataset --out /data/bag_split --dry-run
  python train_yolo26.py --src /data/bag_dataset --out /data/bag_split --device 0
"""
import argparse
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser(description="Split + train YOLO26 bag counter")
    p.add_argument("--src", required=True, help="annotated dataset root")
    p.add_argument("--out", required=True, help="where the split dataset is written")
    p.add_argument("--names", nargs="+", default=None,
                   help="class order for the trained model (default: dbf mnb, i.e. 0=dbf 1=mnb). "
                        "Each export's own label order is read from its obj.names/data.yaml "
                        "and remapped to this.")
    p.add_argument("--val-frac", type=float, default=0.2, help="val share (0.2 = 80/20 split)")
    p.add_argument("--balance-tol", type=float, default=0.10,
                   help="allowed train imbalance between classes (0.10 = 10%%)")
    p.add_argument("--gap", type=int, default=10,
                   help="frames dropped between train/val when one video is split by time")
    p.add_argument("--group-regex", default=None,
                   help="regex with one capture group giving the video id from the file name")
    p.add_argument("--max-empty-frac", type=float, default=0.15,
                   help="max share of empty (no-bag) frames in each split; extras are left out")
    p.add_argument("--split", choices=["random", "video"], default="random",
                   help="random = 80/20 random frame split (default); "
                        "video = whole clips go to train or val")
    p.add_argument("--night-hours", default="18-6",
                   help="clips starting in this hour range count as night (default 18-6)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    p.add_argument("--dry-run", action="store_true", help="only split and print counts")
    # training
    p.add_argument("--model", default="yolo26s.pt", help="yolo26n/s/m/l/x .pt")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=-1,
                   help="-1 = largest batch that fits the GPU (AutoBatch); else e.g. 8 or 16")
    p.add_argument("--device", default="0", help="'0', '0,1' or 'cpu'")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default="runs/bag_counting")
    p.add_argument("--name", default="yolo26")
    p.add_argument("--patience", type=int, default=30)
    return p.parse_args()


# ------------------------------------------------------------ collection
def label_path_for(img: Path) -> Path:
    sibling = img.with_suffix(".txt")  # CVAT YOLO 1.1: label next to the image
    if sibling.exists():
        return sibling
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def clean_stem(stem: str) -> str:
    # strip Roboflow suffixes like "_jpg.rf.3f9a..."
    return re.sub(r"(_(jpe?g|png|bmp|webp))?\.rf\.[0-9a-f]+$", "", stem, flags=re.I)


def video_id_and_index(stem: str, regex):
    stem = clean_stem(stem)
    if regex:
        m = regex.search(stem)
        gid = m.group(1) if m else stem
    else:
        gid = re.sub(r"[-_]?(frame)?\d+$", "", stem, flags=re.I) or stem
    m = re.search(r"(\d+)$", stem)
    idx = int(m.group(1)) if m else 0
    return gid, idx


NIGHT = (18, 6)  # clips starting at 18:00-05:59 count as night; set with --night-hours


def condition_of(gid: str) -> str:
    """'day' / 'night' from the HHMM at the end of the clip id, e.g. dbf_1128_2045."""
    m = re.search(r"(\d{2})(\d{2})$", gid)
    if not m or int(m.group(1)) > 23:
        return "day"
    h = int(m.group(1))
    start, end = NIGHT
    return "night" if (h >= start or h < end) else "day"


def read_label(path: Path):
    classes = []
    if path.exists():
        for line in path.read_text().splitlines():
            vals = line.split()
            if len(vals) >= 5:
                classes.append(int(float(vals[0])))
    return classes


def remap_lines(path: Path, local_names, names):
    """Label text with class ids rewritten from the export's order to `names`."""
    out = []
    for line in path.read_text().splitlines():
        vals = line.split()
        if len(vals) < 5:
            continue
        cid = int(float(vals[0]))
        if local_names:
            vals[0] = str(names.index(local_names[cid]))
        out.append(" ".join(vals))
    return "\n".join(out) + ("\n" if out else "")


def image_size(path: Path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def collect(src: Path, regex, names):
    frames, n_label_files, problems = [], 0, set()
    for img in sorted(src.rglob("*")):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        lbl = label_path_for(img)
        n_label_files += lbl.exists()
        local = export_names(img.parent, src)
        classes = []
        for cid in read_label(lbl):
            if local:
                if cid >= len(local):
                    problems.add(f"{lbl}: class id {cid} not in {local}")
                    continue
                if local[cid] not in names:
                    problems.add(f"label '{local[cid]}' (from {lbl.parent}) is not in {names}")
                    continue
                classes.append(names.index(local[cid]))
            else:
                classes.append(cid)
        gid, idx = video_id_and_index(img.stem, regex)
        cnt = Counter(classes)
        frames.append({
            "img": img, "lbl": lbl, "group": gid, "idx": idx, "local": local,
            "cond": condition_of(gid),
            "counts": cnt,
            "main": cnt.most_common(1)[0][0] if cnt else None,  # None = empty frame
        })
    if problems:
        for pr in sorted(problems)[:10]:
            print("ERROR:", pr)
        sys.exit("Fix the label names above (or pass --names) and run again.")
    if frames and n_label_files == 0:
        sys.exit("Found images but no label .txt files: export the annotations from CVAT "
                 "with 'Save images' ticked, as 'YOLO 1.1' or 'Ultralytics YOLO Detection'.")
    return frames


DEFAULT_NAMES = ["dbf", "mnb"]


def read_names_file(path: Path):
    """Class names from a CVAT obj.names or an Ultralytics/Roboflow data.yaml."""
    if path.name == "obj.names":
        return [l.strip().lower() for l in path.read_text().splitlines() if l.strip()]
    import yaml
    d = yaml.safe_load(path.read_text()) or {}
    n = d.get("names")
    if isinstance(n, dict):
        return [str(n[k]).lower() for k in sorted(n)]
    if isinstance(n, list):
        return [str(x).lower() for x in n]
    return None


_names_cache = {}


def export_names(folder: Path, src: Path):
    """Walk up from an image's folder to --src and use the first names file found,
    so each CVAT export is read with its own label order."""
    key = folder
    if key in _names_cache:
        return _names_cache[key]
    names, d = None, folder
    while True:
        for fn in ("obj.names", "data.yaml", "data.yml"):
            f = d / fn
            if f.exists():
                try:
                    names = read_names_file(f)
                except Exception as e:
                    print(f"Could not read {f}: {e}")
                if names:
                    break
        if names or d == src or d == d.parent:
            break
        d = d.parent
    _names_cache[key] = names
    return names


# ----------------------------------------------------------------- split
def inst(frames, c):
    return sum(f["counts"][c] for f in frames)


def split(frames, n_cls, val_frac, gap, tol, max_empty, rng):
    by_group = defaultdict(list)
    for f in frames:
        by_group[f["group"]].append(f)
    for g in by_group.values():
        g.sort(key=lambda f: f["idx"])

    # dominant class of each video
    def group_main(g):
        c = Counter()
        for f in g:
            c.update(f["counts"])
        return c.most_common(1)[0][0] if c else None

    groups_of = defaultdict(list)
    for gid, g in by_group.items():
        groups_of[(group_main(g), g[0]["cond"])].append(gid)

    train, val, notes = [], [], []

    for (c, cond), gids in sorted(groups_of.items(), key=lambda kv: str(kv[0])):
        rng.shuffle(gids)
        total = sum(inst(by_group[g], c) for g in gids) if c is not None else \
            sum(len(by_group[g]) for g in gids)

        if len(gids) == 1:
            # single video: split by time with a gap
            g = by_group[gids[0]]
            cut = int(len(g) * (1 - val_frac))
            train += g[:max(cut - gap, 0)]
            val += g[cut:]
            notes.append(f"class {c} ({cond}): only 1 video ('{gids[0]}') -> split by time, "
                         f"{min(gap, cut)} frames dropped at the cut. Val score will be optimistic.")
            continue

        got = 0
        for gid in gids:
            g = by_group[gid]
            amount = inst(g, c) if c is not None else len(g)
            if got < val_frac * total and len(gids) > 1:
                val += g
                got += amount
            else:
                train += g
        if got == 0:
            notes.append(f"class {c} ({cond}): no video went to val")

    # balance train within day and within night: move surplus of the majority class to val
    moved_frames = 0
    for cond in ("day", "night"):
        for _ in range(10000):
            sub = [f for f in train if f["cond"] == cond]
            counts = [inst(sub, c) for c in range(n_cls)]
            present = [x for x in counts if x > 0]
            if len(present) < 2:
                break
            hi = max(range(n_cls), key=lambda c: counts[c])
            lo_n = min(present)
            if counts[hi] <= lo_n * (1 + tol):
                break
            surplus = counts[hi] - lo_n
            cand = defaultdict(list)
            for f in sub:
                cand[f["group"]].append(f)
            # 1) whole videos dominated by the majority class, smallest first
            whole = [g for g in cand.values()
                     if all(f["main"] in (hi, None) for f in g) and inst(g, hi) <= surplus]
            if whole:
                g = min(whole, key=lambda g: inst(g, hi))
                ids = set(id(f) for f in g)
                val += g
                train = [f for f in train if id(f) not in ids]
                continue
            # 2) tail frames of majority-class videos
            tails = [max((f for f in g if f["main"] == hi), key=lambda f: f["idx"])
                     for g in cand.values() if any(f["main"] == hi for f in g)]
            if not tails:
                break
            f = rng.choice(tails)
            train.remove(f)
            val.append(f)
            moved_frames += 1

    if moved_frames:
        notes.append(f"{moved_frames} single frames (video tails) moved train->val to balance; "
                     f"those videos appear in both splits.")

    # cap empty frames in each split; extras are left out
    def cap_empty(frames):
        empty = [f for f in frames if f["main"] is None]
        labelled = len(frames) - len(empty)
        cap = int(max_empty * labelled / max(1 - max_empty, 1e-6))
        if len(empty) <= cap:
            return frames, 0
        rng.shuffle(empty)
        drop = set(id(f) for f in empty[cap:])
        return [f for f in frames if id(f) not in drop], len(drop)

    train, d1 = cap_empty(train)
    val, d2 = cap_empty(val)
    if d1 + d2:
        notes.append(f"{d1 + d2} extra empty frames left out (train {d1}, val {d2}) "
                     f"to keep empties at {max_empty:.0%} of each split.")
    return train, val, notes


def split_random(frames, n_cls, val_frac, tol, max_empty, rng):
    """Random frame-level split, stratified by class, then balance train and cap empties."""
    by_main = defaultdict(list)
    for f in frames:
        by_main[f["main"]].append(f)
    train, val, notes = [], [], []
    for c, fs in by_main.items():
        rng.shuffle(fs)
        k = round(len(fs) * val_frac)
        val += fs[:k]
        train += fs[k:]

    # balance train: move random frames of the majority class to val
    moved = 0
    while True:
        counts = [inst(train, c) for c in range(n_cls)]
        present = [x for x in counts if x > 0]
        if len(present) < 2:
            break
        hi = max(range(n_cls), key=lambda c: counts[c])
        if counts[hi] <= min(present) * (1 + tol):
            break
        cand = [f for f in train if f["main"] == hi]
        if not cand:
            break
        f = rng.choice(cand)
        train.remove(f)
        val.append(f)
        moved += 1
    if moved:
        notes.append(f"{moved} frames of the larger class moved train->val to balance the classes.")

    def cap_empty(fs):
        empty = [f for f in fs if f["main"] is None]
        cap = int(max_empty * (len(fs) - len(empty)) / max(1 - max_empty, 1e-6))
        if len(empty) <= cap:
            return fs, 0
        rng.shuffle(empty)
        drop = set(id(f) for f in empty[cap:])
        return [f for f in fs if id(f) not in drop], len(drop)

    train, d1 = cap_empty(train)
    val, d2 = cap_empty(val)
    if d1 + d2:
        notes.append(f"{d1 + d2} extra empty frames left out (train {d1}, val {d2}) "
                     f"to keep empties at {max_empty:.0%} of each split.")
    notes.append("Random frame split: neighbouring frames of the same clip are in both train "
                 "and val, so val scores will be optimistic. Judge the model on the test videos.")
    return train, val, notes


# --------------------------------------------------------------- report
def report(train, val, names, imgsz, show_cond=False):
    n = len(names)
    w = max(len(x) for x in names + ["empty frames"]) + 2
    print("\n" + "=" * 60)
    print(f"{'':<{w}}{'train inst':>12}{'val inst':>10}{'train frm':>11}{'val frm':>9}")
    for c in range(n):
        print(f"{names[c]:<{w}}{inst(train, c):>12}{inst(val, c):>10}"
              f"{sum(1 for f in train if f['counts'][c]):>11}"
              f"{sum(1 for f in val if f['counts'][c]):>9}")
    print(f"{'empty frames':<{w}}{'':>12}{'':>10}"
          f"{sum(1 for f in train if f['main'] is None):>11}"
          f"{sum(1 for f in val if f['main'] is None):>9}")
    print(f"{'TOTAL frames':<{w}}{'':>12}{'':>10}{len(train):>11}{len(val):>9}")
    if show_cond:
        tg = {f['group'] for f in train}
        vg = {f['group'] for f in val}
        print(f"videos: train {len(tg)}, val {len(vg)}, shared {len(tg & vg)}")
    for cond in (("day", "night") if show_cond else ()):
        tr = [f for f in train if f["cond"] == cond]
        va = [f for f in val if f["cond"] == cond]
        if tr or va:
            parts = "  ".join(f"{names[c]} {inst(tr, c)}/{inst(va, c)}" for c in range(n))
            print(f"{cond:<6} (train/val instances): {parts}   "
                  f"empty {sum(1 for f in tr if f['main'] is None)}/"
                  f"{sum(1 for f in va if f['main'] is None)}")
    tc = [inst(train, c) for c in range(n)]
    if min(tc) > 0:
        print(f"train class ratio (max/min): {max(tc) / min(tc):.2f}")

    small = [s for s in (image_size(f["img"]) for f in train + val) if s and max(s) < imgsz]
    if small:
        print(f"{len(small)} images are smaller than {imgsz}px on the long side "
              f"(smallest {min(small, key=max)}). YOLO letterboxes them up to {imgsz}; "
              f"no action needed.")
    print("=" * 60 + "\n")


# ----------------------------------------------------------- materialize
def materialize(train, val, out: Path, names, copy):
    if out.exists():
        for sub in ("images", "labels"):
            shutil.rmtree(out / sub, ignore_errors=True)
    for split_name, frames in (("train", train), ("val", val)):
        di = out / "images" / split_name
        dl = out / "labels" / split_name
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        used = set()
        for f in frames:
            stem = f["img"].stem
            k = 1
            while stem in used:
                stem = f"{f['img'].stem}_{k}"
                k += 1
            used.add(stem)
            dst_img = di / f"{stem}{f['img'].suffix}"
            dst_lbl = dl / f"{stem}.txt"
            if copy:
                shutil.copy2(f["img"], dst_img)
            else:
                os.symlink(f["img"].resolve(), dst_img)
            if f["lbl"].exists():
                dst_lbl.write_text(remap_lines(f["lbl"], f["local"], names))
            else:
                dst_lbl.write_text("")  # empty frame = negative example
    yaml_path = out / "data.yaml"
    lines = [f"path: {out.resolve()}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


# ----------------------------------------------------------------- train
def train_model(data_yaml, a):
    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(
        data=str(data_yaml),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=a.project,
        name=a.name,
        patience=a.patience,
        seed=a.seed,
        cos_lr=True,
        close_mosaic=10,
        # --- colour is what separates MNB (orange) from DBF (black): keep it ---
        hsv_h=0.0,        # no hue shift
        hsv_s=0.1,        # small saturation change (default 0.7 washes colour out)
        hsv_v=0.3,        # brightness variation for day/night/lighting
        # --- geometry ---
        degrees=0.0,      # camera is fixed
        translate=0.1,
        scale=0.3,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,       # bags can face either way
        flipud=0.0,
        mosaic=1.0,
        mixup=0.0,        # blending bags would mix colours between classes
        copy_paste=0.0,
        plots=True,
    )
    metrics = model.val(data=str(data_yaml), imgsz=a.imgsz, device=a.device, plots=True,
                        project=a.project, name=a.name + "_val")
    print("\nVal mAP50-95:", metrics.box.map, " mAP50:", metrics.box.map50)
    print("Best weights:", Path(model.trainer.best) if getattr(model, "trainer", None) else "see run folder")
    print("Confusion matrix and per-class results are in", metrics.save_dir)


def main():
    a = parse_args()
    src, out = Path(a.src), Path(a.out)
    regex = re.compile(a.group_regex) if a.group_regex else None
    global NIGHT
    NIGHT = tuple(int(x) for x in a.night_hours.split("-"))
    names = [n.lower() for n in a.names] if a.names else DEFAULT_NAMES
    frames = collect(src, regex, names)
    if not frames:
        sys.exit(f"No images found under {src} (expected .../images/... folders)")
    bad = {c for f in frames for c in f["counts"] if c >= len(names)}
    if bad:
        sys.exit(f"Label ids {sorted(bad)} exceed names {names}")

    rng = random.Random(a.seed)
    if a.split == "random":
        print(f"Found {len(frames)} frames. Classes: {names}. Split: random "
              f"{1 - a.val_frac:.0%}/{a.val_frac:.0%}")
        train, val, notes = split_random(frames, len(names), a.val_frac,
                                         a.balance_tol, a.max_empty_frac, rng)
    else:
        groups = Counter(f["group"] for f in frames)
        print(f"Found {len(frames)} frames from {len(groups)} videos. Classes: {names}")
        print("Detected videos (check the grouping looks right):")
        for g, n in groups.most_common():
            print(f"  {g:<40} {n} frames")
        train, val, notes = split(frames, len(names), a.val_frac, a.gap,
                                  a.balance_tol, a.max_empty_frac, rng)
    report(train, val, names, a.imgsz, show_cond=a.split == "video")
    for n in notes:
        print("NOTE:", n)

    if a.dry_run:
        print("\nDry run: nothing written.")
        return
    data_yaml = materialize(train, val, out, names, a.copy)
    print(f"\nWrote split dataset to {out}  ({data_yaml})")
    train_model(data_yaml, a)


if __name__ == "__main__":
    main()
