#!/usr/bin/env python3
"""
Pre-annotate extracted frames with an existing YOLO model, for review in CVAT.

Expected input
  data/
    MNB/  *.jpg
    DBF/  *.jpg

Output (one CVAT-ready zip per folder, format "YOLO 1.1")
  data/preannotations/MNB_yolo11.zip
  data/preannotations/DBF_yolo11.zip
  data/preannotations/<FOLDER>/review_list.txt   <- frames to check first

Because each folder holds only one bag type, the class is taken from the
folder name by default (MNB -> mnb, DBF -> dbf). The model only has to find
the boxes, so class mistakes of the old model don't reach CVAT.

Usage
  python preannotate.py --model old_yolo26s.pt --data data
  python preannotate.py --model old_yolo26s.pt --data data --batch 8 --conf 0.35
  python preannotate.py --model old_yolo26s.pt --data data --roi "400,300 900,300 1100,1080 250,1080"

Import in CVAT: open the task -> Actions -> Upload annotations -> "YOLO 1.1"
-> pick the zip. The task's labels must be named exactly: dbf, mnb.
"""
import argparse
import gc
import shutil
import sys
import zipfile
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ["dbf", "mnb"]  # id 0 = dbf, 1 = mnb (must match the CVAT task labels)


def parse_args():
    p = argparse.ArgumentParser(description="Pre-annotate frames with a YOLO model for CVAT")
    p.add_argument("--model", required=True, help="old model weights, e.g. best.pt")
    p.add_argument("--data", default="data", help="folder containing MNB/ and DBF/")
    p.add_argument("--folders", nargs="+", default=["MNB", "DBF"])
    p.add_argument("--out", default=None, help="default: <data>/preannotations")
    p.add_argument("--batch", type=int, default=8,
                   help="images per GPU batch; lower it if you get CUDA out of memory")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.30, help="min confidence to keep a box")
    p.add_argument("--iou", type=float, default=0.6,
                   help="boxes overlapping more than this are treated as the same bag")
    p.add_argument("--device", default="0", help="'0' for the GPU, 'cpu' to test without one")
    p.add_argument("--review-below", type=float, default=0.6,
                   help="frames with any box under this confidence go on the review list")
    p.add_argument("--use-model-class", action="store_true",
                   help="keep the model's class instead of the folder's class")
    p.add_argument("--roi", default=None,
                   help="belt polygon in pixels 'x,y x,y ...'; boxes whose centre is "
                        "outside it are dropped")
    return p.parse_args()


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dedupe(boxes, thr):
    """One box per bag: keep the highest score among overlapping boxes, any class."""
    kept = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(b, k) <= thr for k in kept):
            kept.append(b)
    return kept


def inside(poly, x, y):
    n, hit = len(poly), False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi:
            hit = not hit
        j = i
    return hit


def write_cvat_zip(folder_out: Path, txt_dir: Path, image_names, zip_path: Path):
    (folder_out / "obj.names").write_text("\n".join(CLASSES) + "\n")
    (folder_out / "obj.data").write_text(
        f"classes = {len(CLASSES)}\ntrain = data/train.txt\n"
        f"names = data/obj.names\nbackup = backup/\n")
    (folder_out / "train.txt").write_text(
        "".join(f"data/obj_train_data/{n}\n" for n in image_names))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(folder_out / "obj.names", "obj.names")
        z.write(folder_out / "obj.data", "obj.data")
        z.write(folder_out / "train.txt", "train.txt")
        for t in sorted(txt_dir.glob("*.txt")):
            z.write(t, f"obj_train_data/{t.name}")


def process_folder(model, folder: Path, out_root: Path, a, model_names, roi):
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        print(f"{folder}: no images, skipped")
        return
    folder_class = folder.name.lower()
    if not a.use_model_class and folder_class not in CLASSES:
        sys.exit(f"Folder '{folder.name}' is not one of {CLASSES}; "
                 f"rename it or use --use-model-class")

    folder_out = out_root / folder.name
    txt_dir = folder_out / "obj_train_data"
    shutil.rmtree(folder_out, ignore_errors=True)
    txt_dir.mkdir(parents=True)

    n_boxes, n_empty, n_switched, review = 0, 0, 0, []
    print(f"\n{folder.name}: {len(images)} images")

    for start in range(0, len(images), a.batch):
        chunk = images[start:start + a.batch]  # only this batch is loaded into memory
        results = model.predict([str(p) for p in chunk], imgsz=a.imgsz, conf=a.conf,
                                iou=a.iou, device=a.device, verbose=False)
        for img_path, r in zip(chunk, results):
            h, w = r.orig_shape
            boxes = []
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                boxes.append((x1, y1, x2, y2, float(b.conf[0]), int(b.cls[0])))
            boxes = dedupe(boxes, a.iou)
            if roi:
                boxes = [b for b in boxes if inside(roi, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)]

            lines, confs = [], []
            for x1, y1, x2, y2, conf, cls in boxes:
                model_class = model_names.get(cls, str(cls))
                name = model_class if a.use_model_class else folder_class
                if name != model_class:
                    n_switched += 1
                if name not in CLASSES:
                    continue
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"{CLASSES.index(name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                confs.append(conf)

            (txt_dir / f"{img_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_boxes += len(lines)
            if not lines:
                n_empty += 1
            elif min(confs) < a.review_below:
                review.append((min(confs), img_path.name))

        del results
        done = min(start + a.batch, len(images))
        if done % (a.batch * 25) < a.batch or done == len(images):
            print(f"  {done}/{len(images)} images")
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    review.sort()
    (folder_out / "review_list.txt").write_text(
        "# frames with a low-confidence box, lowest first: check these first in CVAT\n"
        + "".join(f"{c:.2f}  {n}\n" for c, n in review))

    zip_path = out_root / f"{folder.name}_yolo11.zip"
    write_cvat_zip(folder_out, txt_dir, [p.name for p in images], zip_path)

    print(f"  boxes: {n_boxes}   frames with no box: {n_empty}   "
          f"frames to review first: {len(review)}")
    if n_switched:
        print(f"  {n_switched} boxes had the other class from the model; "
              f"saved as '{folder_class}' (folder class)")
    print(f"  CVAT zip: {zip_path}")


def main():
    a = parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("pip install -U ultralytics")

    data = Path(a.data)
    out_root = Path(a.out) if a.out else data / "preannotations"
    out_root.mkdir(parents=True, exist_ok=True)

    roi = None
    if a.roi:
        roi = [tuple(map(float, pt.split(","))) for pt in a.roi.split()]
        if len(roi) < 3:
            sys.exit("--roi needs at least 3 points")

    model = YOLO(a.model)
    model_names = {int(k): v.lower() for k, v in model.names.items()}
    print(f"Model classes: {model_names}")
    if not a.use_model_class:
        print("Class is taken from the folder name (MNB -> mnb, DBF -> dbf).")

    for name in a.folders:
        folder = data / name
        if not folder.is_dir():
            print(f"{folder} not found, skipped")
            continue
        process_folder(model, folder, out_root, a, model_names, roi)

    print("\nDone. In CVAT: task -> Actions -> Upload annotations -> YOLO 1.1 -> the zip.")


if __name__ == "__main__":
    main()
