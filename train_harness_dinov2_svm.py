"""
Harness classifier: frozen DINOv2 features + SVM, trained on person crops.

Input (one sub-folder per class):
  crops/
    harness/     no_harness/
Split (default): random 90% train / 10% val, stratified by class, fixed seed; no test set
(test on separate videos). File names are not used. Note: frames of the same clip are near
duplicates, so a random val score is optimistic - the video test is the real check.
Optional: --split video / time group crops by the video name in <video>_f<frame>_p<n>.jpg.

How it works
  1. Every crop is letterboxed to --img-size (multiple of 14) and passed through a FROZEN
     DINOv2 ViT on the GPU. Small crops (e.g. 97x207) are simply scaled up; that's fine.
  2. Features = CLS token + mean of the patch tokens, L2-normalised, standardised.
     Training crops are also fed mirrored, which doubles the training data for free.
  3. An SVM is trained; C is chosen by cross-validation grouped by video.
  4. Linear SVM (default) or logistic regression: the backbone, normalisation, SVM and its
     probability calibration are folded into ONE model:
        harness_dinov2.pt    TorchScript: uint8-range RGB crop (N,3,S,S) -> probabilities (N,2)
        harness_dinov2.onnx  same model, for TensorRT / DeepStream (--onnx)
     The RBF SVM can't be folded: it is saved as a scikit-learn .joblib only (not for DeepStream).

Usage (dev server GPU)
  pip install -U timm scikit-learn onnx
  python train_harness_dinov2_svm.py --data crops --out harness_dinov2 --onnx

  --backbone vit_base_patch14_dinov2.lvd142m   bigger backbone (slower, sometimes better)
  --img-size 280                               more resolution for thin straps (multiple of 14)
  --clf rbf | logreg                           other classifiers to compare
  --train-only plant2_ --boost plant2_=4       small-site crops: always in train, weighted up

Output (<out>/)
  harness_dinov2.pt / .onnx          the deployable model (linear classifiers)
  harness_dinov2_meta.json           classes, preprocessing, threshold table
  harness_svm.joblib                 the scikit-learn pipeline (all classifiers)
  val_predictions.csv                every val crop with its probabilities
  features_cache.npz                 cached features: a re-run with other --clf / C is fast
"""

import argparse
import csv
import json
import random
import re
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- data + split

def video_of(path):
    m = re.match(r"^(.*)_f\d+_p\d+$", path.stem)
    return m.group(1) if m else re.sub(r"[_-]*\d+$", "", path.stem)


def frame_of(path):
    m = re.search(r"_f(\d+)_p\d+$", path.stem)
    return int(m.group(1)) if m else None


def load_items(root, min_height):
    classes = sorted(d.name for d in Path(root).iterdir() if d.is_dir())
    if len(classes) != 2:
        raise SystemExit(f"Expected 2 class folders (harness, no_harness) in {root}, found {classes}")
    items, small = [], 0
    for i, c in enumerate(classes):
        for p in sorted((Path(root) / c).rglob("*")):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            if min_height:
                with Image.open(p) as im:
                    if im.height < min_height:
                        small += 1
                        continue
            items.append((p, i))
    if small:
        print(f"Skipped {small} crops shorter than {min_height} px")
    return classes, items


def split_random(items, val_frac, seed):
    """Stratified random split: val_frac of each class goes to val."""
    rng = random.Random(seed)
    train, val = [], []
    for c in sorted({c for _, c in items}):
        its = [it for it in items if it[1] == c]
        rng.shuffle(its)
        n_val = max(1, round(len(its) * val_frac))
        val += its[:n_val]
        train += its[n_val:]
    print(f"Random split (seed {seed}): {len(train)} train, {len(val)} val")
    return train, val


def split_by_time(items, val_frac, block_s, gap_s, fps):
    if any(frame_of(p) is None for p, _ in items):
        raise SystemExit("--split time needs crop names like <video>_f<frame>_p<n>.jpg")
    k, block, gap = max(2, round(1 / val_frac)), block_s * fps, gap_s * fps
    total = Counter(c for _, c in items)
    by_video = defaultdict(list)
    for it in items:
        by_video[video_of(it[0])].append(it)
    best = None
    for offset in range(k):
        train, val, dropped = [], [], 0
        for v, its in by_video.items():
            vb = {b for b in range(int(max(frame_of(p) for p, _ in its) // block) + 1)
                  if (b + offset + zlib.crc32(v.encode()) % k) % k == 0}
            for it in its:
                f = frame_of(it[0])
                if int(f // block) in vb:
                    val.append(it)
                elif any(abs(f - b * block) < gap or abs(f - (b + 1) * block) < gap for b in vb):
                    dropped += 1
                else:
                    train.append(it)
        vc = Counter(c for _, c in val)
        score = sum(abs(vc[c] / max(total[c], 1) - val_frac) + (vc[c] == 0) for c in total)
        if best is None or score < best[0]:
            best = (score, train, val, dropped)
    _, train, val, dropped = best
    print(f"Time split: {len(train)} train, {len(val)} val, {dropped} dropped as near-duplicates")
    return train, val


def split_by_video(items, val_frac, seed, trials=5000):
    groups = defaultdict(list)
    for it in items:
        groups[video_of(it[0])].append(it)
    if len(groups) < 3:
        raise SystemExit(f"Only {len(groups)} videos in the crop names; use --split time.")
    gc = {g: Counter(c for _, c in its) for g, its in groups.items()}
    total = Counter(c for _, c in items)
    rng, names = random.Random(seed), sorted(groups)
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
            vc.update(gc[g])
        score = abs(n / len(items) - val_frac) * 2 + sum(
            abs(vc[k] / total[k] - val_frac) + (vc[k] in (0, total[k])) for k in total)
        if score < best_score:
            best, best_score = set(val), score
    print(f"Video split: val = {sorted(best)}")
    return ([it for g in groups if g not in best for it in groups[g]],
            [it for g in best for it in groups[g]])


# ---------------------------------------------------------------- backbone + features

def letterbox(img, size, pad):
    s = min(size / img.width, size / img.height)
    nw, nh = max(1, round(img.width * s)), max(1, round(img.height * s))
    canvas = Image.new("RGB", (size, size), pad)
    canvas.paste(img.resize((nw, nh), Image.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
    return canvas


class Backbone(nn.Module):
    """uint8-range RGB (N,3,S,S) -> L2-normalised [CLS, mean(patch tokens)] features."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)
        self.n_prefix = getattr(vit, "num_prefix_tokens", 1)

    def forward(self, x):
        x = (x - self.mean) / self.std
        t = self.vit.forward_features(x)
        feat = torch.cat([t[:, 0], t[:, self.n_prefix:].mean(1)], dim=1)
        return F.normalize(feat, dim=1)


class HarnessModel(nn.Module):
    """Backbone + folded scaler/SVM/calibration -> class probabilities (N,2)."""

    def __init__(self, backbone, w, b):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(w.shape[0], 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(w, dtype=torch.float32).view(1, -1))
            self.head.bias.copy_(torch.as_tensor([b], dtype=torch.float32))

    def forward(self, x):
        z = self.head(self.backbone(x))                  # logit of class 1 vs class 0
        return torch.cat([torch.zeros_like(z), z], dim=1).softmax(dim=1)


@torch.no_grad()
def extract(backbone, items, size, pad, device, batch, flip=False):
    feats = []
    for i in range(0, len(items), batch):
        imgs = []
        for p, _ in items[i:i + batch]:
            im = Image.open(p).convert("RGB")
            if flip:
                im = ImageOps.mirror(im)
            imgs.append(np.asarray(letterbox(im, size, pad), dtype=np.float32))
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            feats.append(backbone(x).float().cpu())
        print(f"  features {min(i + batch, len(items))}/{len(items)}", end="\r")
    print()
    return torch.cat(feats).numpy()


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with harness/ and no_harness/")
    ap.add_argument("--out", default="harness_dinov2")
    ap.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--img-size", type=int, default=224, help="multiple of 14")
    ap.add_argument("--pad-color", type=int, default=0,
                    help="letterbox grey level; 0 (black) matches DeepStream's padding")
    ap.add_argument("--clf", choices=["linear_svm", "rbf_svm", "logreg"], default="linear_svm")
    ap.add_argument("--C", type=float, nargs="*", default=[0.01, 0.03, 0.1, 0.3, 1, 3, 10],
                    help="values of C to try (chosen by grouped cross-validation)")
    ap.add_argument("--no-flip", action="store_true", help="don't add mirrored training crops")
    ap.add_argument("--split", choices=["random", "video", "time"], default="random",
                    help="random: stratified 90/10 (default); video/time: grouped by video name")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--block-seconds", type=float, default=30)
    ap.add_argument("--gap-seconds", type=float, default=10)
    ap.add_argument("--video-fps", type=float, default=25)
    ap.add_argument("--train-only", nargs="*", default=[], metavar="PREFIX")
    ap.add_argument("--boost", nargs="*", default=[], metavar="PREFIX=FACTOR")
    ap.add_argument("--min-height", type=int, default=0, help="skip crops shorter than this")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--onnx", action="store_true", help="also export ONNX (linear classifiers)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true", help="(testing only)")
    args = ap.parse_args()

    import joblib
    import timm
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    if args.img_size % 14:
        raise SystemExit("--img-size must be a multiple of 14 (e.g. 224, 280, 336)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no CUDA GPU visible - feature extraction on CPU will be slow.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pad = (args.pad_color,) * 3

    # data + split
    classes, items = load_items(args.data, args.min_height)
    sizes = [Image.open(p).size for p, _ in items[:: max(1, len(items) // 300)]]
    print(f"{len(items)} crops, classes {classes}; typical size "
          f"{int(np.median([s[0] for s in sizes]))}x{int(np.median([s[1] for s in sizes]))} px")
    if args.split == "random":
        train, val = split_random(items, args.val_frac, args.seed)
    elif args.split == "time":
        train, val = split_by_time(items, args.val_frac, args.block_seconds, args.gap_seconds,
                                   args.video_fps)
    else:
        train, val = split_by_video(items, args.val_frac, args.seed)
    if args.train_only:
        moved = [it for it in val if it[0].name.startswith(tuple(args.train_only))]
        val = [it for it in val if it not in moved]
        train += moved
        print(f"--train-only: {len(moved)} crops moved from val to train")
    tc, vc = Counter(c for _, c in train), Counter(c for _, c in val)
    print(f"\n  {'class':12s} {'train':>6s} {'val':>5s}")
    for i, c in enumerate(classes):
        print(f"  {c:12s} {tc[i]:6d} {vc[i]:5d}" + ("  <- NOT IN VAL" if not vc[i] else ""))

    # backbone + features (cached)
    vit = timm.create_model(args.backbone, pretrained=not args.no_pretrained, num_classes=0,
                            img_size=args.img_size)
    backbone = Backbone(vit).to(device).eval()
    key = f"{args.backbone}|{args.img_size}|{args.pad_color}|{args.no_pretrained}"
    cache = out / "features_cache.npz"
    feats = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if str(z["key"]) == key:
            feats = dict(zip(z["paths"].tolist(), z["feats"]))
            feats_f = dict(zip(z["paths"].tolist(), z["feats_flip"]))
    todo = [it for it in items if str(it[0]) not in feats]
    if todo:
        print(f"\nExtracting {args.backbone} features @ {args.img_size}px on {device} "
              f"({len(todo)} crops, + mirrored) ...")
        t0 = time.time()
        f1 = extract(backbone, todo, args.img_size, pad, device, args.batch)
        f2 = extract(backbone, todo, args.img_size, pad, device, args.batch, flip=True)
        feats_f = feats_f if feats else {}
        for (p, _), a, b in zip(todo, f1, f2):
            feats[str(p)], feats_f[str(p)] = a, b
        print(f"  done in {time.time() - t0:.0f} s")
        paths = list(feats)
        np.savez(cache, key=key, paths=np.array(paths, dtype=object),
                 feats=np.stack([feats[p] for p in paths]),
                 feats_flip=np.stack([feats_f[p] for p in paths]))
    else:
        print("\nUsing cached features.")

    Xtr = np.stack([feats[str(p)] for p, _ in train])
    ytr = np.array([c for _, c in train])
    gtr = np.array([video_of(p) for p, _ in train])
    wtr = np.ones(len(train))
    for b in args.boost:
        pre, _, fac = b.partition("=")
        wtr[[i for i, (p, _) in enumerate(train) if p.name.startswith(pre)]] = float(fac or 1)
    if not args.no_flip:
        Xtr = np.concatenate([Xtr, np.stack([feats_f[str(p)] for p, _ in train])])
        ytr, gtr, wtr = np.tile(ytr, 2), np.tile(gtr, 2), np.tile(wtr, 2)
    Xva = np.stack([feats[str(p)] for p, _ in val])
    yva = np.array([c for _, c in val])

    def make(C):
        if args.clf == "linear_svm":
            clf = LinearSVC(C=C, class_weight="balanced", max_iter=20000)
        elif args.clf == "rbf_svm":
            clf = SVC(C=C, kernel="rbf", class_weight="balanced")
        else:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        return make_pipeline(StandardScaler(), clf)

    def fit(model, X, y, w):
        model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
        return model

    # choose C by cross-validation on the training set
    if args.split == "random":            # a crop and its mirror always share a fold
        folds = 5
        gtr = np.tile(np.arange(len(train)), 1 if args.no_flip else 2)
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=args.seed)
        how = "stratified"
    else:                                  # grouped by video: no leakage between folds
        folds = min(5, len(set(gtr)))
        cv = GroupKFold(max(2, folds))
        how = "grouped by video"
    def splits():
        return cv.split(Xtr, ytr, gtr)
    print(f"\nChoosing C for {args.clf} ({folds}-fold CV, {how}):")
    best_c, best_s = None, -1
    for C in args.C:
        if folds >= 2:
            scores = []
            for tr, te in splits():
                if len(set(ytr[tr])) < 2 or len(set(ytr[te])) < 2:
                    continue
                m = fit(make(C), Xtr[tr], ytr[tr], wtr[tr])
                scores.append(balanced_accuracy_score(ytr[te], m.predict(Xtr[te])))
            s = float(np.mean(scores)) if scores else 0.0
        else:
            s = balanced_accuracy_score(yva, fit(make(C), Xtr, ytr, wtr).predict(Xva))
        print(f"  C={C:<6g} balanced accuracy {s:.3f}")
        if s > best_s:
            best_c, best_s = C, s
    print(f"  -> C = {best_c}")

    model = fit(make(best_c), Xtr, ytr, wtr)
    joblib.dump({"pipeline": model, "classes": classes, "backbone": args.backbone,
                 "img_size": args.img_size}, out / "harness_svm.joblib")

    # probabilities: linear models -> one logit z = w.x + b, calibrated (Platt) for SVMs
    exportable = args.clf in ("linear_svm", "logreg")
    scaler, clf = model.steps[0][1], model.steps[-1][1]
    if exportable:
        w_raw = clf.coef_.ravel() / scaler.scale_
        b_raw = float(clf.intercept_[0] - np.sum(clf.coef_.ravel() * scaler.mean_ / scaler.scale_))
        if args.clf == "linear_svm":       # Platt scaling on cross-validated decision values
            dec = np.zeros(len(ytr))
            for tr, te in splits():
                dec[te] = fit(make(best_c), Xtr[tr], ytr[tr], wtr[tr]).decision_function(Xtr[te])
            platt = LogisticRegression().fit(dec.reshape(-1, 1), ytr)
            a, c = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        else:
            a, c = 1.0, 0.0
        w_fold, b_fold = a * w_raw, a * b_raw + c
        p_val = 1 / (1 + np.exp(-(Xva @ w_fold + b_fold)))
        probs = np.stack([1 - p_val, p_val], 1)
    else:
        dec = model.decision_function(Xva)
        probs = np.stack([1 / (1 + np.exp(dec)), 1 / (1 + np.exp(-dec))], 1)  # rough, uncalibrated
    pred = probs.argmax(1)

    # report
    bal = balanced_accuracy_score(yva, pred)
    cm = confusion_matrix(yva, pred, labels=[0, 1])
    print(f"\nVAL: balanced accuracy {bal:.3f}  (accuracy {np.mean(pred == yva):.3f})\n")
    print("  Confusion matrix (rows = true, columns = predicted)")
    print("  " + " " * 12 + "".join(f"{c[:10]:>11s}" for c in classes))
    for i, c in enumerate(classes):
        print(f"  {c:12s}" + "".join(f"{v:11d}" for v in cm[i]))
    thr_table = []
    if "harness" in classes and "no_harness" in classes:
        h, nh = classes.index("harness"), classes.index("no_harness")
        print(f"\n  no_harness predicted as harness (missed violations): {cm[nh, h]}")
        print(f"  harness predicted as no_harness (false alarms):     {cm[h, nh]}")
        print("\n  Threshold on P(no_harness) -> missed violations / false alarms")
        for t in (0.5, 0.6, 0.7, 0.8, 0.9):
            call_no = probs[:, nh] >= t
            missed = int(np.sum((yva == nh) & ~call_no))
            false = int(np.sum((yva == h) & call_no))
            thr_table.append({"threshold": t, "missed_violations": missed, "false_alarms": false})
            print(f"    {t:.1f}   missed {missed:4d}   false alarms {false:4d}")

    with open(out / "val_predictions.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["crop", "true", "predicted", "wrong"] + [f"p_{c}" for c in classes])
        for (p, y), pr, pp in zip(val, pred, probs):
            wr.writerow([str(p), classes[y], classes[pr], int(pr != y)] + [f"{v:.3f}" for v in pp])

    # export the single model
    meta = {"model_type": "dinov2_linear" if exportable else "dinov2_sklearn",
            "backbone": args.backbone, "feature": "cls+patch_mean, l2-normalised",
            "classifier": args.clf, "C": best_c, "classes": classes,
            "img_size": args.img_size, "resize": "letterbox (centred)",
            "pad_color": list(pad), "input": "RGB, values 0-255, NCHW; normalisation is inside "
            "the model (DeepStream: net-scale-factor=1, no offsets, model-color-format=0)",
            "mean": list(MEAN), "std": list(STD), "output": "softmax probabilities in class order",
            "crop_padding_note": "crops were cut with 10% padding per side by extract_person_crops.py",
            "val_balanced_accuracy": round(float(bal), 4), "val_split": args.split,
            "threshold_table": thr_table, "decision": "argmax, or P(no_harness) >= threshold"}
    if exportable:
        hm = HarnessModel(backbone.float().cpu(), w_fold, b_fold).eval()
        x = torch.from_numpy(np.stack([np.asarray(letterbox(Image.open(p).convert("RGB"),
                             args.img_size, pad), dtype=np.float32) for p, _ in val[:4]])
                             ).permute(0, 3, 1, 2)
        with torch.no_grad():
            check = hm(x).numpy()
        diff = float(np.abs(check - probs[:4]).max())
        print(f"\nFolded model vs sklearn on 4 val crops: max difference {diff:.4f}")
        traced = torch.jit.trace(hm, x)
        traced.save(str(out / "harness_dinov2.pt"))
        meta["model_file"] = "harness_dinov2.pt"
        if args.onnx:
            torch.onnx.export(hm, x, str(out / "harness_dinov2.onnx"), input_names=["input"],
                              output_names=["probs"], opset_version=17,
                              dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                              dynamo=False)
            meta["onnx_file"] = "harness_dinov2.onnx"
    else:
        for stale in ("harness_dinov2.pt", "harness_dinov2.onnx"):   # from an earlier linear run
            (out / stale).unlink(missing_ok=True)
        print("\nRBF SVM: saved as harness_svm.joblib only - it can't be folded into one model "
              "and won't run in DeepStream. Use it to compare accuracy.")
    (out / "harness_dinov2_meta.json").write_text(json.dumps(meta, indent=2))
    (out / "labels.txt").write_text(";".join(classes) + "\n")   # DeepStream classifier labels
    print(f"Saved to {out}/: " + ", ".join(sorted(p.name for p in out.iterdir()
                                                  if p.name != "features_cache.npz")))


if __name__ == "__main__":
    main()
