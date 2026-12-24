"""Train the food detector: a YOLO11n that finds every food or drink item in a photo.

The detector only answers "where"; what the food is comes from the recogniser. All classes are
therefore merged into one. Training data:

* Food Recognition 2022: phone photos of real meals, one box per item (sauces, herbs and seeds
  are left out, a user does not want a separate card for parsley)
* UEC-Food256: Asian dishes, one box per dish
* Food-5K: photos without any food, so the detector learns to stay quiet

Test data: the official validation photos of Food Recognition 2022 and 10% of UEC-Food256.
The COCO-pretrained YOLOv8n that the first version of the app used is measured on the same photos.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFile

from prepare_photos import outline_box

ImageFile.LOAD_TRUNCATED_IMAGES = True
INPUT, OUT, DATA = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/detector")
SKIP = re.compile(
    r"sauce|dressing|ketchup|mustard|mayonnaise|vinegar|^oil|basil|parsley|chives|garlic|capers|coriander|bouquet|"
    r"seeds|linseed|chia|sesame|croutons|breadcrumbs|pine nuts|^dips|coulis|^cream$|sour cream|thickened cream|"
    r"ice cubes|sugar, glazing|cocoa powder|sprouts$|^shoots|scallion|glucose drink", re.I)
# COCO classes that are food or hold food, for the baseline
COCO_FOOD = {39, 40, 41, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}
fraction = lambda key: int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def find(slug: str) -> Path:
    return next(p for p in [INPUT / slug, *INPUT.glob(f"datasets/*/{slug}"), *INPUT.glob(f"*/{slug}")] if p.exists())


def write(job):
    """Save one photo (longer side at most 640 px) and its label file."""
    src, boxes, split, name = job
    try:
        im = Image.open(src)
        im.draft("RGB", (1280, 1280))
        full = Image.open(src).size
        im = im.convert("RGB")
        w, h = full
        im.thumbnail((640, 640), Image.BICUBIC)
        lines = []
        for x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 < 0.02 * w or y1 - y0 < 0.02 * h:
                continue
            lines.append(f"0 {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}")
        if boxes and not lines:
            return None
        im.save(DATA / "images" / split / f"{name}.jpg", quality=90)
        (DATA / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        return split
    except Exception:
        return None


def prepare(limit: int | None) -> None:
    jobs = []
    root = find("food-recognition-2022-dataset")
    for part, split in (("public_training_set_release_2.0", "train"), ("public_validation_set_2.0", "test_meals")):
        a = json.load(open(root / part / "annotations.json", encoding="utf-8", errors="replace"))
        names = {c["id"]: c.get("name_readable") or c["name"] for c in a["categories"]}
        boxes = collections.defaultdict(list)
        for x in a["annotations"]:
            box = None if SKIP.search(names[x["category_id"]]) else outline_box(x)
            if box:
                boxes[x["image_id"]].append(box)
        for i in a["images"]:
            if boxes[i["id"]]:
                s = "val" if split == "train" and fraction(f"fr22/{part[7:12]}/{i['id']}") < 0.02 else split
                jobs.append((str(root / part / "images" / i["file_name"]), boxes[i["id"]], s, f"fr22_{part[7:10]}_{i['id']}"))
    root = next(find("uecfood256").rglob("category.txt")).parent
    boxes, where = collections.defaultdict(list), {}
    for info in root.glob("*/bb_info.txt"):
        for line in open(info).read().splitlines()[1:]:
            i, *b = line.split()
            b = tuple(map(int, b))
            if b not in boxes[i]:
                boxes[i].append(b)
            where[i] = info.parent / f"{i}.jpg"
    for i, b in boxes.items():
        u = fraction(f"uec/{i}")
        jobs.append((str(where[i]), b, "test_dishes" if u < 0.10 else "val" if u < 0.12 else "train", f"uec_{i}"))
    for f in find("food5k-image-dataset").rglob("non_food/*.jpg"):       # same split as in prepare_photos.py
        if fraction(f"food5k/non_food/{f.name}") >= 0.20:
            jobs.append((str(f), [], "train", f"none_{f.parent.parent.name}_{f.stem}"))
    if limit:
        random.Random(0).shuffle(jobs)
        jobs = jobs[:limit]
    for kind in ("images", "labels"):
        for s in ("train", "val", "test_meals", "test_dishes"):
            (DATA / kind / s).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        done = collections.Counter(ex.map(write, jobs, chunksize=64))
    print("photos per split:", dict(done), flush=True)
    for name, test in (("data", "test_meals"), ("dishes", "test_dishes")):
        (DATA / f"{name}.yaml").write_text(f"path: {DATA}\ntrain: images/train\nval: images/val\ntest: images/{test}\nnames:\n  0: food\n")


def iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(model, split: str, conf: float, classes=None, keep_examples: int = 0):
    """Precision, recall and F1 at IoU 0.5 for one confidence threshold, ignoring classes."""
    tp = fp = fn = 0
    examples = []
    files = sorted((DATA / "images" / split).glob("*.jpg"))
    for start in range(0, len(files), 32):
        batch = files[start:start + 32]
        for f, r in zip(batch, model.predict([str(x) for x in batch], conf=conf, iou=0.6, classes=classes, agnostic_nms=True, verbose=False)):
            h, w = r.orig_shape
            t = np.array([list(map(float, l.split()[1:])) for l in (DATA / "labels" / split / f"{f.stem}.txt").read_text().splitlines()])
            t = np.stack([(t[:, 0] - t[:, 2] / 2) * w, (t[:, 1] - t[:, 3] / 2) * h, (t[:, 0] + t[:, 2] / 2) * w, (t[:, 1] + t[:, 3] / 2) * h], 1)
            p = r.boxes.xyxy.cpu().numpy()
            used = set()
            if len(p):
                m = iou(p, t)
                for i in np.argsort(-r.boxes.conf.cpu().numpy()):
                    j = next((j for j in np.argsort(-m[i]) if m[i][j] >= 0.5 and j not in used), None)
                    if j is None:
                        fp += 1
                    else:
                        used.add(j)
                        tp += 1
            fn += len(t) - len(used)
            if len(examples) < keep_examples and len(t) >= 3:
                examples.append((f, t, p))
    pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"conf": conf, "precision": pr, "recall": rc, "f1": 2 * pr * rc / max(1e-9, pr + rc), "items": tp + fn}, examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3.2, help="training time, the number of epochs follows from it")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from ultralytics import YOLO

    prepare(a.limit)
    model = YOLO("yolo11n.pt")
    model.train(data=str(DATA / "data.yaml"), time=a.hours, imgsz=640, batch=48, device=a.device, workers=a.workers,
                seed=42, close_mosaic=4, degrees=8, flipud=0.1, single_cls=True, project="/tmp/yolo", name="food", exist_ok=True, plots=True, verbose=False)
    best = Path("/tmp/yolo/food/weights/best.pt")
    shutil.copy(best, OUT / "detector.pt")
    for f in ("results.csv", "results.png", "BoxPR_curve.png"):
        if (Path("/tmp/yolo/food") / f).exists():
            shutil.copy(Path("/tmp/yolo/food") / f, OUT / f"detector_{f}")
    model = YOLO(best)
    report = {"model": "YOLO11n, one class", "photos": {s: len(list((DATA / "images" / s).glob("*.jpg"))) for s in ("train", "val", "test_meals", "test_dishes")}}
    for name, y in (("test_meals", "data"), ("test_dishes", "dishes")):
        m = model.val(data=str(DATA / f"{y}.yaml"), split="test", imgsz=640, device=a.device, plots=False, verbose=False)
        report[f"{name}_mAP50"], report[f"{name}_mAP50_95"] = float(m.box.map50), float(m.box.map)
    # the threshold is chosen on validation photos only
    sweep = [match(model, "val", c)[0] for c in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)]
    conf = max(sweep, key=lambda r: r["f1"])["conf"]
    report.update(threshold_sweep=sweep, conf=conf)
    base = YOLO("yolov8n.pt")
    for name in ("test_meals", "test_dishes"):
        report[name], shown = match(model, name, conf, keep_examples=12)
        report[f"{name}_coco_baseline"], old = match(base, name, 0.35, classes=sorted(COCO_FOOD), keep_examples=12)
        im = Image.new("RGB", (4 * 330, 3 * 330), "white")
        for k, ((f, t, p), (_, _, q)) in enumerate(zip(shown, old)):
            x = Image.open(f).convert("RGB")
            d = ImageDraw.Draw(x)
            for b in t:
                d.rectangle(list(b), outline="white", width=2)
            for b in q:
                d.rectangle(list(b), outline=(66, 133, 244), width=3)
            for b in p:
                d.rectangle(list(b), outline=(230, 60, 40), width=4)
            x.thumbnail((324, 324))
            im.paste(x, (330 * (k % 4), 330 * (k // 4)))
        im.save(OUT / f"detector_{name}.jpg", quality=88)
    json.dump(report, open(OUT / "detector_metrics.json", "w"), indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
