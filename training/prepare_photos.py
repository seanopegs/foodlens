"""Collect every photo source into one compact training set for the food recogniser (E7).

Runs as a Kaggle CPU notebook, so no GPU time is spent on it. Each photo is cropped to the
food when the source has boxes, resized to a shorter side of 256 px and packed into one
binary file per worker. `index.csv` holds the label, the source and the split of every photo.

* Food-101 keeps exactly the split that experiments E1 to E6 use.
* The other sources are split 80/10/10 by a hash of the photo itself.
* Photos that appear twice (same 64-bit difference hash) are kept once. Test photos win, so
  nothing in a test set can also be in the training set.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
SIDE, QUALITY = 256, 88
CAP = 900            # photos per label and web source, keeps common dishes from dominating
MIN_CROP = 56        # smaller boxes are too blurry to learn from
OUT, TMP, INPUT = Path("/kaggle/working"), Path("/tmp/photos"), Path("/kaggle/input")
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif"}
FOLDERS = {  # Kaggle dataset -> short source name; the folder name is the class
    "indonesian-traditional-snacks-image-dataset": "snacks", "indonesian-food-image": "indofood25",
    "dataset-food-classification": "indofood13", "indonesian-food": "indofood5", "soto-dataset-v2": "soto6",
    "jajanan-tradisional-jawa-tengah": "jajanan6", "padangfood": "padang9", "folder-makanan-indonesia": "indofood12",
    "fruits262": "fruits262", "indian-food-images-dataset": "indian", "food-image-classification-dataset": "indian",
    "vietnamese-foods": "vietnam30",
    "food5k-image-dataset": "food5k",       # only its photos without food are used
}
plain = lambda s: re.sub(r"[^\x00-\x7f]+", "?", s).strip()
fraction = lambda key: int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
# Photos of these collections are never trained on. They show how well a model works on photos from elsewhere:
# one half of them helps to choose settings, the other half is only for testing
ELSEWHERE = ("indofood25", "worldcuisines")
helps_to_choose = lambda key: fraction("half" + key.rsplit("/", 1)[-1]) < 0.5


def find(slug: str) -> Path | None:
    return next((p for p in [INPUT / slug, *INPUT.glob(f"datasets/*/{slug}"), *INPUT.glob(f"*/{slug}")] if p.exists()), None)


def outline_box(annotation: dict):
    """Left, top, right, bottom of a Food Recognition 2022 item, taken from the outline around it.

    The "bbox" field of that dataset must not be used: it agrees with the outline for only one of
    the 1,830 items in the validation photos.
    """
    points = [np.asarray(p, float).reshape(-1, 2) for p in annotation["segmentation"] if len(p) >= 6]
    if not points:
        return None
    points = np.concatenate(points)
    return (*points.min(0).tolist(), *points.max(0).tolist())


def pack(raw, box=None):
    """bytes or path -> (jpeg bytes, 64-bit difference hash) of the resized photo."""
    im = Image.open(io.BytesIO(raw) if isinstance(raw, bytes) else raw)
    if box is None:
        im.draft("RGB", (SIDE * 2, SIDE * 2))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if box is not None:
        x0, y0, x1, y1 = box
        px, py = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
        im = im.crop((max(0, int(x0 - px)), max(0, int(y0 - py)), min(im.width, int(x1 + px)), min(im.height, int(y1 + py))))
    if min(im.size) < 32 or max(im.size) / min(im.size) > 6:
        return None
    s = SIDE / min(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    h = int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).ravel()), 2)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=QUALITY)
    return buf.getvalue(), h


def work(job):
    """One job: a parquet shard or a list of files. Writes its own .bin part and returns index rows."""
    name, kind, items = job
    rows, offset = [], 0
    with open(OUT / f"{name}.bin", "wb") as f:
        def add(raw, label, source, cls, split, key, box=None):
            nonlocal offset
            try:
                r = pack(raw, box)
            except Exception:
                return
            if r is None:
                return
            if split is None:
                u = fraction(key)
                split = "test" if u < 0.10 else "val" if u < 0.20 else "train"
            f.write(r[0])
            rows.append([name, offset, len(r[0]), label, source, cls, split, f"{r[1]:016x}", key])
            offset += len(r[0])

        if kind == "files":
            for path, label, source, cls, split, key, box in items:
                add(path, label, source, cls, split, key, box)
        else:
            import pyarrow.parquet as pq
            path, image_col, label_col, lookup, keep, source, split_of = items
            i = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=[image_col, label_col]):
                labels = batch.column(label_col).to_pylist()
                images = batch.column(image_col)
                for j, c in enumerate(labels):
                    key = f"{Path(path).name}:{i}"
                    i += 1
                    hit = lookup.get(c)
                    if hit and fraction("keep" + key) < keep.get(hit[0], 1.0):
                        split = split_of.get(key) if isinstance(split_of, dict) else split_of
                        add(images[j].as_py()["bytes"], hit[0], source, hit[1], split, key)
            if str(path).startswith("/tmp"):
                os.remove(path)
    return rows


def chunks(seq, n):
    return [seq[i::n] for i in range(n) if seq[i::n]]


def main(hub: bool = True) -> None:
    """Pack the datasets attached to the notebook, and with hub=True also those from Hugging Face."""
    start = time.time()
    log = lambda *a: print(f"[{(time.time() - start) / 60:5.1f} min]", *a, flush=True)
    print("free disk (GB):", {str(p): round(shutil.disk_usage(p).free / 1e9) for p in (TMP.parent, OUT)}, "cpus", os.cpu_count())
    maps = collections.defaultdict(dict)
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
    class_map = next(p for p in [here / "class_map.csv", *INPUT.rglob("class_map.csv"), Path("/tmp/repo/training/class_map.csv")] if p.exists())
    for r in csv.DictReader(open(class_map, encoding="utf-8")):
        maps[r["source"]][plain(r["class"])] = r["label"]
    TMP.mkdir(parents=True, exist_ok=True)
    jobs = []

    # 1. folders of web photos
    for slug, short in FOLDERS.items():
        files, root = [], find(slug)
        if root is None:
            continue
        for d, _, names in os.walk(root):
            label = maps[short].get(plain(Path(d).name))
            if label:
                files += [(os.path.join(d, n), label, short, Path(d).name, None, f"{short}/{Path(d).name}/{n}", None)
                          for n in names if Path(n).suffix.lower() in IMAGES]
        total = collections.Counter(f[1] for f in files)
        files = [f for f in files if fraction("keep" + f[5]) < 1500 / total[f[1]]]
        jobs += [(f"{short}_{slug[:4]}_{i}", "files", c) for i, c in enumerate(chunks(files, 2))]
        log(slug, len(files), "photos,", len(total), "labels; classes without a match:", sorted(set(maps[short]) - {f[3] for f in files})[:12])

    jobs += dish_boxes(maps, log) + item_boxes(maps, log)
    if hub:
        jobs += hub_sets(maps, log)
    finish(jobs, log)


def dish_boxes(maps, log) -> list:
    """2. UEC-Food256: photos with a box per dish."""
    if find("uecfood256") is None:
        return []
    root, files = next(find("uecfood256").rglob("category.txt")).parent, []
    for c, label in maps["uec256"].items():
        for line in open(root / c / "bb_info.txt").read().splitlines()[1:]:
            i, x0, y0, x1, y1 = line.split()
            box = tuple(map(int, (x0, y0, x1, y1)))
            if min(box[2] - box[0], box[3] - box[1]) >= MIN_CROP:
                files.append((str(root / c / f"{i}.jpg"), label, "uec256", c, None, f"uec/{i}", box))
    log("uec256", len(files), "crops")
    return [(f"uec_{i}", "files", c) for i, c in enumerate(chunks(files, 4))]


def item_boxes(maps, log) -> list:
    """3. Food Recognition 2022: phone photos of real meals with an outline around every item.

    The official validation photos are the test set.
    """
    root, jobs = find("food-recognition-2022-dataset"), []
    if root is None:
        return []
    for part, split in (("public_training_set_release_2.0", None), ("public_validation_set_2.0", "test")):
        a = json.load(open(root / part / "annotations.json", encoding="utf-8", errors="replace"))
        names = {c["id"]: plain(c.get("name_readable") or c["name"]) for c in a["categories"]}
        photo = {i["id"]: i["file_name"] for i in a["images"]}
        files = []
        for x in a["annotations"]:
            label = maps["foodrec22"].get(names[x["category_id"]])
            box = outline_box(x) if label else None
            if box and min(box[2] - box[0], box[3] - box[1]) >= MIN_CROP:
                key = f"fr22/{part[7:12]}/{x['image_id']}"
                s = split or ("val" if fraction(key) < 0.05 else "train")
                files.append((str(root / part / "images" / photo[x["image_id"]]), label, "foodrec22", names[x["category_id"]], s, key, box))
        jobs += [(f"fr22_{part[7:10]}_{i}", "files", c) for i, c in enumerate(chunks(files, 6))]
        log("foodrec22", part, len(files), "crops; categories without a match:", sorted(set(maps["foodrec22"]) - set(names.values()))[:9])
    return jobs


def hub_sets(maps, log) -> list:
    """Food-101, Malaysian dishes, ISIA Food-500 and WorldCuisines from Hugging Face."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq

    jobs = []
    # 4. Food-101 with the split of E1 to E6
    ds = load_dataset("ethz/food101", cache_dir="/tmp/hf_cache")
    names = ds["train"].features["label"].names
    idx = ds["train"].remove_columns(["image"]).add_column("row", list(range(len(ds["train"]))))
    val_rows = set(idx.train_test_split(test_size=0.10, stratify_by_column="label", seed=42)["test"]["row"])
    del ds, idx
    shutil.rmtree("/tmp/hf_cache", ignore_errors=True)
    p = snapshot_download("ethz/food101", repo_type="dataset", local_dir=str(TMP / "food101"), allow_patterns="*.parquet")
    lookup = {i: (maps["food101"][n], n) for i, n in enumerate(names)}
    row = 0
    for f in sorted(Path(p).rglob("train-*.parquet")):
        n = pq.ParquetFile(f).metadata.num_rows
        split_of = {f"{f.name}:{i}": "val" if row + i in val_rows else "train" for i in range(n)}
        row += n
        jobs.append((f"food101_{f.stem[:11]}", "parquet", (str(f), "image", "label", lookup, {}, "food101", split_of)))
    for f in sorted(Path(p).rglob("validation-*.parquet")):
        jobs.append((f"food101_{f.stem[:16]}", "parquet", (str(f), "image", "label", lookup, {}, "food101", "test")))
    log("food101", row, "training rows,", len(val_rows), "of them for validation")

    # 5. Malaysian dishes
    p = snapshot_download("lowyisan/malaysian_food_images", repo_type="dataset", local_dir=str(TMP / "malaysia"), allow_patterns="*.parquet")
    classes = ["fish_and_chips", "fried_noodles", "fried_rice", "hamburger", "kaya_toast", "laksa", "mixed_rice", "nasi_lemak", "popiah", "roti_canai", "satay"]
    lookup = {i: (maps["malaysia11"][c], c) for i, c in enumerate(classes) if c in maps["malaysia11"]}
    for f in sorted(Path(p).rglob("*.parquet")):
        jobs.append((f"malaysia_{f.stem[:11]}", "parquet", (str(f), "image", "label", lookup, {}, "malaysia11", None)))

    # 6. ISIA Food-500. Only some rows carry the class name, so number -> name is learned from those.
    repo, local = "advancedcv/isiafoodcap_all", str(TMP / "isia")
    p = snapshot_download(repo, repo_type="dataset", local_dir=local, allow_patterns="*.parquet", max_workers=8)
    shards = sorted(Path(p).rglob("*.parquet"))
    log("ISIA downloaded,", len(shards), "shards, free disk", round(shutil.disk_usage("/tmp").free / 1e9), "GB")
    seen, size = collections.defaultdict(collections.Counter), collections.Counter()

    def scan(f):
        t = pq.read_table(f, columns=["category", "cat"]).to_pydict()
        return f.name.split("-")[0], collections.Counter(zip(t["category"], t["cat"]))
    with ThreadPoolExecutor(4) as ex:
        for part, c in ex.map(scan, shards):
            for (number, name), n in c.items():
                size[part, number] += n
                if name:
                    seen[part, number][name] += n
    lookups, per_label = collections.defaultdict(dict), collections.Counter()
    for (part, number), c in seen.items():
        name = c.most_common(1)[0][0]
        if plain(name) in maps["isia500"]:
            lookups[part][number] = (maps["isia500"][plain(name)], name)
            per_label[maps["isia500"][plain(name)]] += size[part, number]
    mixed = [k for k, c in seen.items() if len(c) > 1]
    log("ISIA numbers with a name:", len(seen), "of", len(size), "| numbers with more than one name:", len(mixed), "| labels:", len(per_label), "| photos:", sum(per_label.values()))
    json.dump({f"{a}:{b}": c.most_common(3) + [size[a, b]] for (a, b), c in seen.items()}, open(OUT / "isia_names.json", "w"))
    keep = {l: CAP / n for l, n in per_label.items()}
    for f in shards:
        jobs.append((f"isia_{f.stem[:11]}", "parquet", (str(f), "image", "category", lookups[f.name.split("-")[0]], keep, "isia500", None)))

    # 7. WorldCuisines: only for testing, because it covers dishes that have no training photos
    try:
        p = snapshot_download("worldcuisines/food-kb-v1.1", repo_type="dataset", local_dir=str(TMP / "wc"))
        with tarfile.open(Path(p) / "images.tar.gz") as t:
            t.extractall(TMP / "wc_images", filter="data")
        shutil.copy(Path(p) / "worldcuisines.csv", OUT / "worldcuisines.csv")
        with open(OUT / "worldcuisines_files.txt", "w") as f:
            files = sorted(str(q.relative_to(TMP / "wc_images")) for q in (TMP / "wc_images").rglob("*") if q.suffix.lower() in IMAGES)
            f.write("\n".join(files))
        jobs.append(("worldcuisines", "files", [(str(TMP / "wc_images" / q), "", "worldcuisines", Path(q).stem, "test", "wc/" + q, None) for q in files]))
        log("worldcuisines", len(files), "photos")
    except Exception as e:
        log("worldcuisines skipped:", repr(e)[:200])
    return jobs


def finish(jobs, log) -> None:
    """Pack all photos in parallel, drop copies and write the index."""
    rows = []
    with Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(work, jobs)):
            rows += r
            if i % 10 == 9:
                log(f"{i + 1}/{len(jobs)} parts, {len(rows)} photos, {sum(x[2] for x in rows) / 1e9:.1f} GB")

    # keep one copy of every photo: Food-101 test first, then other test photos, then val, then train
    order = {"test": 0, "val": 1, "train": 2}
    rows.sort(key=lambda r: (order[r[6]], r[4] != "food101", r[0], r[1]))
    seen_hash, kept, dropped = {}, [], collections.Counter()
    for r in rows:
        first = seen_hash.get(r[7])
        # boxes of one photo are different crops, and Food-101 must stay complete for E1 to E6
        if first is not None and r[4] not in ("foodrec22", "worldcuisines") and not (r[4] == "food101" and r[6] != "train"):
            dropped[f"{r[4]} {r[6]} (copy in {first})"] += 1
            continue
        seen_hash.setdefault(r[7], f"{r[4]} {r[6]}")
        kept.append(r)
    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("part,offset,size,label,source,class,split,dhash,key".split(","))
        w.writerows(kept)
    log("photos kept", len(kept), "| duplicates removed", sum(dropped.values()), dropped.most_common(14))
    print("per source and split:", sorted(collections.Counter((r[4], r[6]) for r in kept).items()))
    per = collections.Counter(r[3] for r in kept if r[6] == "train")
    print(len(per), "labels with training photos; fewest:", per.most_common()[-25:])
    log("done", sorted((p.name, round(p.stat().st_size / 1e6)) for p in OUT.glob("*.bin"))[:5])


if __name__ == "__main__":
    main(hub="--no-hub" not in sys.argv)
