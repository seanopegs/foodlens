"""Test the whole app: a photo goes in, a list of foods with weights comes out.

    python training/evaluate_app.py look --checkpoints checkpoints     # GPU: run the networks on every photo
    python training/evaluate_app.py score                              # CPU: choose the settings and report
    python training/evaluate_app.py robust --checkpoints checkpoints   # GPU: the recogniser on damaged photos

`look` saves what the networks say about the validation and test photos. `score` chooses the settings
of foodlens/pipeline.py on the validation photos only and then measures the test photos. `robust` repeats
the test that E1 to E6 went through in the notebook.

No test photo was used for training or for choosing settings:

* one dish per photo: Food-101, Indonesian dishes from eight Kaggle datasets, WorldCuisines
* several foods: Food Recognition 2022 (a box per item) and UEC-Food256 (a box per dish)
* no food at all: Food-5K
* weighed food: NutritionVerse-Real (phone photos) and Nutrition5k (camera above the plate)
* real meals: SNAPMe, phone photos of people who also kept a food diary
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import io
import json
import os
import pickle
import random
import re
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from foodlens.foods import load_foods                                                   # noqa: E402
from foodlens.pipeline import FoodLens, Seen, Settings, area, overlap                   # noqa: E402
from foodlens.portion import PortionRegressor                                           # noqa: E402
from foodlens.recognizer import FoodRecognizer                                          # noqa: E402
from prepare_photos import ELSEWHERE, FOLDERS, IMAGES, find, fraction, helps_to_choose, outline_box, plain    # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
OUT, TMP = Path(os.environ.get("OUT", "/kaggle/working")), Path("/tmp/app")
INDONESIAN = {"snacks", "indofood25", "indofood13", "indofood5", "soto6", "jajanan6", "padang9", "indofood12"}


@dataclass
class Photo:
    group: str
    split: str                                      # "val" or "test"
    key: str
    open: Callable[[], Image.Image]
    items: list[dict] = field(default_factory=list)     # label (None = not on our list), box in pixels, skip
    grams: float | None = None
    kcal: float | None = None
    day: str | None = None


# --- the photos ---------------------------------------------------------------------------

def read(path) -> Callable[[], Image.Image]:
    return lambda: Image.open(io.BytesIO(path) if isinstance(path, bytes) else path)


def pick(photos: list[Photo], per_label: dict[str, int]) -> list[Photo]:
    """At most so many photos of every food, always the same ones."""
    n, out = collections.Counter(), []
    for p in sorted(photos, key=lambda p: fraction("pick" + p.key)):
        k = p.split, p.items[0]["label"]
        if n[k] < per_label[p.split]:
            n[k] += 1
            out.append(p)
    return out


def indonesian(maps) -> list[Photo]:
    out = []
    for slug, short in FOLDERS.items():
        root = find(slug) if short in INDONESIAN else None
        for d, _, names in os.walk(root) if root else ():
            label = maps[short].get(plain(Path(d).name))
            for n in names if label else ():
                key = f"{short}/{Path(d).name}/{n}"
                u = fraction(key) if short not in ELSEWHERE else 0.15 if helps_to_choose(key) else 0.05
                if Path(n).suffix.lower() in IMAGES and u < 0.20:
                    out.append(Photo("indonesian", "test" if u < 0.10 else "val", key, read(os.path.join(d, n)), [{"label": label}]))
    return pick(out, {"test": 25, "val": 10})


def food101(maps) -> list[Photo]:
    from datasets import Image as Picture, load_dataset
    ds = load_dataset("ethz/food101", cache_dir="/tmp/hf_cache")
    names = ds["train"].features["label"].names
    index = ds["train"].remove_columns(["image"]).add_column("row", list(range(len(ds["train"]))))
    val = index.train_test_split(test_size=0.10, stratify_by_column="label", seed=42)["test"]     # as in E1 to E6
    rows = [("train", "val", r, y) for r, y in zip(val["row"], val["label"])]
    rows += [("validation", "test", r, y) for r, y in enumerate(ds["validation"]["label"])]
    raw = {s: ds[s].cast_column("image", Picture(decode=False)) for s in ds}
    out = [Photo("food101", split, f"food101/{part}/{r}", lambda part=part, r=r: Image.open(io.BytesIO(raw[part][int(r)]["image"]["bytes"])),
                 [{"label": maps["food101"][names[y]]}]) for part, split, r, y in rows]
    return pick(out, {"test": 10, "val": 5})


def world() -> list[Photo]:
    from huggingface_hub import snapshot_download
    p = snapshot_download("worldcuisines/food-kb-v1.1", repo_type="dataset", local_dir=str(TMP / "wc"))
    with tarfile.open(Path(p) / "images.tar.gz") as t:
        t.extractall(TMP / "wc_images", filter="data")
    files = {f.name: f for f in (TMP / "wc_images").rglob("*") if f.suffix.lower() in IMAGES}
    return [Photo("world", "val" if helps_to_choose(r["file"]) else "test", f"wc/{r['file']}", read(files[r["file"]]), [{"label": r["label"]}])
            for r in csv.DictReader(open(HERE / "worldcuisines_map.csv", encoding="utf-8")) if r["file"] in files]


def meals(maps) -> list[Photo]:
    from train_detector import SKIP
    root, out = find("food-recognition-2022-dataset"), []
    for part, split in (("public_training_set_release_2.0", "val"), ("public_validation_set_2.0", "test")):
        a = json.load(open(root / part / "annotations.json", encoding="utf-8", errors="replace"))
        names = {c["id"]: c.get("name_readable") or c["name"] for c in a["categories"]}
        items = collections.defaultdict(list)
        for x in a["annotations"]:
            box, name = outline_box(x), names[x["category_id"]]
            if box:
                items[x["image_id"]].append({"label": maps["foodrec22"].get(plain(name)), "box": box, "skip": bool(SKIP.search(name)), "name": name})
        for i in a["images"]:
            key = f"fr22/{part[7:12]}/{i['id']}"
            if any(x["label"] and not x["skip"] for x in items[i["id"]]) and (split == "test" or fraction(key) < 0.02):
                out.append(Photo("meals", split, key, read(root / part / "images" / i["file_name"]), items[i["id"]]))
    return out


def trays(maps) -> list[Photo]:
    root = next(find("uecfood256").rglob("category.txt")).parent
    items, where = collections.defaultdict(list), {}
    for info in root.glob("*/bb_info.txt"):
        for line in open(info).read().splitlines()[1:]:
            i, *b = line.split()
            items[i].append({"label": maps["uec256"].get(info.parent.name), "box": tuple(map(float, b)), "skip": False, "name": info.parent.name})
            where[i] = info.parent / f"{i}.jpg"
    out = []
    for i in sorted(where, key=lambda i: fraction("pick" + i)):
        u = fraction(f"uec/{i}")
        if u < 0.12 and any(x["label"] for x in items[i]):
            out.append(Photo("trays", "test" if u < 0.10 else "val", f"uec/{i}", read(where[i]), items[i]))
    return [p for p in out if p.split == "val"][:500] + [p for p in out if p.split == "test"][:1000]


def no_food() -> list[Photo]:
    out = []
    for f in sorted(find("food5k-image-dataset").rglob("non_food/*.jpg")):
        u = fraction(f"food5k/non_food/{f.name}")
        if u < 0.20:
            out.append(Photo("no_food", "test" if u < 0.10 else "val", f"food5k/{f.parent.parent.name}/{f.name}", read(f)))
    return out


def phone() -> list[Photo]:
    root = find("nutritionverse-real")
    truth = {str(int(float(r["dish_id"]))): r for r in csv.DictReader(open(next(root.rglob("nutritionverse_dish_metadata3.csv")), encoding="utf-8"))}
    split = {r["file_name"]: r["category"] for r in csv.DictReader(open(next(root.rglob("updated-manual-dataset-splits.csv")), encoding="utf-8"))}
    out = []
    for f in sorted(root.rglob("dish_*.jpg")):
        r = truth.get(re.match(r"dish_(\d+)_", f.name)[1])
        if r and f.name in split and float(r["total_food_weight"] or 0) > 0:
            items = [{"label": None, "name": r[f"food_item_type_{i}"], "grams": float(r[f"food_weight_g_{i}"])} for i in range(1, 8) if r.get(f"food_item_type_{i}")]
            out.append(Photo("phone", "val" if split[f.name] == "Train" else "test", f.name, read(f), items, float(r["total_food_weight"]), float(r["total_calories"])))
    return out


def diary() -> list[Photo]:
    from snapme import meals as real_meals, open_photo
    return [Photo("diary", m.split, m.photo.stem, lambda m=m: open_photo(m), [{"label": None, **f} for f in m.foods], m.grams, m.kcal, m.day)
            for m in real_meals() if m.split != "train"]


def rig() -> list[Photo]:
    from train_portion import get
    truth = {}
    for cafe in (1, 2):
        for line in get(f"metadata/dish_metadata_cafe{cafe}.csv").decode().splitlines():
            c = line.split(",")
            if c[0].startswith("dish_"):
                truth[c[0]] = float(c[2]), float(c[1])      # grams, kcal
    train, test = (set(get(f"dish_ids/splits/rgb_{s}_ids.txt").decode().split()) for s in ("train", "test"))
    above = [d for s in ("train", "test") for d in get(f"dish_ids/splits/depth_{s}_ids.txt").decode().split()]
    split = {d: "test" if d in test else "val" for d in above if d in truth and 10 <= truth[d][0] <= 1200 and (d in test or d in train and fraction(d) < 0.10)}
    with ThreadPoolExecutor(16) as ex:
        raw = dict(zip(split, ex.map(lambda d: get(f"imagery/realsense_overhead/{d}/rgb.png"), split)))
    return [Photo("rig", s, d, read(raw[d]), grams=truth[d][0], kcal=truth[d][1]) for d, s in split.items() if raw[d]]


# --- step 1: run the networks -------------------------------------------------------------

def look(args) -> None:
    maps = collections.defaultdict(dict)
    for r in csv.DictReader(open(HERE / "class_map.csv", encoding="utf-8")):
        maps[r["source"]][plain(r["class"])] = r["label"]
    TMP.mkdir(parents=True, exist_ok=True)
    start = time.time()
    log = lambda *a: print(f"[{(time.time() - start) / 60:5.1f} min]", *a, flush=True)
    photos: list[Photo] = []
    for name, get_photos in (("no_food", no_food), ("diary", diary), ("phone", phone), ("rig", rig), ("trays", lambda: trays(maps)), ("meals", lambda: meals(maps)),
                             ("indonesian", lambda: indonesian(maps)), ("world", world), ("food101", lambda: food101(maps))):
        if args.groups and name not in args.groups:
            continue
        new = get_photos()
        if args.limit:
            new = random.Random(0).sample(new, min(args.limit, len(new)))
        photos += new
        log(name, dict(collections.Counter(p.split for p in new)))

    folder = Path(args.checkpoints)
    lens = FoodLens(folder, args.device, Settings(detect=0.10, most=8))
    portion = {f.stem.removeprefix("portion_"): PortionRegressor(str(f), args.device) for f in sorted(folder.glob("portion_*.pt"))}

    def load(p: Photo):
        try:
            im = ImageOps.exif_transpose(p.open()).convert("RGB")
        except Exception as e:
            return repr(e), None
        size = im.size
        im.thumbnail((1600, 1600))              # the same size as in app.py
        return im, size

    seen, failed, seconds = [], 0, 0.0
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(photos), 32):
            batch = photos[i:i + 32]
            for p, (im, size) in zip(batch, ex.map(load, batch)):
                if size is None:
                    failed += 1
                    continue
                t = time.time()
                s = lens.look(im)
                seconds += time.time() - t
                (w, h), items = size, []
                for x in p.items:
                    b = x.get("box")
                    items.append({**x, "box": b and (b[0] / w, b[1] / h, b[2] / w, b[3] / h)})
                seen.append({"group": p.group, "split": p.split, "key": p.key, "items": items, "grams": p.grams, "kcal": p.kcal, "day": p.day,
                             "boxes": s.boxes, "scores": s.scores, "foods": s.foods.half().numpy(), "nothing": s.nothing.numpy(),
                             "portion": {n: m.predict_grams(im) for n, m in portion.items()}})
            if i % 640 == 0:
                log(len(seen), "photos seen,", failed, "could not be opened")
    with gzip.open(OUT / args.seen, "wb", compresslevel=3) as f:
        pickle.dump({"labels": lens.recognizer.labels, "photos": seen, "ms_per_photo": 1000 * seconds / max(1, len(seen))}, f)
    log("saved", len(seen), "photos;", round(1000 * seconds / max(1, len(seen))), "ms per photo on", lens.recognizer.device)


# --- step 2: rules and scores -------------------------------------------------------------

class Rules(FoodLens):
    """The app without its networks."""

    def __init__(self, labels: list[str], settings: Settings):
        self.settings, self.foods = settings, load_foods()
        self.recognizer = FoodRecognizer.__new__(FoodRecognizer)
        self.recognizer.labels = labels


def close(a: str, b: str, foods) -> bool:
    """Do both foods have about the same calories per 100 g (within 20%)?"""
    x, y = foods[a].per100["kcal"], foods[b].per100["kcal"]
    return abs(x - y) <= 0.2 * max(y, 20)


def one_dish(photos, answers, foods) -> dict:
    """Photos with one dish: is the first name on the list right?"""
    n = collections.Counter()
    for p, items in zip(photos, answers):
        y = p["items"][0]["label"]
        main = max(items, key=lambda it: sum(area(b) for b in it.boxes), default=None)
        n["photos"] += 1
        n["found"] += main is not None
        n["items"] += len(items)
        if main:
            names = [g[0] for g in main.guesses]
            n["top1"] += names[0] == y
            n["top3"] += y in names
            n["any"] += any(g[0] == y for it in items for g in it.guesses)
            n["calories"] += close(names[0], y, foods)
    t = n["photos"]
    return {"photos": t, "top1": n["top1"] / t, "top3": n["top3"] / t, "anywhere": n["any"] / t, "same_calories": n["calories"] / t,
            "nothing_found": 1 - n["found"] / t, "items_per_photo": n["items"] / t}


def iou(a, b) -> float:
    i = overlap(a, b)
    return i / (area(a) + area(b) - i + 1e-9)


def several(photos, answers) -> dict:
    """Photos with several foods: how many of them are on the list, and how much of the list is right?"""
    right = right3 = listed = there = 0
    for p, items in zip(photos, answers):
        truth = {x["label"] for x in p["items"] if x["label"] and not x["skip"]}
        other = [x["box"] for x in p["items"] if not x["label"] or x["skip"]]       # foods that are not on our list, sauces
        there += len(truth)
        names = {it.label for it in items}
        right += len(truth & names)
        right3 += len(truth & {g[0] for it in items for g in it.guesses})
        listed += sum(it.label in truth or not any(iou(b, o) >= 0.4 for b in it.boxes for o in other) for it in items)
    precision, recall = right / max(1, listed), right / max(1, there)
    return {"photos": len(photos), "foods": there, "precision": precision, "recall": recall, "recall_top3": right3 / max(1, there),
            "f1": 2 * precision * recall / max(1e-9, precision + recall)}


def by_day(photos, pk, k) -> dict:
    """Calories of everything that one person ate on one day."""
    days = sorted({p["day"] for p in photos})
    total = lambda v: np.array([sum(a for a, p in zip(v, photos) if p["day"] == d) for d in days])
    return {"days": len(days), "people": len({d.split()[0] for d in days}), **errors(total(pk), total(k))}


def weights(photos, answers, foods) -> dict:
    """Weight and calories of everything on the photo."""
    g, k = np.array([p["grams"] for p in photos]), np.array([p["kcal"] for p in photos])
    pg = np.array([sum(it.grams for it in items) for items in answers], dtype=float)
    pk = np.array([sum(foods[it.label].nutrition(it.grams)["kcal"] for it in items) for items in answers], dtype=float)
    r = {"photos": len(photos), "grams": errors(pg, g), "kcal": errors(pk, k)}
    x, y = 100 * pk / np.maximum(pg, 1), 100 * k / g        # calories per 100 g: was the right kind of food named?
    r["same_calories_per_100_g"] = float((abs(x - y) <= np.maximum(0.2 * y, 10)).mean())
    r["kcal_if_names_were_right"], r["kcal_if_weight_were_right"] = errors(pg * y / 100, k), errors(g * x / 100, k)
    if photos[0].get("day"):
        r["day_kcal"] = by_day(photos, pk, k)
    return r


def errors(p, y) -> dict:
    e = abs(p - y)
    return {"mean": float(y.mean()), "mae": float(e.mean()), "mae_percent": float(e.mean() / y.mean() * 100), "median_error": float(np.median(e)),
            "median_error_percent": float(np.median(e / np.maximum(y, 1)) * 100), "within_30_percent": float((e <= 0.3 * y).mean()),
            "within_100": float((e <= 100).mean()), "bias": float((p - y).mean())}


def score(args) -> None:
    data = pickle.load(gzip.open(OUT / args.seen, "rb"))
    foods, rules = load_foods(), Rules(data["labels"], Settings())
    groups = collections.defaultdict(list)
    for p in data["photos"]:
        p["seen"] = Seen([tuple(b) for b in p["boxes"]], p["scores"], torch.from_numpy(p["foods"]).float(), torch.from_numpy(p["nothing"]), None)
        groups[p["group"], p["split"]].append(p)
    print({f"{g} {s}": len(v) for (g, s), v in sorted(groups.items())})

    def run(settings: Settings, group: str, split: str) -> dict:
        rules.settings = settings
        photos = groups[group, split]
        answers = [rules.decide(p["seen"]) for p in photos]
        if group in ("food101", "indonesian", "world"):
            return one_dish(photos, answers, foods)
        if group in ("meals", "trays"):
            return several(photos, answers)
        if group == "no_food":
            return {"photos": len(photos), "stays_quiet": sum(not a for a in answers) / len(photos)}
        return weights(photos, answers, foods)

    def goodness(settings: Settings) -> tuple[float, dict]:
        r = {g: run(settings, g, "val") for g in ("food101", "indonesian", "world", "meals", "trays", "no_food") if groups.get((g, "val"))}
        main = {g: x.get("top1", x.get("f1", x.get("stays_quiet"))) for g, x in r.items()}
        return sum(main.values()) / len(main), main

    # one setting at a time, twice around
    choices = {"detect": (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50), "one_dish": (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1),
               "inside": (0.5, 0.6, 0.7, 0.8, 0.9), "tiny": (0.002, 0.004, 0.01, 0.02), "nothing": (0.2, 0.35, 0.5, 0.7, 0.9)}
    best, history = Settings(), []
    top, main = goodness(best)
    print("start", round(top, 4), {k: round(v, 3) for k, v in main.items()})
    for _ in range(0 if args.keep else 2):
        for name, values in choices.items():
            for v in values:
                if v != getattr(best, name):
                    s = replace(best, **{name: v})
                    value, main = goodness(s)
                    history.append({"setting": name, "value": v, "score": value, **main})
                    if value > top + 1e-4:
                        top, best = value, s
            print(name, "->", getattr(best, name), round(top, 4), flush=True)

    # Photos with a known weight
    def weigh(settings: Settings) -> dict:
        rules.settings = settings
        return {(g, s): [(p, rules.decide(p["seen"])) for p in groups[g, s]] for g in ("diary", "phone", "rig") for s in ("val", "test") if groups.get((g, s))}

    def error(settings: Settings, model: str, split: str) -> dict:
        rules.settings, out = settings, {}
        for (g, s), pairs in weighed.items():
            if s == split:
                for p, items in pairs:
                    rules.weigh(items, p["portion"].get(model))
                r = weights([p for p, _ in pairs], [items for _, items in pairs], foods)
                out[g] = {u: r[u]["mae_percent"] for u in ("grams", "kcal")}
        return out

    def calories(settings: Settings, model: str) -> tuple[float, dict]:
        """Error of the calories, the number that people read, on phone photos, which is what they upload"""
        r = error(settings, model, "val")
        return sum(r[g]["kcal"] for g in phones) / len(phones), r

    def sizes_of(settings: Settings, models: list[str]) -> list[dict]:
        """How far may the weight model move the usual serving?"""
        out = []
        for model in models:
            for portion in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
                for scale in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0) if portion else (1.0,):
                    for drinks in (False, True):
                        mean, r = calories(replace(settings, portion=portion, scale=scale, drinks=drinks), model)
                        out.append({"model": model, "portion": portion, "scale": scale, "drinks": drinks, **r, "mean": mean})
        return out

    weighed = weigh(best)
    phones = [g for g in ("diary", "phone") if (g, "val") in weighed]
    models = [args.portion] if args.portion else sorted({m for p in data["photos"] for m in p["portion"]} - {"e8"})
    change = lambda r: replace(best, **{k: r[k] for k in ("portion", "scale", "drinks")})
    least = lambda rows: min(rows, key=lambda r: r["mean"])
    rule, by_model, sizes = {"model": args.portion or "e8"}, {}, []
    if phones and not args.keep:
        rule = least(sizes_of(best, models))
        best = change(rule)
        # Many detector scores give equally good names (within 0.2 points). Of these, take the one with the best calories
        for v in choices["detect"]:
            s = replace(best, detect=v)
            if goodness(s)[0] >= top - 0.002:
                weighed = weigh(s)
                sizes.append((calories(s, rule["model"])[0], v))
        print("detector score:", [(v, round(e, 1)) for e, v in sizes], flush=True)
        best = replace(best, detect=min(sizes)[1])
        weighed, top = weigh(best), goodness(best)[0]
        sizes = sizes_of(best, models)
        firsts = {m: least(r for r in sizes if r["model"] == m) for m in models}
        by_model = {m: {"rule": r, "test": error(change(r), m, "test")} for m, r in firsts.items()}
        rule = least(firsts.values())
        best = change(rule)
        print("weight rule:", rule, flush=True)
    for p in data["photos"]:
        p["seen"].grams = p["portion"].get(rule["model"])
    rules_of_size = {"usual serving": replace(best, portion=0.0), "portion model": replace(best, portion=1.0, scale=1.0), "both": best}

    def always_the_same(group: str) -> dict:
        """Every photo gets the median of the validation photos."""
        val, test = ({u: np.array([p[u] for p in groups[group, s]], dtype=float) for u in ("grams", "kcal")} for s in ("val", "test"))
        guess = {u: np.full(len(test[u]), np.median(val[u])) for u in test}
        photos = groups[group, "test"]
        day = {"day_kcal": by_day(photos, guess["kcal"], test["kcal"])["mae_percent"]} if photos[0].get("day") else {}
        return {**{u: errors(guess[u], test[u])["mae_percent"] for u in test}, **day}

    report = {"settings": asdict(best), "portion_model": rule["model"], "validation_score": top, "search": history, "size_search": sizes, "size_models": by_model,
              "size_rules": {"always the same": {g: always_the_same(g) for g in ("diary", "phone", "rig") if (g, "test") in weighed},
                             **{n: error(s, rule["model"], "test") for n, s in rules_of_size.items()}}, "ms_per_photo": data["ms_per_photo"], "test": {}, "validation": {}}
    for (g, s), photos in sorted(groups.items()):
        report["test" if s == "test" else "validation"][g] = run(best, g, s)
    json.dump(report, open(OUT / args.report, "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("search")}, indent=1))

    rules.settings = best
    with open(OUT / Path(args.report).with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "photo", "truth", "answer", "sure", "second", "third", "all", "true_grams", "grams", "true_kcal", "kcal"])
        for (g, s), photos in sorted(groups.items()):
            for p in photos if s == "test" else ():
                items = rules.decide(p["seen"])
                main = max(items, key=lambda it: sum(area(b) for b in it.boxes), default=None)
                names = [x[0] for x in main.guesses] if main else ["", "", ""]
                w.writerow([g, p["key"], "|".join(x["label"] or x.get("name", "?") for x in p["items"]), names[0], round(main.guesses[0][1], 3) if main else "", *names[1:3],
                            "|".join(it.label for it in items), p["grams"], sum(it.grams for it in items), p["kcal"],
                            round(sum(foods[it.label].nutrition(it.grams)["kcal"] for it in items))])


# --- the recogniser on damaged photos -----------------------------------------------------

def robust(args) -> None:
    """The same 5,050 Food-101 photos with the same damage as in the notebook, so that E7 can be compared with E1 to E6."""
    from datasets import load_dataset
    from foodlens.engine import measure_inference_ms
    from foodlens.robustness import HFSamples, accuracy_by_condition
    rec, photos = FoodRecognizer(args.checkpoints, device=args.device), load_dataset("ethz/food101", split="validation")
    label = {plain(r["class"]): r["label"] for r in csv.DictReader(open(HERE / "class_map.csv", encoding="utf-8")) if r["source"] == "food101"}
    dishes = [rec.labels.index(label[plain(n)]) for n in photos.features["label"].names]
    order = dishes + sorted(set(range(len(rec.foods))) - set(dishes))
    models = {"chooses from the 101 dishes": lambda x: rec.scores(x)[:, dishes], "chooses from all foods": lambda x: rec.scores(x)[:, order]}
    result = accuracy_by_condition(models, HFSamples(photos, args.limit or 50), rec._tensor, rec.device)
    cost = {"parameters (M)": (sum(p.numel() for p in rec.vit.parameters()) + rec.foods.numel()) / 1e6,
            "size on disk (MB)": sum(f.stat().st_size for f in Path(args.checkpoints).glob("recognizer_*.pt")) / 2**20,
            "GPU time per photo (ms)": measure_inference_ms(rec.vit, rec.device, rec.size)}
    cost["CPU time per photo (ms)"] = measure_inference_ms(rec.vit.cpu(), torch.device("cpu"), rec.size)
    json.dump({"accuracy": result, "cost": cost}, open(OUT / args.report.replace("app_metrics", "robustness_e7"), "w"), indent=1)
    print(json.dumps({"accuracy": result, "cost": cost}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("look", "score", "robust"))
    ap.add_argument("--checkpoints", default=str(HERE.parent / "checkpoints"))
    ap.add_argument("--device")
    ap.add_argument("--groups", nargs="*")
    ap.add_argument("--limit", type=int, help="photos per group (robust: per dish), for a quick test")
    ap.add_argument("--seen", default="app_seen.pkl.gz")
    ap.add_argument("--report", default="app_metrics.json")
    ap.add_argument("--portion", help="use this weight model (e8a to e8d), do not compare them")
    ap.add_argument("--keep", action="store_true", help="use the settings of the app, do not search")
    args = ap.parse_args()
    {"look": look, "score": score, "robust": robust}[args.step](args)


if __name__ == "__main__":
    main()
