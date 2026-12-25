"""E8: estimate the weight of the food from one photo.

EfficientNet-B0 that starts from the Food-101 weights of experiment E4 and ends in a single
output, the weight in grams. Four versions are compared:

        photos for training                       light changes    strong changes
        Nutrition5k                               E8a              E8b
        Nutrition5k and phone photos (SNAPMe)     E8c              E8d

* Nutrition5k (Google Research, CC BY 4.0): 5,006 cafeteria dishes that were weighed and filmed by a
  fixed rig, from above and from four sides.
* SNAPMe (USDA, CC BY-SA 4.0): phone photos of real meals with the amounts from a food diary, see
  snapme.py. Nobody is in more than one of the training, validation and test parts.
* Strong changes: zoom, rotation, perspective and colour, so the network has to use the plate and the
  kind of food instead of the size in pixels.

Tests: the official Nutrition5k test dishes, the SNAPMe test people, and NutritionVerse-Real, 889 phone
photos of 225 other plates with weighed food. No training photo comes from the last set: its plates are
put together from 45 food items that always weigh the same, so a network would learn them by heart.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision import models

GCS = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/"
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
H, W, CROP = 256, 320, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FRAMES = 6  # side photos per dish
RUNS = {"E8a": (False, False), "E8b": (True, False), "E8c": (False, True), "E8d": (True, True)}     # strong changes, phone photos
sys.path.insert(0, str(Path(__file__).resolve().parent))
fraction = lambda key: int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def get(path: str) -> bytes:
    for attempt in range(4):
        try:
            return urllib.request.urlopen(GCS + path, timeout=60).read()
        except Exception:
            time.sleep(1 + attempt)
    return b""


def fit(raw) -> np.ndarray | None:
    """Shorter side 256, centre cut to 256 x 320 (portrait photos are turned, square ones get a wider border)."""
    try:
        if not isinstance(raw, Image.Image):
            raw = Image.open(io.BytesIO(raw) if isinstance(raw, bytes) else raw)
            raw.draft("RGB", (2 * W, 2 * H))
        im = ImageOps.exif_transpose(raw).convert("RGB")
        if im.height > im.width:
            im = im.rotate(90, expand=True)
        if im.width >= 1.25 * im.height:
            return np.asarray(ImageOps.fit(im, (W, H), Image.BICUBIC), dtype=np.uint8)
        im = np.asarray(im.resize((round(im.width * H / im.height), H), Image.BICUBIC), dtype=np.uint8)
        left = (W - im.shape[1]) // 2
        return np.pad(im, ((0, 0), (left, W - im.shape[1] - left), (0, 0)), mode="edge")
    except Exception:
        return None


def stack(arrays, grams, names):
    k = [i for i, x in enumerate(arrays) if x is not None]
    return torch.from_numpy(np.stack([arrays[i] for i in k])).permute(0, 3, 1, 2), torch.tensor([grams[i] for i in k]), [names[i] for i in k]


def load_nutrition5k() -> dict:
    mass = {}
    for cafe in (1, 2):
        for line in get(f"metadata/dish_metadata_cafe{cafe}.csv").decode().splitlines():
            c = line.split(",")
            if c[0].startswith("dish_"):
                mass[c[0]] = float(c[2])  # dish_id, calories, mass, fat, carbs, protein
    train_ids = set(get("dish_ids/splits/rgb_train_ids.txt").decode().split())
    test_ids = set(get("dish_ids/splits/rgb_test_ids.txt").decode().split())
    train_ids -= test_ids
    ok = lambda d: d in mass and 10 <= mass[d] <= 1200
    split = {d: "test" if d in test_ids else "val" if fraction(d) < 0.10 else "train" for d in train_ids | test_ids if ok(d)}
    print("dishes", {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")}, "median grams", np.median([mass[d] for d in split if split[d] == "train"]))

    items = [(d, "top", f"imagery/realsense_overhead/{d}/rgb.png") for d in get("dish_ids/splits/depth_train_ids.txt").decode().split() + get("dish_ids/splits/depth_test_ids.txt").decode().split() if d in split]
    side = next(p for p in [INPUT / "nutrition5k-dataset-side-angle-images", *INPUT.glob("datasets/*/nutrition5k-dataset-side-angle-images")] if p.exists())
    for d in split:
        frames = sorted((side / d).rglob("*.jpeg"))
        items += [(d, "side", str(f)) for f in frames[:: max(1, len(frames) // FRAMES)][:FRAMES]]
    with ThreadPoolExecutor(16) as ex:
        arrays = list(ex.map(lambda i: fit(get(i[2]) if i[1] == "top" else i[2]), items))
    data = {}
    for s in ("train", "val", "test"):
        for view in ("top", "side"):
            k = [i for i, (d, v, _) in enumerate(items) if split[d] == s and v == view]
            data[s, view] = stack([arrays[i] for i in k], [mass[items[i][0]] for i in k], [items[i][0] for i in k])
            print(s, view, len(data[s, view][1]), "photos", flush=True)
    return data


def meal(m) -> np.ndarray | None:
    from snapme import open_photo
    return fit(open_photo(m))


def load_snapme() -> dict:
    """Phone photos with a food diary, 10 to 1,200 g as in Nutrition5k."""
    from snapme import meals
    photos = [m for m in meals() if 10 <= m.grams <= 1200]
    with ProcessPoolExecutor(4) as ex:
        arrays = list(ex.map(meal, photos, chunksize=8))
    data = {}
    for s in ("train", "val", "test"):
        k = [i for i, m in enumerate(photos) if m.split == s]
        data[s, "diary"] = stack([arrays[i] for i in k], [photos[i].grams for i in k], [photos[i].photo.stem for i in k])
        print(s, "diary", len(data[s, "diary"][1]), "photos of", len({photos[i].person for i in k}), "people, median grams", data[s, "diary"][1].median().item(), flush=True)
    return data


def load_nutritionverse() -> dict:
    nv = next(p for p in [INPUT / "nutritionverse-real", *INPUT.glob("datasets/*/nutritionverse-real")] if p.exists())
    truth = {str(int(float(r["dish_id"]))): float(r["total_food_weight"]) for r in csv.DictReader(open(next(nv.rglob("nutritionverse_dish_metadata3.csv")), encoding="utf-8"))}
    files = [(f, re.match(r"dish_(\d+)_", f.name).group(1)) for f in sorted(nv.rglob("dish_*.jpg"))]
    files = [(f, d) for f, d in files if truth.get(d, 0) > 0]
    with ThreadPoolExecutor(8) as ex:
        arrays = list(ex.map(lambda x: fit(str(x[0])), files))
    print("NutritionVerse-Real", len(files), "photos of", len({d for _, d in files}), "plates", flush=True)
    return {"phone": stack(arrays, [truth[d] for _, d in files], [f.name for f, _ in files])}


def augment(x: torch.Tensor, strong: bool) -> torch.Tensor:
    """Random geometry and colour for a whole batch on the GPU. x: uint8 N x 3 x H x W."""
    n, dev = len(x), x.device
    u = lambda lo, hi: torch.rand(n, device=dev) * (hi - lo) + lo
    angle = u(-180, 180) if strong else u(-10, 10)
    zoom = torch.exp(u(np.log(0.55), np.log(1.8))) if strong else u(0.95, 1.05)  # below 1 zooms out
    c, s = torch.cos(angle * np.pi / 180), torch.sin(angle * np.pi / 180)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    half_x, half_y = CROP / W, CROP / H  # the output square covers this part of the photo at zoom 1
    shift = 0.15 if strong else 0.05
    persp = 0.25 if strong else 0.0
    g = torch.linspace(-1, 1, CROP, device=dev)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    xx, yy = xx[None].expand(n, -1, -1), yy[None].expand(n, -1, -1)
    v = lambda t: t[:, None, None]
    d = 1 + v(u(-persp, persp)) * xx + v(u(-persp, persp)) * yy
    px, py = xx * v(flip) / d, yy / d
    gx = (v(c) * px - v(s) * py) / v(zoom) * half_x + v(u(-shift, shift))
    gy = (v(s) * px + v(c) * py) / v(zoom) * half_y + v(u(-shift, shift))
    # "border" and not "reflection": a mirrored second plate would show food that was never weighed
    x = F.grid_sample(x.float() / 255, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=False)
    b = 0.35 if strong else 0.1
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * u(1 - b, 1 + b)[:, None, None, None]
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * u(1 - b, 1 + b)[:, None, None, None] + m) * u(1 - b, 1 + b)[:, None, None, None]
    if strong:
        x = x * (1 + 0.12 * (torch.rand(n, 3, 1, 1, device=dev) * 2 - 1))
    return x.clamp(0, 1)


def normalise(x):
    return (x - torch.tensor(MEAN, device=x.device)[None, :, None, None]) / torch.tensor(STD, device=x.device)[None, :, None, None]


@torch.no_grad()
def predict(model, x, dev, zoom: float = 1.0):
    model.eval()
    out = []
    for i in range(0, len(x), 128):
        b = x[i:i + 128].to(dev).float() / 255
        if zoom != 1.0:
            b = F.interpolate(b, scale_factor=zoom, mode="bilinear", antialias=True)
            pad = [max(0, CROP - b.shape[3]), max(0, CROP - b.shape[2])]
            b = F.pad(b, (pad[0] // 2, pad[0] - pad[0] // 2, pad[1] // 2, pad[1] - pad[1] // 2), mode="reflect")
        top, left = (b.shape[2] - CROP) // 2, (b.shape[3] - CROP) // 2
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            out.append(model(normalise(b[:, :, top:top + CROP, left:left + CROP]))[:, 0].float().cpu())
    return torch.cat(out).mul(100).clamp(min=10)


def score(pred, y):
    err = (pred - y).abs()
    return {"mae_g": err.mean().item(), "mae_percent": (err.mean() / y.mean()).item() * 100, "median_error_percent": (err / y).median().item() * 100,
            "within_30_percent": (err / y <= 0.30).float().mean().item() * 100, "bias_g": (pred - y).mean().item(), "photos": len(y)}


def build(weights: str | None):
    model = models.efficientnet_b0(weights=None if weights else models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=False)
        state = next((state[k] for k in ("model_state_dict", "state_dict", "model") if isinstance(state, dict) and k in state), state)
        state = {k: v for k, v in state.items() if not k.startswith("classifier")}
        missing = model.load_state_dict(state, strict=False)
        print("start from", weights, "| not loaded:", missing.missing_keys, "| unexpected:", missing.unexpected_keys)
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 1))
    return model


def train(name, data, weights, epochs, dev):
    strong, phones = RUNS[name]
    torch.manual_seed(42)
    np.random.seed(42)
    model = build(weights).to(dev)
    nn.init.constant_(model.classifier[1].bias, 2.0)
    head = list(model.classifier.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-4}, {"params": head, "lr": 2e-3}], weight_decay=1e-2)
    # How often every epoch sees each photo. Photos from above and from the side count about the same.
    views = {"top": 3, "side": 1, **({"diary": 8} if phones else {})}
    x, y = [data["train", v][0] for v in views], torch.cat([data["train", v][1] for v in views])
    first = np.cumsum([0, *(len(t) for t in x)])
    index = torch.cat([torch.arange(first[i], first[i + 1]).repeat(n) for i, n in enumerate(views.values())])
    steps = epochs * (len(index) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-4, 2e-3], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    best, history, start = (1e9, None, 0), [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        order = index[torch.randperm(len(index))]
        for i in range(0, len(order) - 63, 64):
            k = order[i:i + 64].sort().values
            photo = torch.cat([t[k[(k >= first[j]) & (k < first[j + 1])] - first[j]] for j, t in enumerate(x)]).to(dev, non_blocking=True)
            grams = y[k].to(dev) / 100
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = F.smooth_l1_loss(model(normalise(augment(photo, strong)))[:, 0].float(), grams.float(), beta=0.2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        v = {view: score(predict(model, data["val", view][0], dev), data["val", view][1])["mae_g"] for view in views}
        mean = sum(v.values()) / len(v)
        history.append({"epoch": epoch, "train_loss": total / (len(order) // 64), **{f"val_mae_{view}": m for view, m in v.items()}, "minutes": (time.time() - start) / 60})
        if mean < best[0]:
            best = (mean, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}, epoch)
        print(name, {k: round(x, 3) for k, x in history[-1].items()}, flush=True)
    model.load_state_dict(best[1])
    return model, {"best_epoch": best[2], "minutes": history[-1]["minutes"], "history": history}


def test(model, data, dev) -> tuple[dict, torch.Tensor]:
    r = {}
    for split in ("val", "test"):
        for view in ("top", "side", "diary"):
            r[f"{split}_{view}"] = score(predict(model, data[split, view][0], dev), data[split, view][1])
    for z in (0.875, 1.3):  # the same test photos, but taken from closer by or further away
        r[f"test_top_zoom_{z}"] = score(predict(model, data["test", "top"][0], dev, z), data["test", "top"][1])
    phone = predict(model, data["phone"][0], dev)
    r["phone"] = score(phone, data["phone"][1])
    return r, phone


def run(name, data, weights, epochs, device) -> None:
    torch.set_num_threads(1)        # a forked process must not wait for the threads of its parent
    dev = torch.device(device)
    model, r = train(name, data, weights, epochs, dev)
    more, phone = test(model, data, dev)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for k in ("classifier.1.weight", "classifier.1.bias"):
        state[k] = state[k] * 100  # the saved network answers in grams
    torch.save({"model_state_dict": {k: v.half() if v.is_floating_point() else v for k, v in state.items()}, "run": name, "output": "grams"}, OUT / f"portion_{name.lower()}.pt")
    json.dump({**r, **more, "phone_grams": [round(g, 1) for g in phone.tolist()]}, open(OUT / f"portion_{name}.json", "w"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--test", nargs="*", default=[], help="networks from an earlier run (portion_e8a.pt) that are only tested")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--device", help="default: the runs are divided over all GPUs")
    ap.add_argument("--weights", default=None, help="E4 checkpoint")
    ap.add_argument("--report", default="portion_metrics.json")
    a = ap.parse_args()
    data = {**load_nutrition5k(), **load_snapme(), **load_nutritionverse()}
    # one process per GPU; they share the photos in memory, so CUDA may not start before this point
    devices = [a.device] if a.device else [f"cuda:{i}" for i in range(max(1, len(list(Path("/proc/driver/nvidia/gpus").glob("*")))))]
    fork = mp.get_context("fork")
    for i in range(0, len(a.runs), len(devices)):
        jobs = [fork.Process(target=run, args=(n, data, a.weights, a.epochs, d)) for n, d in zip(a.runs[i:], devices)]
        for j in jobs:
            j.start()
        for j in jobs:
            j.join()
        if any(j.exitcode for j in jobs):
            raise SystemExit("a run failed")

    constant = torch.cat([data["train", "top"][1], data["train", "side"][1]]).median()
    report = {"constant_guess_g": constant.item()}
    for key in (("test", "top"), ("test", "side"), ("val", "diary"), ("test", "diary"), "phone"):
        t = data[key][1]
        report["constant_" + ("_".join(key) if isinstance(key, tuple) else key)] = score(torch.full_like(t, constant), t)
    phones = {}
    for name in a.runs:
        report[name] = json.load(open(OUT / f"portion_{name}.json"))
        phones[name] = report[name].pop("phone_grams")
    for path in map(Path, a.test):
        saved, model, dev = torch.load(path, map_location="cpu", weights_only=False), build(None), torch.device(devices[0])
        state = {k: v.float() if v.is_floating_point() else v for k, v in saved["model_state_dict"].items()}
        for k in ("classifier.1.weight", "classifier.1.bias"):
            state[k] = state[k] / 100
        model.load_state_dict(state)
        report[saved["run"]], grams = test(model.to(dev), data, dev)
        phones[saved["run"]] = [round(g, 1) for g in grams.tolist()]
    json.dump(report, open(OUT / a.report, "w"), indent=1)
    with open(OUT / "portion_phone_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo", "grams", *phones])
        w.writerows([n, t, *(phones[k][i] for k in phones)] for i, (n, t) in enumerate(zip(data["phone"][2], data["phone"][1].tolist())))
    print(json.dumps({k: v if not isinstance(v, dict) else {q: r for q, r in v.items() if q != "history"} for k, v in report.items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
