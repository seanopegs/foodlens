"""E8: estimate the weight of the food on a plate from one photo.

EfficientNet-B0 that starts from the Food-101 weights of experiment E4 and ends in a single
output, the weight in grams. Trained on Nutrition5k (Google Research, CC BY 4.0), 5,006 real
cafeteria dishes that were weighed and filmed from above and from four sides.

Two versions are compared, because Nutrition5k is filmed by a fixed rig and users hold a phone:

* E8a: light augmentation. The food always has the same scale, as in the original paper.
* E8b: strong zoom, rotation, perspective and colour changes, so the network has to use the
  plate and the kind of food instead of the size in pixels.

Tests: the official Nutrition5k test dishes, and NutritionVerse-Real, 889 phone photos of 225
other plates with weighed food. No training photo comes from the second set: its plates are put
together from 45 food items that always weigh the same, so a network would learn them by heart.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision import models

GCS = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/"
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
H, W, CROP = 256, 320, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FRAMES = 6  # side photos per dish
fraction = lambda key: int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def get(path: str) -> bytes:
    for attempt in range(4):
        try:
            return urllib.request.urlopen(GCS + path, timeout=60).read()
        except Exception:
            time.sleep(1 + attempt)
    return b""


def fit(raw) -> np.ndarray | None:
    """Shorter side 256, centre cut to 256 x 320 (portrait photos are turned)."""
    try:
        im = Image.open(io.BytesIO(raw) if isinstance(raw, bytes) else raw)
        im.draft("RGB", (2 * W, 2 * H))
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.height > im.width:
            im = im.rotate(90, expand=True)
        return np.asarray(ImageOps.fit(im, (W, H), Image.BICUBIC), dtype=np.uint8)
    except Exception:
        return None


def load() -> dict:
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
            k = [i for i, (d, v, _) in enumerate(items) if split[d] == s and v == view and arrays[i] is not None]
            data[s, view] = (torch.from_numpy(np.stack([arrays[i] for i in k])).permute(0, 3, 1, 2), torch.tensor([mass[items[i][0]] for i in k]), [items[i][0] for i in k])
            print(s, view, len(k), "photos", flush=True)

    nv = next(p for p in [INPUT / "nutritionverse-real", *INPUT.glob("datasets/*/nutritionverse-real")] if p.exists())
    truth = {str(int(float(r["dish_id"]))): float(r["total_food_weight"]) for r in csv.DictReader(open(next(nv.rglob("nutritionverse_dish_metadata3.csv")), encoding="utf-8"))}
    files = [(f, re.match(r"dish_(\d+)_", f.name).group(1)) for f in sorted(nv.rglob("dish_*.jpg"))]
    files = [(f, d) for f, d in files if truth.get(d, 0) > 0]
    with ThreadPoolExecutor(8) as ex:
        arrays = list(ex.map(lambda x: fit(str(x[0])), files))
    data["phone"] = (torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2), torch.tensor([truth[d] for _, d in files]), [f.name for f, _ in files])
    print("NutritionVerse-Real", len(files), "photos of", len({d for _, d in files}), "plates", flush=True)
    return data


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


def train(name, strong, data, weights, epochs, dev):
    torch.manual_seed(42)
    np.random.seed(42)
    model = build(weights).to(dev)
    nn.init.constant_(model.classifier[1].bias, 2.0)
    head = list(model.classifier.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-4}, {"params": head, "lr": 2e-3}], weight_decay=1e-2)
    (tx, ty, _), (sx, sy, _) = data["train", "top"], data["train", "side"]
    # every epoch sees each photo from above three times, so both views count about the same
    index = torch.cat([torch.arange(len(tx)).repeat(3), len(tx) + torch.arange(len(sx))])
    steps = epochs * (len(index) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-4, 2e-3], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    best, history, start = (1e9, None, 0), [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        order = index[torch.randperm(len(index))]
        for i in range(0, len(order) - 63, 64):
            k = order[i:i + 64]
            top = k < len(tx)
            x = torch.cat([tx[k[top]], sx[k[~top] - len(tx)]]).to(dev, non_blocking=True)
            y = torch.cat([ty[k[top]], sy[k[~top] - len(tx)]]).to(dev) / 100
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = F.smooth_l1_loss(model(normalise(augment(x, strong)))[:, 0].float(), y.float(), beta=0.2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        v = {view: score(predict(model, data["val", view][0], dev), data["val", view][1]) for view in ("top", "side")}
        mean = (v["top"]["mae_g"] + v["side"]["mae_g"]) / 2
        history.append({"epoch": epoch, "train_loss": total / (len(order) // 64), "val_mae_top": v["top"]["mae_g"], "val_mae_side": v["side"]["mae_g"], "minutes": (time.time() - start) / 60})
        if mean < best[0]:
            best = (mean, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}, epoch)
        print(name, {k: round(x, 3) for k, x in history[-1].items()}, flush=True)
    model.load_state_dict(best[1])
    r = {"best_epoch": best[2], "minutes": history[-1]["minutes"], "history": history}
    for split in ("val", "test"):
        for view in ("top", "side"):
            r[f"{split}_{view}"] = score(predict(model, data[split, view][0], dev), data[split, view][1])
    for z in (0.875, 1.3):  # the same test photos, but taken from closer by or further away
        r[f"test_top_zoom_{z}"] = score(predict(model, data["test", "top"][0], dev, z), data["test", "top"][1])
    phone = predict(model, data["phone"][0], dev)
    r["phone"] = score(phone, data["phone"][1])
    return model, r, phone


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--weights", default=None, help="E4 checkpoint")
    a = ap.parse_args()
    dev = torch.device(a.device)
    data = load()
    y = torch.cat([data["train", "top"][1], data["train", "side"][1]])
    constant = y.median()
    report = {"constant_guess_g": constant.item()}
    for key in (("test", "top"), ("test", "side"), "phone"):
        t = data[key][1]
        report["constant_" + ("_".join(key) if isinstance(key, tuple) else key)] = score(torch.full_like(t, constant), t)
    phones = {}
    for name, strong in (("E8a", False), ("E8b", True)):
        model, report[name], phones[name] = train(name, strong, data, a.weights, a.epochs, dev)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for k in ("classifier.1.weight", "classifier.1.bias"):
            state[k] = state[k] * 100  # the saved network answers in grams
        torch.save({"model_state_dict": {k: v.half() if v.is_floating_point() else v for k, v in state.items()}, "run": name, "output": "grams"}, OUT / f"portion_{name.lower()}.pt")
        json.dump(report, open(OUT / "portion_metrics.json", "w"), indent=1)
    with open(OUT / "portion_phone_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo", "grams", *phones])
        w.writerows([n, t, *(round(phones[k][i].item(), 1) for k in phones)] for i, (n, t) in enumerate(zip(data["phone"][2], data["phone"][1].tolist())))
    print(json.dumps({k: v if not isinstance(v, dict) else {q: r for q, r in v.items() if q != "history"} for k, v in report.items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
