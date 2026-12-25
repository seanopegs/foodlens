"""E7: one recogniser for every food and drink on the list.

The image encoder of SigLIP 2 already connects photos with words. It is fine-tuned here on the
photos that prepare_photos.py collected. The classifier has one vector per food and starts from
the text embedding of its name, so a food is known before the first training step.

Steps (each is a separate call, the results are kept in the work folder):

    zeroshot   compare pretrained models and prompts without any training
    train      fine-tune one encoder, two GPUs:  torchrun --nproc_per_node=2 train_recognizer.py train
    evaluate   mix the pretrained and the fine-tuned weights (WiSE-FT, Wortsman et al., 2022) and take
               back a part of the head start of foods with many photos (Menon et al., 2021). How much
               of each is chosen on validation photos, also of collections that were never trained on.
               Then test the result and save an 8-bit version for the app
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from foodlens.vit import FoodViT, siglip_to_foodvit  # noqa: E402
from prepare_photos import ELSEWHERE, helps_to_choose  # noqa: E402

INPUT = Path(os.environ.get("PHOTOS", "/kaggle/input"))
OUT = Path(os.environ.get("OUT", "/kaggle/working"))
MODELS = {  # name -> (Hugging Face id, image size, patch size)
    "b16": ("google/siglip2-base-patch16-224", 224, 16),
    "b32": ("google/siglip2-base-patch32-256", 256, 32),
    "cnn": ("EfficientNet-B0, ImageNet weights", 224, 0),   # the network of E4 to E6, to see what the new encoder adds
}
# one extra answer besides the foods, so that the app can say that there is nothing to eat
NOT_FOOD = {"label": "not_food", "name_en": "", "name_id": "", "kind": "none"}
THINGS = ("a person", "an animal", "a room", "a building", "a street", "a car", "a landscape", "a plant", "a screen",
          "an empty plate", "cutlery on a table", "an object", "a document with text")
SEED = 42


# --- food names ---------------------------------------------------------------------------

def food_list() -> list[dict]:
    """The foods to recognise, then "not food". Extras such as cooking oil can only be added by hand in the app."""
    rows = csv.DictReader(open(HERE.parent / "nutrition" / "labels.csv", encoding="utf-8"))
    return [r for r in rows if r["kind"] != "extra"] + [NOT_FOOD]


def names(text: str) -> list[str]:
    """'Pangsit / dumpling (goreng)' -> ['Pangsit', 'dumpling', 'goreng']"""
    return [p.strip() for p in re.split(r" / |[()]", text) if p.strip()]


def prompts(food: dict, language: str) -> list[str]:
    if food["kind"] == "none":
        return [f"a photo of {t}." for t in THINGS]
    drink = food["kind"] == "drink"
    en = ["a photo of {}.", "a photo of {}, a type of drink." if drink else "a photo of {}, a type of food.",
          "a glass of {}." if drink else "a plate of {}."]
    idn = ["foto {}.", "foto minuman {}." if drink else "foto makanan {}.", "segelas {}." if drink else "sepiring {}."]
    out = []
    if "en" in language:
        out += [t.format(n.lower()) for n in names(food["name_en"]) for t in en]
    if "id" in language:
        out += [t.format(n.lower()) for n in names(food["name_id"]) for t in idn]
    return out


@torch.no_grad()
def text_vectors(encode, foods: list[dict], language: str) -> torch.Tensor:
    """One unit vector per food: the mean over all prompts with its name."""
    lines = [prompts(f, language) for f in foods]
    flat = [p for ps in lines for p in ps]
    v = torch.cat([F.normalize(encode(flat[i:i + 256]).float(), dim=-1) for i in range(0, len(flat), 256)])
    parts = v.split([len(ps) for ps in lines])
    return F.normalize(torch.stack([p.mean(0) for p in parts]), dim=-1).cpu()


# --- photos -------------------------------------------------------------------------------

def load_index(dev: torch.device) -> pd.DataFrame:
    """All packed photos with a label, without training photos that look like a test photo.

    The split is "train", "val", "test" or "other". The last one holds the photos from elsewhere
    that help to choose the settings.
    """
    frames = []
    for f in sorted(INPUT.rglob("index.csv")):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        d["file"] = [str(f.parent / f"{p}.bin") for p in d["part"]]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["offset"], d["size"] = d["offset"].astype(np.int64), d["size"].astype(np.int64)
    e = d.source.isin(ELSEWHERE)
    d.loc[e, "split"] = ["other" if helps_to_choose(k) else "test" for k in d.loc[e, "key"]]
    wc = {r["file"]: r["label"] for r in csv.DictReader(open(HERE / "worldcuisines_map.csv", encoding="utf-8"))}
    w = d.source == "worldcuisines"
    d.loc[w, "label"] = [wc.get(Path(k).name, "") for k in d.loc[w, "key"]]
    order = {f["label"]: i for i, f in enumerate(food_list())}
    d = d[d.label.isin(order)].reset_index(drop=True)
    d["y"] = d.label.map(order)

    # Photos from the web can appear in two sources. Two photos whose 64-bit difference hashes
    # differ in at most 4 bits count as the same photo; it then stays in the test set only.
    h = torch.tensor([[(int(x, 16) >> b) & 1 for b in range(64)] for x in d.dhash], dtype=torch.float32) * 2 - 1
    copy = torch.zeros(len(d), dtype=torch.bool)
    for keep, others in (("test", ("other", "val", "train")), ("other", ("val", "train")), ("val", ("train",))):
        ref = h[torch.tensor((d.split == keep).values)].to(dev)
        rows = torch.tensor(np.flatnonzero(d.split.isin(others).values))
        for i in range(0, len(rows) if len(ref) else 0, 4096):
            r = rows[i:i + 4096]
            copy[r] |= ((h[r].to(dev) @ ref.T).amax(1) >= 64 - 2 * 4).cpu()
    print("copies of test or validation photos removed:", d[copy.numpy()].groupby(["source", "split"]).size().to_dict())
    return d[~copy.numpy()].reset_index(drop=True)


class Photos(Dataset):
    """Reads one packed JPEG. Training: random crop. Otherwise the whole photo, resized to a square."""

    def __init__(self, d: pd.DataFrame, size: int, train: bool, centre: bool = False):
        self.file, self.offset, self.bytes, self.y = d.file.values, d.offset.values, d["size"].values, d.y.values
        self.size, self.train, self.centre, self.open = size, train, centre, {}

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        from torchvision.io import ImageReadMode, decode_jpeg
        from torchvision.transforms import RandomResizedCrop, functional as T

        f = self.open.get(self.file[i])
        if f is None:
            f = self.open[self.file[i]] = open(self.file[i], "rb")
        f.seek(self.offset[i])
        x = decode_jpeg(torch.frombuffer(bytearray(f.read(self.bytes[i])), dtype=torch.uint8), mode=ImageReadMode.RGB)
        s = [self.size, self.size]
        if self.train:
            x = T.resized_crop(x, *RandomResizedCrop.get_params(x, (0.35, 1.0), (0.7, 1.43)), s, antialias=True)
        elif self.centre:
            x = T.center_crop(T.resize(x, self.size, antialias=True), s)
        else:
            x = T.resize(x, s, antialias=True)
        return x, int(self.y[i])


def loader(d, size, workers, batch=256, **kw):
    return DataLoader(Photos(d, size, train=False, **kw), batch_size=batch, num_workers=workers, pin_memory=True)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Flip, small rotation, light and colour, blur and a covered patch, all on the GPU."""
    n, _, s, _ = x.shape
    dev = x.device
    u = lambda lo, hi: torch.rand(n, device=dev) * (hi - lo) + lo
    x = x.float() / 255
    angle = u(-25, 25) * math.pi / 180 * (torch.rand(n, device=dev) < 0.5)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    c, si, z = torch.cos(angle), torch.sin(angle), torch.zeros(n, device=dev)
    grid = F.affine_grid(torch.stack([torch.stack([c * flip, -si, z], 1), torch.stack([si * flip, c, z], 1)], 1), (n, 3, s, s), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    b = lambda r: (1 + u(-r, r))[:, None, None, None]
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * b(0.35)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * b(0.35) + m) * b(0.35) * (1 + 0.1 * (torch.rand(n, 3, 1, 1, device=dev) * 2 - 1))
    k = torch.rand(n, device=dev) < 0.2  # a small or blurry crop, as cut from a photo of a full table
    if k.any():
        low = int(np.random.randint(64, 160))
        x[k] = F.interpolate(F.interpolate(x[k], size=(low, low), mode="bilinear", antialias=True), size=(s, s), mode="bilinear")
    k = torch.rand(n, device=dev) < 0.25  # something in front of the food
    if k.any():
        w, h = (int(v) for v in np.random.randint(s // 8, s // 2, 2))
        left, top = int(np.random.randint(0, s - w)), int(np.random.randint(0, s - h))
        x[k, :, top:top + h, left:left + w] = torch.rand(int(k.sum()), 3, 1, 1, device=dev)
    return x.clamp(0, 1) * 2 - 1


# --- model --------------------------------------------------------------------------------

class Recognizer(nn.Module):
    """Photo -> one score per food: similarity between the photo and the vector of every food."""

    def __init__(self, vit: FoodViT, vectors: torch.Tensor):
        super().__init__()
        self.vit = vit
        self.foods = nn.Parameter(vectors.clone())
        self.log_scale = nn.Parameter(torch.tensor(math.log(100.0)))
        self.register_buffer("bias", torch.zeros(len(vectors)))         # see `evaluate`; 0 in the training of SigLIP 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_scale.exp() * self.vit(x) @ F.normalize(self.foods, dim=-1).T + self.bias


class CNN(nn.Module):
    """EfficientNet-B0 in the place of the image encoder. It does not know any food name, so it starts with random vectors."""

    def __init__(self):
        from torchvision.models import efficientnet_b0
        super().__init__()
        net = efficientnet_b0(weights="IMAGENET1K_V1")
        self.features, self.pool = net.features, net.avgpool
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(((x + 1) / 2 - self.mean) / self.std)).flatten(1)
        return F.normalize(F.dropout(x, 0.2, self.training), dim=-1)


def pretrained(name: str, language: str, dev: torch.device, drop: float = 0.0) -> Recognizer:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    repo, size, patch = MODELS[name]
    if name == "cnn":
        return Recognizer(CNN(), F.normalize(torch.randn(len(food_list()), 1280, generator=torch.Generator().manual_seed(SEED)), dim=-1))
    vit = FoodViT(drop=drop, image_size=size, patch=patch)
    vit.load_state_dict(siglip_to_foodvit(load_file(hf_hub_download(repo, "model.safetensors"))))
    cache = OUT / f"text_{name}_{language}.pt"
    if not cache.exists():
        torch.save(text_vectors(siglip_text(repo, dev), food_list(), language), cache)
    return Recognizer(vit, torch.load(cache))


def siglip_text(repo: str, dev: torch.device):
    from transformers import AutoModel, AutoTokenizer

    tok, model = AutoTokenizer.from_pretrained(repo), AutoModel.from_pretrained(repo).to(dev).eval()

    def encode(lines):
        t = tok(lines, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        r = model.get_text_features(input_ids=t["input_ids"].to(dev))
        return getattr(r, "pooler_output", r)
    return encode


def read(d, size, workers) -> torch.Tensor:
    """All photos of d as one table of bytes, so that they are decoded only once."""
    out, i = torch.empty((len(d), 3, size, size), dtype=torch.uint8), 0
    for x, _ in loader(d, size, workers):
        out[i:i + len(x)] = x
        i += len(x)
    return out


@torch.no_grad()
def batches(f, photos: torch.Tensor, dev, batch: int = 256):
    """f(photos), a batch at a time. The values of the pixels are scaled to -1 .. 1."""
    for x in photos.split(batch):
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            z = f(x.to(dev, non_blocking=True).float() / 127.5 - 1)
        yield z.float()


def run(model, photos, dev, topk=5, only=0.0, temperature=1.0):
    """Top-k foods with their probabilities, and the top-k foods after `only` is added to the scores."""
    ids, probs, ids_only = [], [], []
    for z in batches(model, photos, dev):
        p, i = (z / temperature).softmax(-1).topk(topk)
        ids.append(i.cpu())
        probs.append(p.cpu())
        ids_only.append((z + only).topk(topk).indices.cpu())
    return torch.cat(ids).numpy(), torch.cat(probs).numpy(), torch.cat(ids_only).numpy()


def score(ids: np.ndarray, y: np.ndarray, kcal: np.ndarray | None = None) -> dict:
    hit = ids == y[:, None]
    per = pd.Series(hit[:, 0]).groupby(y).mean()
    r = {"photos": len(y), "foods": int(per.size), "top1": hit[:, 0].mean() * 100, "top3": hit[:, :3].any(1).mean() * 100,
         "top5": hit.any(1).mean() * 100, "top1_mean_over_foods": per.mean() * 100}
    if kcal is not None:  # how far off is the energy when the name decides it?
        e = np.abs(kcal[ids[:, 0]] - kcal[y])
        r["kcal100_mean_error"], r["kcal100_within_20_percent"] = e.mean(), (e <= 0.2 * kcal[y] + 5).mean() * 100
    return {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in r.items()}


def sample(d: pd.DataFrame, per_food: int) -> pd.DataFrame:
    return d.sample(frac=1, random_state=SEED).groupby("y").head(per_food).sort_index().reset_index(drop=True)


# --- step 1: pretrained models without training ---------------------------------------------

def zeroshot(a) -> None:
    import open_clip

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_index(dev)
    d.to_pickle(OUT / "photos.pkl")
    print(d.groupby(["source", "split"]).size().unstack(fill_value=0).to_string())
    per = d[d.split == "train"].groupby("label").size()
    print("foods with training photos:", len(per), "| fewer than 10:", per[per < 10].to_dict())
    v, foods, y = sample(d[d.split == "val"], 25), food_list(), None
    y, res = v.y.values, []
    todo = [("ViT-B-16", "openai", True), ("ViT-B-16", "datacomp_xl_s13b_b90k", True), ("ViT-B-16-SigLIP", "webli", False),
            ("ViT-B-32-SigLIP2-256", "webli", False), ("ViT-B-16-SigLIP2", "webli", False)]
    for arch, tag, centre in todo[: a.limit_models]:
        model = open_clip.create_model(arch, pretrained=tag).to(dev).eval()
        tok, mean, std = open_clip.get_tokenizer(arch), model.visual.image_mean, model.visual.image_std
        size = model.visual.image_size
        size = size[0] if isinstance(size, (tuple, list)) else size
        n = lambda t: torch.tensor(t, device=dev)[None, :, None, None]
        encode = lambda lines: model.encode_text(tok(lines).to(dev))
        feats = []
        with torch.no_grad(), torch.autocast("cuda", enabled=dev.type == "cuda"):
            for x, _ in loader(v, size, a.workers, centre=centre):
                feats.append(F.normalize(model.encode_image((x.to(dev).float() / 255 - n(mean)) / n(std)).float(), dim=-1))
            feats = torch.cat(feats)
            for lang in ("en", "id", "en+id"):
                ids = (feats @ text_vectors(encode, foods, lang).to(dev).T).topk(5).indices.cpu().numpy()
                res.append({"model": arch, "weights": tag, "names": lang, **score(ids, y)})
                print(res[-1], flush=True)
        del model
        torch.cuda.empty_cache()
    json.dump(res, open(OUT / "e7_zeroshot.json", "w"), indent=1)


# --- step 2: fine-tuning --------------------------------------------------------------------

def layer(name: str) -> int:
    """Depth of a weight, 0 = closest to the pixels. Early layers get a smaller learning rate."""
    if m := re.search(r"blocks\.(\d+)\.", name):
        return int(m.group(1)) + 1
    if m := re.search(r"features\.(\d+)\.", name):         # EfficientNet has 9 stages
        return int(m.group(1)) + 5
    return 0 if ("patches" in name or "position" in name) else 13


def train(a) -> None:
    ddp = "RANK" in os.environ
    rank, world = (int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])) if ddp else (0, 1)
    if ddp:
        dist.init_process_group("nccl")
    dev = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    torch.manual_seed(SEED + rank)
    np.random.seed(SEED + rank)
    d = pd.read_pickle(OUT / "photos.pkl")
    tr, va = d[d.split == "train"].reset_index(drop=True), sample(d[d.split == "val"], 15)
    size = MODELS[a.model][1]
    if rank == 0:
        pretrained(a.model, a.names, dev)  # download once
        va_photos = read(va, size, a.workers)
    if ddp:
        dist.barrier()
    model = pretrained(a.model, a.names, dev, drop=0.1).to(dev)
    known = torch.zeros(len(model.foods), dtype=torch.bool)
    known[torch.tensor(tr.y.unique())] = True  # foods without a photo keep their text vector
    blocked = ~known.to(dev)
    if a.model == "cnn":                       # it has no names, so it must not answer with a food that it never saw
        model.bias[blocked] = -1e4

    groups = []
    for n, p in model.named_parameters():
        body = n.startswith("vit.")
        groups.append({"params": [p], "lr": a.lr * 0.8 ** (13 - layer(n)) if body else a.lr * 10,
                       "weight_decay": 0.05 if body and p.ndim > 1 else 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))
    count = tr.groupby("y").size()
    weight = 1 / np.sqrt(count.loc[tr.y].values)  # a food with 4x the photos is shown 2x as often
    weight /= weight.sum()
    draws = (a.draws or len(tr)) // world
    steps_per_epoch = draws // a.batch
    steps = a.epochs * steps_per_epoch
    warm = max(1, min(600, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    net = nn.parallel.DistributedDataParallel(model, device_ids=[rank]) if ddp else model
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    data, history, start = Photos(tr, size, train=True), [], time.time()
    if rank == 0:
        print(f"{a.model}: {len(tr)} training photos of {int(known.sum())} foods, {steps} steps of {a.batch * world}", flush=True)
    for epoch in range(1, a.epochs + 1):
        order = np.random.choice(len(tr), draws, p=weight)
        batches = DataLoader(torch.utils.data.Subset(data, order.tolist()), batch_size=a.batch, num_workers=a.workers, pin_memory=True, drop_last=True)
        net.train()
        total, right, seen = 0.0, 0, 0
        for x, y in batches:
            x, y = augment(x.to(dev, non_blocking=True)), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                z = net(x).float().masked_fill(blocked, -1e4)
            # label smoothing over the trained foods only
            logp = z.log_softmax(-1)
            loss = -(0.9 * logp.gather(1, y[:, None])[:, 0] + 0.1 * logp[:, known.to(dev)].mean(1)).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, right, seen = total + loss.item() * len(y), right + int((z.argmax(1) == y).sum()), seen + len(y)
        if rank == 0:
            model.eval()
            ids = run(model, va_photos, dev)[0]
            history.append({"epoch": epoch, "train_loss": total / seen, "train_top1": right / seen * 100, **{f"val_{k}": v for k, v in score(ids, va.y.values).items() if k.startswith("top")},
                            "minutes": (time.time() - start) / 60, "scale": model.log_scale.exp().item()})
            print({k: round(v, 3) for k, v in history[-1].items()}, flush=True)
            torch.save({k: v.half() for k, v in model.state_dict().items()}, OUT / f"e7_{a.model}_finetuned.pt")
            json.dump({"model": MODELS[a.model][0], "photos": len(tr), "foods": int(known.sum()), "lr": a.lr, "batch": a.batch * world, "names": a.names, "history": history}, open(OUT / f"e7_{a.model}_history.json", "w"), indent=1)
        if ddp:
            dist.barrier()
    if ddp:
        dist.destroy_process_group()


# --- step 3: choose the mix, test, export ---------------------------------------------------

def to_int8(state: dict) -> dict:
    """Matrices as 8-bit integers with one scale per row, everything else as 16-bit floats.

    The table of patch positions has only one row. With a single scale for all its numbers the
    photo vectors changed a lot (cosine 0.96 instead of 0.9995), so it also stays in 16 bits.
    """
    out = {}
    for k, v in state.items():
        v = v.float()
        if v.ndim >= 2 and len(v) > 1 and v.numel() > 100_000 and k != "foods":
            s = v.flatten(1).abs().amax(1).clamp(min=1e-8) / 127
            out[k] = {"int8": (v / s.view(-1, *[1] * (v.ndim - 1))).round().clamp(-127, 127).to(torch.int8), "scale": s}
        else:
            out[k] = v.half()
    return out


def from_int8(state: dict) -> dict:
    return {k: v["int8"].float() * v["scale"].view(-1, *[1] * (v["int8"].ndim - 1)) if isinstance(v, dict) else v.float() for k, v in state.items()}


def evaluate(a) -> None:
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    d, foods, size = pd.read_pickle(OUT / "photos.pkl"), food_list(), MODELS[a.model][1]
    kcal = {r["label"]: float(r["kkal_100g"]) for r in csv.DictReader(open(HERE.parent / "nutrition" / "foods.csv", encoding="utf-8"))}
    kcal = np.array([kcal.get(f["label"], 0.0) for f in foods])
    model = pretrained(a.model, a.names, dev).to(dev).eval()
    zero = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    tuned = {"bias": zero["bias"], **{k: v.float() for k, v in torch.load(OUT / f"e7_{a.model}_finetuned.pt", map_location="cpu").items()}}
    mix = lambda w: {k: (1 - w) * zero[k] + w * tuned[k] for k in zero}
    count = torch.tensor(d[d.split == "train"].groupby("y").size().reindex(range(len(foods)), fill_value=0).values).float()
    cnn = a.model == "cnn"
    # SigLIP 2 knows a food without training photos from its name. The CNN has no names: the vector of such a food
    # is still random and would attract every photo that the CNN is not sure about, so it is never an answer
    never = torch.where(count == 0, -1e4, 0.0) if cnn else torch.zeros(len(foods))
    zero["bias"] = tuned["bias"] = never

    def food_vectors(share: float, few: float) -> torch.Tensor:
        """Every food between the vector of its name and its trained vector. A food with few photos stays closer to its name."""
        s = (share * count / (count + few)).nan_to_num()[:, None]
        return F.normalize((1 - s) * F.normalize(zero["foods"], dim=-1) + s * F.normalize(tuned["foods"], dim=-1), dim=-1)

    # A food with many photos was shown more often in training, so the model prefers it. The head start is
    # the logarithm of its share of the training batches, 0 for an average food and for foods without photos
    head_start = torch.where(count > 0, 0.5 * count.log(), torch.nan)
    head_start = torch.nan_to_num(head_start - head_start.nanmean())

    def state(encoder: float, share: float, few: float, removed: float) -> dict:
        return {**mix(encoder), "foods": food_vectors(share, few), "bias": never - removed * head_start}

    # Three kinds of validation photos that count the same: all foods about equally often, foods cut out of everyday
    # meals as often as people ate them (much water, coffee and bread), and photos from collections without training photos
    va = d[d.split == "val"]
    sets = {"known": sample(va, 25), "daily": va[va.source == "foodrec22"].reset_index(drop=True), "other": d[d.split == "other"].reset_index(drop=True)}
    sets = {n: s for n, s in sets.items() if len(s)}
    photos, truth = {n: read(s, size, a.workers) for n, s in sets.items()}, {n: torch.tensor(s.y.values) for n, s in sets.items()}
    rows, vectors = [], {}                       # the CNN has no names to mix with, only the head start is left to choose
    for encoder in (1.0,) if cnn else (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        w = mix(encoder)
        model.load_state_dict(w)
        vectors[encoder] = {n: torch.cat(list(batches(model.vit, x, dev))) for n, x in photos.items()}
        for share, few in ((1.0, 0.0),) if cnn else [(0.0, 0.0), *((s, f) for s in (0.25, 0.5, 0.75, 1.0) for f in (0.0, 20.0, 100.0, 400.0))]:
            names_now = w["log_scale"].exp().to(dev) * food_vectors(share, few).to(dev).T
            z = {n: v @ names_now for n, v in vectors[encoder].items()}
            for removed in (0.0, 0.25, 0.5, 0.75, 1.0):
                row = {"encoder": encoder, "foods": share, "few": few, "head_start_removed": removed}
                for n in sets:
                    y = truth[n].to(dev)
                    hit = ((z[n] + (never - removed * head_start).to(dev)).argmax(1) == y).float()
                    per_food = torch.zeros(len(foods), device=dev).index_add_(0, y, hit) / torch.bincount(y, minlength=len(foods))
                    row[n], row[n + "_mean_over_foods"] = round(hit.mean().item() * 100, 2), round(per_food.nanmean().item() * 100, 2)
                rows.append(row)
        print(encoder, max((r for r in rows if r["encoder"] == encoder), key=lambda r: sum(r[n] for n in sets)), flush=True)
    best_for = lambda *names: max(rows, key=lambda r: sum(r[n] for n in names))
    settings = lambda r: (r["encoder"], r["foods"], r["few"], r["head_start_removed"])
    best, only_known = best_for(*sets), best_for("known") if "known" in sets else best_for(*sets)
    print("chosen:", best, "| with photos of the known sources only:", only_known, flush=True)
    report = {"model": MODELS[a.model][0], "val_photos": {n: len(s) for n, s in sets.items()}, "chosen": best, "chosen_on_known": only_known, "sweep": rows}
    final = state(*settings(best))
    scores = {n: (final["log_scale"].exp() * v.cpu() @ final["foods"].T + final["bias"]) for n, v in vectors[best["encoder"]].items()}
    del photos, vectors

    # one temperature so that "80% sure" is right about 80% of the time
    temps, can = np.exp(np.linspace(np.log(0.1), np.log(3), 69)), {n: never[y] == 0 for n, y in truth.items()}
    t = float(min(temps, key=lambda t: sum(F.cross_entropy(scores[n][can[n]] / t, truth[n][can[n]]).item() for n in sets)))
    report["temperature"], report["reliability"], report["calibration_error"] = t, {}, {}
    for n in sets:
        p, i = (scores[n] / t).softmax(-1).max(-1)
        ok, bins = (i == truth[n]).float(), torch.clamp((p * 10).long(), max=9)
        tenths = [{"sure": p[bins == b].mean().item(), "right": ok[bins == b].mean().item(), "photos": int((bins == b).sum())} for b in range(10) if (bins == b).any()]
        report["reliability"][n], report["calibration_error"][n] = tenths, sum(abs(r["sure"] - r["right"]) * r["photos"] for r in tenths) / len(p)

    te = d[d.split == "test"].reset_index(drop=True)
    f101 = sorted(te[te.source == "food101"].y.unique())
    only = torch.full((len(foods),), -1e4, device=dev)
    only[torch.tensor(f101, dtype=torch.long)] = 0
    small = to_int8(final)
    if cnn:
        states = {"finetuned": mix(1.0), "mixed": final}
    else:
        states = {"pretrained": mix(0.0), "finetuned": mix(1.0), "chosen_on_known": state(*settings(only_known)), "mixed": final, "mixed_int8": from_int8(small)}
    report["test"], photos = {}, read(te, size, a.workers)
    for name, weights in states.items():
        model.load_state_dict(weights)
        ids, probs, ids101 = run(model, photos, dev, only=only, temperature=t if name.startswith("mixed") else 1.0)
        r = {s: score(ids[g.index], g.y.values, kcal) for s, g in te.groupby("source")}
        r["all"] = score(ids, te.y.values, kcal)
        g = te[te.source == "food101"]
        if len(g):
            r["food101_known_list"] = score(ids101[g.index], g.y.values)
        none = len(foods) - 1  # food that is taken for something else
        r["food_called_not_food_percent"] = round(float((ids[te.y.values != none, 0] == none).mean() * 100), 2)
        report["test"][name] = r
        print(name, json.dumps({k: (v["top1"], v["top3"]) if isinstance(v, dict) else v for k, v in r.items()}), flush=True)
        if name == list(states)[-1]:
            out = te[["source", "key", "label"]].copy()
            for k in range(3):
                out[f"guess{k + 1}"], out[f"p{k + 1}"] = [foods[j]["label"] for j in ids[:, k]], probs[:, k].round(4)
            out.to_csv(OUT / f"e7_{a.model}_predictions.csv", index=False)
    json.dump(report, open(OUT / f"e7_{a.model}_metrics.json", "w"), indent=1)
    if cnn:                     # only a comparison, the app does not use it
        return

    parts = export(small, a.model, a.model, temperature=t, mix=settings(best))
    print("saved", parts, "parts; temperature", round(t, 3), "calibration error", report["calibration_error"])


def export(small: dict, model: str, name: str, **extra) -> int:
    """Save the model for the app, in parts below 50 MB so that Git can hold them."""
    repo, size, patch = MODELS[model]
    meta = {"labels": [f["label"] for f in food_list()], "image_size": size, "patch": patch, "base": repo, **extra}
    parts, room = [{}], 45e6
    for k, v in small.items():
        n = sum(x.numel() * x.element_size() for x in (v.values() if isinstance(v, dict) else [v]))
        if room < n:
            parts.append({})
            room = 45e6
        parts[-1][k] = v
        room -= n
    for i, part in enumerate(parts):
        torch.save({"meta": {**meta, "parts": len(parts)}, "weights": part}, OUT / f"recognizer_{name}_{i + 1}.pt")
    return len(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("zeroshot", "train", "evaluate"))
    ap.add_argument("--model", choices=MODELS, default="b16")
    ap.add_argument("--names", default="en+id")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=96, help="photos per GPU and step")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--draws", type=int, help="photos per epoch, all by default")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit-models", type=int)
    args = ap.parse_args()
    {"zeroshot": zeroshot, "train": train, "evaluate": evaluate}[args.step](args)
