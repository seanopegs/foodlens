"""SNAPMe: phone photos of real meals with the food diary of the people who ate them.

95 people took a photo of everything they ate and drank on up to three days, and wrote every food down
in ASA24, the diary of the US National Cancer Institute. The result is what FoodLens is made for: normal
kitchens and tables, any phone, and for every photo the grams and calories of each food.

USDA Agricultural Research Service, CC BY-SA 4.0, https://doi.org/10.15482/USDA.ADC/1528346

Two things to know:

* A card with black and white squares lies next to every meal. Users of the app have no such card, so
  `without_card` paints it over before a network sees the photo.
* The amounts come from the diary. They were not weighed, and leftovers are not part of them.
"""
from __future__ import annotations

import csv
import collections
import hashlib
import subprocess
import tarfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = True
cv2.setNumThreads(1)                                        # several photos are read at the same time
URL = "https://ndownloader.figshare.com/files/44532971"        # snapme_db_09Dec2022.tar.gz, 1.9 GB
fraction = lambda key: int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


@dataclass
class Meal:
    photo: Path
    person: str
    day: str                                        # the person and the day, for the calories of a whole day
    split: str                                      # "train", "val" or "test", never the same person in two of them
    foods: list[dict] = field(default_factory=list)     # name, code (USDA food code), grams, kcal

    @property
    def grams(self) -> float:
        return sum(f["grams"] for f in self.foods)

    @property
    def kcal(self) -> float:
        return sum(f["kcal"] for f in self.foods)


def _is_photo(path: Path) -> bool:
    try:
        with Image.open(path):                              # reads only the first bytes
            return True
    except UnidentifiedImageError:                          # 15 of the 1,478 files cannot be opened
        return False


def meals(folder: str | Path = "/tmp/snapme") -> list[Meal]:
    """All photos of meals before eating, without packaged food. Downloads the archive once."""
    folder = Path(folder)
    table = next(folder.rglob("master_SNAPME_linkfile.csv"), None)
    if table is None:
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / "snapme.tar.gz"
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(archive), URL], check=True)
        with tarfile.open(archive) as t:
            t.extractall(folder, filter="data")             # all of it, because photos can be links to other folders
        archive.unlink()
        table = next(folder.rglob("master_SNAPME_linkfile.csv"))
    photos = {p.stem: p for p in table.parent.glob("before_photos/*") if not p.name.startswith("._") and _is_photo(p)}
    out: dict[str, Meal] = {}
    packaged = collections.Counter()
    with open(table, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            key = Path(r["filename"]).stem
            if key not in photos:
                continue
            packaged[key] += r["packaged_food"] not in ("0", "0.0")
            u = fraction("snapme " + r["subject_id"])
            meal = out.setdefault(key, Meal(photos[key], r["subject_id"], f"{r['subject_id']} day {r['snapme_study_day']}", "train" if u < 0.55 else "val" if u < 0.70 else "test"))
            meal.foods.append({"name": r["Food_Description"], "code": r["FoodCode"], "grams": float(r["FoodAmt"]), "kcal": float(r["KCAL"])})
    return [m for k, m in sorted(out.items()) if not packaged[k] and m.grams > 0]


# --- the card -----------------------------------------------------------------------------

WIDTH, SIZES, STEP = 320, (6, 8, 10, 13, 16, 20, 25, 31, 39, 48), 6


@lru_cache
def _patterns(r: int) -> tuple[np.ndarray, np.ndarray]:
    """A disc, and the same disc with two black and two white quarters in 15 directions."""
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    disc = (x * x + y * y <= r * r + r).astype(np.float32)
    out = []
    for angle in range(0, 90, STEP):
        a = np.deg2rad(angle)
        t = np.clip(np.cos(a) * x + np.sin(a) * y, -1, 1) * np.clip(np.cos(a) * y - np.sin(a) * x, -1, 1) * disc
        t = (t - t.sum() / disc.sum()) * disc
        out.append(t / np.sqrt((t * t).sum()))
    return disc, np.stack(out)


def _alike(g: np.ndarray, x: int, y: int, r: int) -> tuple[float, int]:
    """How much the picture around this point looks like the card, and the best direction."""
    part = g[y - r:y + r + 1, x - r:x + r + 1]
    if min(x, y) < r or part.shape != (2 * r + 1, 2 * r + 1):
        return 0.0, 0
    disc, quarters = _patterns(r)
    n = disc.sum()
    m = (part * disc).sum() / n
    spread = np.sqrt(max((part * part * disc).sum() / n - m * m, 0.015) * n)        # flat areas cannot win
    score = np.abs((quarters * part).sum((1, 2))) / spread
    return float(score.max()), int(score.argmax()) * STEP


def find_card(photo: Image.Image, least: float = 0.80) -> tuple[float, float, float, float] | None:
    """Centre x, centre y and half the side of the card as a share of the longer side of the photo, and its direction."""
    s = WIDTH / max(photo.size)
    g = np.asarray(photo.convert("L").resize((round(photo.width * s), round(photo.height * s)), Image.BOX), dtype=np.float32) / 255
    # 1. points where four quarters meet: seen up close, a card of any size looks the same
    disc, quarters = _patterns(SIZES[0])
    n = disc.sum()
    blur = lambda image, kernel: cv2.filter2D(image, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
    m = blur(g, disc) / n
    spread = np.sqrt(np.maximum(blur(g * g, disc) / n - m * m, 0.015) * n)
    score = np.max([np.abs(blur(g, q)) for q in quarters], 0) / spread
    # 2. how large is the card around each of them? The largest one is the right one
    best = (0.0, None)
    for _ in range(12):
        y, x = np.unravel_index(int(score.argmax()), score.shape)
        if score[y, x] < least:
            break
        score[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = 0
        size = None
        for r in SIZES[1:]:
            v, angle, x, y = max((*_alike(g, x + dx, y + dy, r), x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            if v < least:
                break
            size = r, v, angle, x, y
        if size and size[0] * size[1] > best[0]:
            best = size[0] * size[1], size
    if best[1] is None:
        return None
    r, _, angle, x, y = best[1]
    return (x + 0.5) / WIDTH, (y + 0.5) / WIDTH, r / WIDTH, float(angle)


def without_card(photo: Image.Image) -> Image.Image:
    """The photo with the card painted over in the colours around it."""
    photo = photo.convert("RGB")
    for _ in range(2):                                      # a second meal on the table has its own card
        card = find_card(photo)
        if card is None:
            break
        photo = _paint_over(photo, *card)
    return photo


def _paint_over(photo: Image.Image, x: float, y: float, half: float, angle: float) -> Image.Image:
    long = max(photo.size)
    corners = cv2.boxPoints(((x * long, y * long), (2.9 * half * long, 2.9 * half * long), angle))
    left, top = np.floor(corners.min(0) - 0.5 * half * long).astype(int)
    right, bottom = np.ceil(corners.max(0) + 0.5 * half * long).astype(int)
    box = max(0, left), max(0, top), min(photo.width, right), min(photo.height, bottom)
    part = photo.crop(box)
    f = min(1.0, 96 / max(part.size))                       # the hole is filled on a small copy
    small = part.resize((max(2, round(part.width * f)), max(2, round(part.height * f))), Image.BOX)
    hole = np.zeros((small.height, small.width), np.uint8)
    cv2.fillPoly(hole, [np.round((corners - box[:2]) * f).astype(np.int32)], 255)
    filled = Image.fromarray(cv2.inpaint(np.asarray(small), hole, 3, cv2.INPAINT_TELEA)).resize(part.size, Image.BICUBIC)
    mask = Image.fromarray(cv2.GaussianBlur(hole, (0, 0), 1.0)).resize(part.size, Image.BICUBIC)
    out = photo.copy()
    out.paste(filled, box[:2], mask)
    return out


def open_photo(meal: Meal) -> Image.Image:
    return without_card(ImageOps.exif_transpose(Image.open(meal.photo)))
