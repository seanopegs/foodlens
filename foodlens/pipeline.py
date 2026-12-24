"""From one photo to a list of foods with their weights.

1. The detector draws a box around every plate, bowl, glass and separate food.
2. The recogniser names every box, and the photo as a whole.
3. The portion model looks at how large the portions are, compared with usual servings.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
from PIL import Image

from .detector import FoodDetector
from .foods import Food, load_foods
from .portion import PortionRegressor
from .recognizer import FoodRecognizer

Box = tuple[float, float, float, float]     # left, top, right, bottom, from 0 to 1


@dataclass
class Settings:
    """Chosen on validation photos with training/evaluate_app.py."""
    detect: float = 0.25        # smallest detector score that counts as food
    tiny: float = 0.004         # boxes smaller than this share of the photo are ignored
    one_dish: float = 0.75      # the photo as a whole is one dish when the recogniser is this sure
    inside: float = 0.8         # a box is part of another one when this share of it lies inside
    most: int = 10              # never list more items than this
    portion: float = 0.5        # how much the portion model may move the usual serving (0 = not at all)


@dataclass
class Item:
    guesses: list[tuple[str, float]]        # best guess first
    grams: float = 0.0
    box: Box | None = None                  # None = the whole photo
    boxes: list[Box] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.guesses[0][0]


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def around(boxes: list[Box]) -> Box:
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def apart(boxes: list[Box]) -> list[Box]:
    """The boxes without those that lie mostly inside a larger one."""
    out: list[Box] = []
    for b in sorted(boxes, key=area, reverse=True):
        if all(overlap(b, o) < 0.5 * area(b) for o in out):
            out.append(b)
    return out


def pieces(food: Food) -> float:
    """How many pieces a usual serving has: 6 for "6 pieces", 1 for "1 bowl"."""
    n = re.match(r"(\d+) ", food.serving)
    return float(n[1]) if n else 1.0


class FoodLens:
    def __init__(self, folder: str | Path = "checkpoints", device: str | None = None, settings: Settings | None = None):
        folder = Path(folder)
        self.settings = settings or Settings()
        self.foods = load_foods()
        self.recognizer = FoodRecognizer(folder, device=device)
        self.detector = FoodDetector(str(folder / "detector.pt"), self.settings.detect)
        self.portion = PortionRegressor(str(folder / "portion_e8.pt"), device)

    def analyze(self, photo: Image.Image) -> list[Item]:
        photo = photo.convert("RGB")
        boxes, crops = self.find(photo)
        if not boxes:
            return []
        rows = self.recognizer.probabilities([photo, *crops])
        items = self.name(boxes, rows[0], rows[1:])
        self.weigh(photo, items)
        return items

    # 1. where is the food?
    def find(self, photo: Image.Image) -> tuple[list[Box], list[Image.Image]]:
        w, h = photo.size
        boxes, crops = [], []
        found = [d for d in self.detector.detect_and_crop(photo) if d.label != "dish"]      # "dish" = nothing found
        for d in sorted(found, key=lambda d: -d.confidence):
            box = (d.bbox[0] / w, d.bbox[1] / h, d.bbox[2] / w, d.bbox[3] / h)
            if area(box) >= self.settings.tiny and len(boxes) < 2 * self.settings.most:
                boxes.append(box)
                crops.append(d.image)
        return boxes, crops

    # 2. what is it?
    def name(self, boxes: list[Box], whole: torch.Tensor, rows: torch.Tensor) -> list[Item]:
        s, top = self.settings, self.recognizer.top
        label, sure = top(whole, 1)[0]
        everything = around(boxes)
        largest = max(range(len(boxes)), key=lambda i: area(boxes[i]))
        same = self.recognizer.labels[int(rows[largest].argmax())] == label
        # One dish: the photo as a whole has a clear name and nothing but its parts was found.
        if len(boxes) == 1 or (sure >= s.one_dish and (same or overlap(boxes[largest], everything) < 0.5 * area(everything))):
            p = (whole + rows[largest]) / 2 if len(boxes) == 1 or same else whole
            pieces_of_it = [b for b, r in zip(boxes, rows) if self.recognizer.labels[int(r.argmax())] == label]
            return [Item(top(p), box=None if area(everything) > 0.7 else everything, boxes=apart(pieces_of_it) or [everything])]

        items: list[Item] = []
        for i in sorted(range(len(boxes)), key=lambda i: -area(boxes[i])):
            box, guesses = boxes[i], top(rows[i])
            parent = next((it for it in items if any(overlap(box, b) >= s.inside * area(box) for b in it.boxes)), None)
            if parent and (guesses[0][1] < 0.5 or parent.guesses[0][1] >= guesses[0][1] or parent.label == guesses[0][0]):
                continue                                    # a part of a larger dish, such as the egg on ramen
            twin = next((it for it in items if it.label == guesses[0][0]), None)
            if twin:                                        # the same food again: one row with a larger amount
                twin.boxes.append(box)
                twin.guesses = max(twin.guesses, guesses, key=lambda g: g[0][1])
            else:
                items.append(Item(guesses, box=box, boxes=[box]))
        for it in items:
            it.box = around(it.boxes)
        return items[:s.most]

    # 3. how much is it?
    def weigh(self, photo: Image.Image, items: list[Item]) -> None:
        for it in items:
            food, n = self.foods[it.label], len(it.boxes)
            it.grams = food.grams * (max(n / pieces(food), 0.5) if n > 1 else 1)
        solid = [it for it in items if self.foods[it.label].kind != "drink"]
        if solid and self.portion.model is not None and self.settings.portion > 0:
            usual = sum(it.grams for it in solid)
            size = self.portion.predict_grams(photo) / usual
            factor = min(2.5, max(0.4, math.exp(self.settings.portion * math.log(size))))
            for it in solid:
                it.grams *= factor
        for it in items:
            step = 5 if it.grams >= 20 else 1
            it.grams = max(1, step * round(it.grams / step))
