"""The food list: names, typical servings and nutrition per 100 g (nutrition/foods.csv)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).resolve().parent.parent / "nutrition" / "foods.csv"
NUTRIENTS = {"kcal": "kkal_100g", "protein": "protein_100g", "carbs": "karbo_100g", "fat": "lemak_100g",
             "fiber": "serat_100g", "sodium": "natrium_mg_100g"}


@dataclass(frozen=True)
class Food:
    label: str
    name: str           # English
    nama: str           # Indonesian
    kind: str           # food, drink or extra
    group: str
    serving: str        # "1 plate"
    grams: float        # weight of that serving
    per100: dict        # nutrient -> amount per 100 g, None when the source has no value
    source: str         # FNDDS, TKPI or both
    match: str          # exact, recipe, composite or closest
    synonyms: str

    def nutrition(self, grams: float) -> dict:
        return {k: None if v is None else v * grams / 100 for k, v in self.per100.items()}


@lru_cache(maxsize=1)
def load_foods() -> dict[str, Food]:
    foods = {}
    with open(TABLE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            per100 = {k: float(r[c]) if r[c] else None for k, c in NUTRIENTS.items()}
            foods[r["label"]] = Food(r["label"], r["name_en"], r["nama"], r["jenis"], r["kategori"], r["porsi"],
                                     float(r["porsi_g"]), per100, r["sumber"], r["kecocokan"], r["sinonim"])
    return foods
