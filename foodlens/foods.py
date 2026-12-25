"""The food list: names, typical servings and nutrition per 100 g.

nutrition/foods.csv has the foods that the app recognises. nutrition/more_foods.csv has all other foods
of the two official tables; people find them with the search box.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

TABLES = Path(__file__).resolve().parent.parent / "nutrition"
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
    with open(TABLES / "foods.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            foods[r["label"]] = Food(r["label"], r["name_en"], r["nama"], r["jenis"], r["kategori"], r["porsi"],
                                     float(r["porsi_g"]), per_100_g(r), r["sumber"], r["kecocokan"], r["sinonim"])
    return foods


def load_more() -> list[Food]:
    """The rest of the tables. The names are only in English (FNDDS) or mostly in Indonesian (TKPI)."""
    with open(TABLES / "more_foods.csv", encoding="utf-8") as f:
        return [Food(r["label"], r["name_en"] or r["nama"], r["nama"] or r["name_en"], "food", "", "1 portion" if r["porsi_g"] else "100 g",
                     float(r["porsi_g"] or 100), per_100_g(r), r["sumber"], "exact", "") for r in csv.DictReader(f)]


def per_100_g(row: dict) -> dict:
    return {k: float(row[c]) if row[c] else None for k, c in NUTRIENTS.items()}
