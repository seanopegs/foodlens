"""Build the two nutrition tables of the app.

* foods.csv: nutrition per 100 g and a typical serving for every food that the app can recognise.
* more_foods.csv: everything else in the two sources, for the search box.

Usage:
    python nutrition/build_foods.py <FNDDS csv folder> <TKPI csv file>

Sources
* USDA FNDDS 2021-2023 (public domain): "Survey (FNDDS)" CSV release 2024-10-31 from
  https://fdc.nal.usda.gov/download-datasets
* TKPI, the Indonesian food composition table of the Ministry of Health, as published in
  https://huggingface.co/datasets/ichsanulamal/panganku-indonesian-food-nutrition (CC BY 4.0)

labels.csv lists the foods. Its `sources` column names one or more items with their weight in
one serving, for example "TKPI:AP001=180 + FNDDS:2707158=55 + WATER=20". The serving weight is
the sum of the parts and the values per 100 g follow from it.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ("kcal", "protein", "carbs", "fat", "fiber", "sugar", "sodium")
FNDDS = {"208": "kcal", "1008": "kcal", "203": "protein", "1003": "protein", "205": "carbs", "1005": "carbs",
         "204": "fat", "1004": "fat", "291": "fiber", "1079": "fiber", "269": "sugar", "2000": "sugar",
         "307": "sodium", "1093": "sodium"}
TKPI = {"kcal": "Energy", "protein": "Protein", "carbs": "CHO", "fat": "Fat", "fiber": "Fibre", "sodium": "Na"}
COLUMNS = ("label,nama,name_en,jenis,kategori,sumber,kode_sumber,porsi,porsi_g,kkal_100g,protein_100g,karbo_100g,"
           "lemak_100g,serat_100g,gula_100g,natrium_mg_100g,kecocokan,sinonim").split(",")


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_fndds(folder: Path, wanted: set[str]) -> dict[str, dict]:
    foods = {r["fdc_id"]: {"name": r["description"]} for r in rows(folder / "food.csv") if r["fdc_id"] in wanted}
    with open(folder / "food_nutrient.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fdc_id"] in foods and r["nutrient_id"] in FNDDS:
                foods[r["fdc_id"]][FNDDS[r["nutrient_id"]]] = float(r["amount"])
    return foods


def load_tkpi(path: Path, wanted: set[str]) -> dict[str, dict]:
    out = {}
    for r in rows(path):
        if r["Kode"] in wanted:
            values = {k: float(r[c]) if r[c] not in ("", None) else None for k, c in TKPI.items()}
            # a macronutrient that was not analysed follows from the energy value (4-4-9 rule)
            share = {"protein": 4, "carbs": 4, "fat": 9}
            missing = [k for k in share if values[k] is None]
            for k in missing:
                rest = values["kcal"] - sum(share[m] * (values[m] or 0) for m in share if m != k)
                values[k] = max(0.0, rest / share[k]) if len(missing) == 1 else 0.0
            if missing and len(wanted) < 1000:
                print(f"TKPI {r['Kode']} {r['Nama']}: {', '.join(missing)} not analysed, derived from energy")
            out[r["Kode"]] = {"name": r["Nama"], **values}
    return out


def parse(sources: str) -> list[tuple[str, str, float]]:
    parts = []
    for p in sources.split(" + "):
        ref, grams = p.rsplit("=", 1)
        table, _, code = ref.partition(":")
        parts.append((table, code, float(grams)))
    return parts


def portions(folder: Path) -> dict[str, float]:
    """The weight that FNDDS uses when somebody does not say how much they ate."""
    out: dict[str, float] = {}
    for r in rows(folder / "food_portion.csv"):
        grams = float(r["gram_weight"] or 0)
        if grams > 0 and (r["fdc_id"] not in out or r["portion_description"] == "Quantity not specified"):
            out[r["fdc_id"]] = grams
    return out


def more_foods(folder: Path, tkpi_csv: Path, used: set[tuple[str, str]]) -> None:
    """Every food of FNDDS and TKPI that foods.csv does not have, without baby food."""
    names = {r["wweia_food_category"]: r["wweia_food_category_description"] for r in rows(folder / "wweia_food_category.csv")}
    baby = {r["fdc_id"] for r in rows(folder / "survey_fndds_food.csv")
            if names.get(r["wweia_category_number"], "").startswith(("Baby", "Formula", "Human milk"))}
    usual, out = portions(folder), []
    everything = {r["fdc_id"] for r in rows(folder / "food.csv")} - baby
    for code, f in load_fndds(folder, everything).items():
        if ("FNDDS", code) not in used and "kcal" in f:
            out.append([f"fndds_{code}", "", f["name"], "FNDDS", round(usual.get(code, 100)), f])
    for code, f in load_tkpi(tkpi_csv, {r["Kode"] for r in rows(tkpi_csv) if r["Energy"]}).items():
        energy = 4 * f["protein"] + 4 * f["carbs"] + 9 * f["fat"]
        if ("TKPI", code) not in used and abs(energy - f["kcal"]) <= max(25, 0.3 * f["kcal"]):      # the rest has typing errors
            nama, _, english = f["name"].partition(" (")
            out.append([f"tkpi_{code}", nama.strip(), english.rstrip(") ").strip(), "TKPI", "", f])
    with open(HERE / "more_foods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("label,nama,name_en,sumber,porsi_g,kkal_100g,protein_100g,karbo_100g,lemak_100g,serat_100g,natrium_mg_100g".split(","))
        w.writerows([*row, *("" if v.get(k) is None else round(v[k], 1) for k in ("kcal", "protein", "carbs", "fat", "fiber", "sodium"))]
                    for *row, v in sorted(out, key=lambda r: r[0]))
    print(f"wrote more_foods.csv: {sum(r[3] == 'FNDDS' for r in out)} foods from FNDDS, {sum(r[3] == 'TKPI' for r in out)} from TKPI")


def main(fndds_dir: str, tkpi_csv: str) -> None:
    labels = rows(HERE / "labels.csv")
    recipes = {r["label"]: parse(r["sources"]) for r in labels}
    want = lambda t: {code for parts in recipes.values() for table, code, _ in parts if table == t}
    tables = {"FNDDS": load_fndds(Path(fndds_dir), want("FNDDS")), "TKPI": load_tkpi(Path(tkpi_csv), want("TKPI"))}
    for t in tables:
        if missing := want(t) - set(tables[t]):
            raise SystemExit(f"{t} codes not found: {sorted(missing)}")

    out, suspicious = [], []
    for r in labels:
        parts = recipes[r["label"]]
        grams = sum(g for *_, g in parts)
        # a nutrient stays empty when one of the parts has no value for it
        total: dict[str, float | None] = dict.fromkeys(KEYS, 0.0)
        for table, code, g in parts:
            for k in KEYS:
                v = 0.0 if table == "WATER" else tables[table][code].get(k)
                total[k] = None if v is None or total[k] is None else total[k] + v * g / 100
        per100 = {k: None if v is None else round(v / grams * 100, 1) for k, v in total.items()}
        energy = 4 * per100["protein"] + 4 * per100["carbs"] + 9 * per100["fat"]
        if r["group"] != "Alcoholic" and abs(energy - per100["kcal"]) > max(25, 0.25 * per100["kcal"]):
            suspicious.append(f"{r['label']}: {per100['kcal']} kcal, {energy:.0f} from macros")
        used = [(t, c) for t, c, _ in parts if t != "WATER"]
        cell = lambda k: "" if per100[k] is None else per100[k]
        out.append([r["label"], r["name_id"], r["name_en"], r["kind"], r["group"],
                    "+".join(dict.fromkeys(t for t, _ in used)), r["sources"], r["serving"], round(grams),
                    *(cell(k) for k in KEYS), r["match"], r["synonyms"]])
    with open(HERE / "foods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(out)
    print(f"wrote foods.csv: {len(out)} labels, {sum(r['kind'] == 'drink' for r in labels)} drinks")
    print(f"energy does not match the macros ({len(suspicious)}):", *suspicious, sep="\n  ")
    more_foods(Path(fndds_dir), Path(tkpi_csv), {(parts[0][0], parts[0][1]) for r in labels if r["match"] == "exact" and len(parts := recipes[r["label"]]) == 1})


if __name__ == "__main__":
    main(*sys.argv[1:3])
