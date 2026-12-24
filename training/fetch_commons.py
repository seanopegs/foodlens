"""Pack the Wikimedia Commons photos listed in commons_photos.csv for the recogniser (E7).

Many Indonesian dishes and drinks are missing in the public datasets. These photos were looked
at one by one, and the list names the author and the licence of each of them. The result has the
same format as the output of prepare_photos.py.

    python training/fetch_commons.py OUTPUT_FOLDER
"""
from __future__ import annotations

import csv
import sys
import time
import urllib.request
from pathlib import Path

from prepare_photos import fraction, pack

LIST = Path(__file__).resolve().parent / "commons_photos.csv"
AGENT = {"User-Agent": "food-photo-collector/1.0 (educational use, non-commercial)"}


def download(url: str) -> bytes:
    for wait in (5, 30, 120, 600):          # be patient when the server asks for a break
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=30).read()
            time.sleep(0.5)
            return data
        except OSError as error:
            time.sleep(int((getattr(error, "headers", None) or {}).get("Retry-After") or wait))
    raise SystemExit(f"could not download {url}")


def main(out: Path, cache: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows, offset = [], 0
    with open(out / "commons.bin", "wb") as f:
        for r in csv.DictReader(open(LIST, encoding="utf-8")):
            local = cache / r["label"] / r["title"] if cache else None
            photo = pack(local.read_bytes() if local and local.exists() else download(r["preview"]))
            if photo is None:
                continue
            f.write(photo[0])
            u = fraction(r["author"])       # all photos of one author go to the same split
            split = "test" if u < 0.10 else "val" if u < 0.20 else "train"
            rows.append(["commons", offset, len(photo[0]), r["label"], "commons", r["label"], split, f"{photo[1]:016x}", "commons/" + r["title"]])
            offset += len(photo[0])
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("part,offset,size,label,source,class,split,dhash,key".split(","))
        w.writerows(rows)
    print(len(rows), "photos,", round(offset / 1e6), "MB,", {s: sum(r[6] == s for r in rows) for s in ("train", "val", "test")})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
