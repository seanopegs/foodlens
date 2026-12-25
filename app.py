"""FoodLens: a photo of a meal in, its calories and nutrition out.

Start it with `python app.py`, or double-click run_app.bat on Windows.
"""
from __future__ import annotations

import argparse
import io
import os
import socket
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from foodlens.foods import Food, load_foods, load_more

os.environ.setdefault("YOLO_OFFLINE", "true")      # nothing leaves this computer, not even usage statistics
os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # and no package is installed behind your back

HERE = Path(__file__).resolve().parent
MAX_BYTES = 20 * 1024 * 1024
MAX_SIDE = 1600
Image.MAX_IMAGE_PIXELS = 60_000_000

lens = None
one_at_a_time = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models before the first visitor arrives."""
    global lens
    from foodlens.pipeline import FoodLens
    lens = FoodLens(app.state.models)
    lens.analyze(Image.new("RGB", (640, 480), "white"))      # the first run is slow, so do it now
    print(f"FoodLens is ready at {app.state.address} (press Ctrl+C to stop)", flush=True)
    if app.state.open_browser:
        webbrowser.open(app.state.address)
    yield


app = FastAPI(title="FoodLens", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.state.open_browser = False
app.state.address = "http://localhost:8000"
app.state.models = HERE / "checkpoints"


def card(f: Food) -> dict:
    return {"id": f.label, "name": f.name, "nama": f.nama, "kind": f.kind, "serving": f.serving, "g": f.grams,
            "n": f.per100, "synonyms": f.synonyms, "source": f.source}


@app.get("/api/foods")
def foods() -> list[dict]:
    """Every food and drink that the app recognises, for the label and the search box."""
    return [card(f) for f in load_foods().values()]


@app.get("/api/foods/more")
def more_foods() -> list[dict]:
    """All other foods of the two nutrition tables, only for the search box."""
    return [card(f) for f in load_more()]


@app.post("/api/analyze")
def analyze(photo: UploadFile = File()) -> dict:
    """Find the foods on a photo. The photo stays in memory and is never stored."""
    data = photo.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The photo is larger than 20 MB.")
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(415, "This file is not a photo.") from None
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    with one_at_a_time:
        items = lens.analyze(image)
    return {"items": [{"g": it.grams, "box": it.box, "guesses": [{"id": i, "p": round(p, 4)} for i, p in it.guesses]}
                      for it in items],
            "usual": round(1 - lens.settings.portion, 2)}


app.mount("/", StaticFiles(directory=HERE / "web", html=True), name="web")


def local_address() -> str:
    """The address of this computer in the Wi-Fi."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))         # sends nothing, it only chooses the network card
        return s.getsockname()[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open the app from a phone on the same Wi-Fi")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--models", type=Path, default=app.state.models, help="folder with the trained networks")
    args = parser.parse_args()
    if not (args.models / "detector.pt").exists() or not any(args.models.glob("recognizer_*.pt")):
        sys.exit(f"The trained networks are missing in {args.models}. Download the whole repository again.")
    app.state.models = args.models
    app.state.address = f"http://localhost:{args.port}"
    app.state.open_browser = not args.no_browser
    print("Loading the models, this can take a minute ...", flush=True)
    if args.host == "0.0.0.0":
        print(f"On a phone in the same Wi-Fi: http://{local_address()}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
