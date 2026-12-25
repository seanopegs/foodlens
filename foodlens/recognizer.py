"""E7: names the food in a photo, chosen from every food and drink on the list."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .vit import FoodViT


def unpack(weights: dict) -> dict[str, torch.Tensor]:
    """The file stores matrices as 8-bit integers with one scale per row. Turn them back into floats."""
    out = {}
    for name, w in weights.items():
        if isinstance(w, dict):
            q = w["int8"].float()
            w = q * w["scale"].view(-1, *[1] * (q.ndim - 1))
        out[name] = w.float()
    return out


class FoodRecognizer:
    """Compares the photo with one vector per food. The closest foods are the answer."""

    def __init__(self, folder: str | Path = "checkpoints", name: str = "recognizer", device: str | None = None):
        parts = sorted(Path(folder).glob(f"{name}_*.pt"))
        if not parts:
            raise FileNotFoundError(f"no {name}_*.pt in {folder}")
        weights = {}
        for p in parts:
            part = torch.load(p, map_location="cpu", weights_only=True)
            weights |= part["weights"]
        meta = part["meta"]
        if len(parts) != meta["parts"]:
            raise FileNotFoundError(f"{len(parts)} of {meta['parts']} recogniser files found in {folder}")
        weights = unpack(weights)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.labels: list[str] = [x for x in meta["labels"] if x != "not_food"]      # "not_food" is the last one
        self.size: int = meta["image_size"]
        self.scale = weights.pop("log_scale").exp().item() / meta["temperature"]
        self.foods = F.normalize(weights.pop("foods"), dim=-1).to(self.device)
        self.bias = weights.pop("bias", torch.zeros(len(meta["labels"]))).to(self.device) / meta["temperature"]
        self.vit = FoodViT(image_size=self.size, patch=meta["patch"])
        self.vit.load_state_dict({k.removeprefix("vit."): v for k, v in weights.items()})
        self.vit.to(self.device).eval()

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        x = image.convert("RGB").resize((self.size, self.size), Image.BICUBIC, reducing_gap=3.0)
        return torch.from_numpy(np.asarray(x, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Similarity between every photo and every food, minus the head start of foods with many training photos."""
        return self.scale * self.vit(x) @ self.foods.T + self.bias

    @torch.inference_mode()
    def probabilities(self, images: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        """Probability of every food (one row per photo), and that the photo shows no food at all."""
        x = torch.stack([self._tensor(im) for im in images]).to(self.device)
        p = self.scores(x).softmax(-1).cpu()
        foods, rest = p[:, :len(self.labels)], p[:, len(self.labels):].sum(1)
        return foods / foods.sum(1, keepdim=True), rest

    def top(self, row: torch.Tensor, k: int = 3) -> list[tuple[str, float]]:
        p, i = row.topk(k)
        return [(self.labels[j], v) for j, v in zip(i.tolist(), p.tolist())]

    def predict(self, image: Image.Image, k: int = 3) -> list[tuple[str, float]]:
        return self.top(self.probabilities([image])[0][0], k)
