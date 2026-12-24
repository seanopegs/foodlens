"""How well a classifier copes with the photo problems real users run into.

Every condition is applied to the full test photo before the normal preprocessing, so the
model sees what it would see if somebody uploaded a photo with that problem.
"""
from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


def _dark(im, rng):
    return ImageEnhance.Brightness(im).enhance(0.35)


def _bright(im, rng):
    return ImageEnhance.Brightness(im).enhance(1.9)


def _warm_light(im, rng):
    scaled = np.asarray(im, dtype=np.float32) * np.array([1.15, 0.90, 0.55], dtype=np.float32)
    return Image.fromarray(scaled.clip(0, 255).astype(np.uint8))


def _blur(im, rng):
    return im.filter(ImageFilter.GaussianBlur(min(im.size) * 0.015))


def _noise(im, rng):
    noisy = np.asarray(im, dtype=np.float32) + rng.normal(0, 0.12 * 255, (im.height, im.width, 3))
    return Image.fromarray(noisy.clip(0, 255).astype(np.uint8))


def _jpeg(im, rng):
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=8)
    return Image.open(buffer).convert("RGB")


def _tilted(im, rng):
    return im.rotate(45, resample=Image.BILINEAR, expand=False, fillcolor=(128, 128, 128))


def _far_away(im, rng):
    """The dish fills only a quarter of the frame, on a plain table colour."""
    canvas = Image.new("RGB", im.size, (170, 160, 150))
    small = im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BILINEAR)
    canvas.paste(small, ((im.width - small.width) // 2, (im.height - small.height) // 2))
    return canvas


def _covered(im, rng):
    """A grey patch hides a quarter of the photo."""
    out = im.copy()
    w, h = im.width // 2, im.height // 2
    x, y = int(rng.integers(0, im.width - w + 1)), int(rng.integers(0, im.height - h + 1))
    out.paste((128, 128, 128), (x, y, x + w, y + h))
    return out


CONDITIONS = {
    "Clean photo": lambda im, rng: im,
    "Dark": _dark,
    "Overexposed": _bright,
    "Warm light": _warm_light,
    "Out of focus": _blur,
    "Sensor noise": _noise,
    "Heavy JPEG": _jpeg,
    "Tilted 45°": _tilted,
    "Taken from far away": _far_away,
    "Partly covered": _covered,
}


class _Conditioned(Dataset):
    def __init__(self, samples, transform, condition: str):
        self.samples, self.transform, self.condition = samples, transform, condition

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        image, label = self.samples[i]
        rng = np.random.default_rng(i)  # the same noise and patch for every model
        return self.transform(CONDITIONS[self.condition](image, rng)), label


class HFSamples:
    """(PIL image, label) pairs from a Hugging Face split, ``per_class`` photos of each class."""

    def __init__(self, hf_split, per_class: int):
        seen, self.idx = {}, []
        for i, label in enumerate(hf_split["label"]):
            if seen.get(label, 0) < per_class:
                seen[label] = seen.get(label, 0) + 1
                self.idx.append(i)
        self.split = hf_split

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        item = self.split[self.idx[i]]
        return item["image"].convert("RGB"), item["label"]


@torch.inference_mode()
def accuracy_by_condition(models: dict, samples, transform, device, batch_size: int = 128,
                          num_workers: int = 4, conditions=None) -> dict[str, dict[str, float]]:
    """Accuracy of every model under every condition: ``{condition: {model name: accuracy}}``."""
    results = {}
    for name in conditions or CONDITIONS:
        loader = DataLoader(_Conditioned(samples, transform, name), batch_size=batch_size,
                            num_workers=num_workers, pin_memory=device.type == "cuda")
        correct, seen = dict.fromkeys(models, 0), 0
        for x, y in tqdm(loader, desc=name, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device)
            seen += len(y)
            for key, model in models.items():
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    correct[key] += int((model(x).argmax(1) == y).sum())
        results[name] = {key: value / seen for key, value in correct.items()}
    return results


def training_memory_mb(model, device, batch_size: int = 32, img_size: int = 224) -> float:
    """Peak GPU memory of one mixed-precision training step."""
    if device.type != "cuda":
        return float("nan")
    model = model.to(device).train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(x).float().logsumexp(1).mean()
    loss.backward()
    model.zero_grad(set_to_none=True)
    return torch.cuda.max_memory_allocated(device) / 2**20
