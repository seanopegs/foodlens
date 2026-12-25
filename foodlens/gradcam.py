"""Grad-CAM (Selvaraju et al., 2017): which part of a photo is an answer based on?"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gradcam(model: torch.nn.Module, x: torch.Tensor, class_index: int) -> torch.Tensor:
    """A map from 0 (not used) to 1 in the size of the photo; x is one preprocessed photo (1, 3, H, W)."""
    kept = {}
    hook = model.features.register_forward_hook(lambda module, args, out: kept.update(features=out))
    try:
        with torch.enable_grad():
            score = model(x.detach().requires_grad_())[0, class_index]
    finally:
        hook.remove()
    features = kept["features"]
    gradient, = torch.autograd.grad(score, features)
    weight = gradient.mean((2, 3), keepdim=True)            # how much each channel raises the score
    heat = (weight * features).sum(1, keepdim=True).relu()
    heat = F.interpolate(heat, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    return (heat / heat.max().clamp(min=1e-9)).detach().cpu()
