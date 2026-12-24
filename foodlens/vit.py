"""Vision Transformer (ViT-B/16) of the food recogniser, written out in plain PyTorch.

The layers follow the image encoder of SigLIP 2 (Tschannen et al., 2025), so its pretrained
weights can be loaded with `load_siglip_weights`. An image becomes 14 x 14 patches of 16 pixels,
12 transformer blocks let the patches exchange information, and attention pooling turns them
into one vector of 768 numbers. That vector is compared with one vector per food name.
"""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from torch import nn

IMAGE_SIZE, PATCH, WIDTH, DEPTH, HEADS, MLP_WIDTH = 224, 16, 768, 12, 12, 3072
MEAN = STD = 0.5  # pixels are scaled to -1 .. 1


class Attention(nn.Module):
    """Multi-head attention: every query looks at all patches and takes a weighted mean."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, q: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        n, _, c = q.shape
        split = lambda t: t.view(n, -1, self.heads, c // self.heads).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.query(q)), split(self.key(x)), split(self.value(x)))
        return self.out(y.transpose(1, 2).reshape(n, -1, c))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def drop_path(x: torch.Tensor, p: float) -> torch.Tensor:
    """Skip a residual branch for random photos of the batch (stochastic depth)."""
    keep = torch.rand(len(x), 1, 1, device=x.device) >= p
    return x * keep / (1 - p)


class Block(nn.Module):
    """Pre-norm transformer block: attention and an MLP, each with a residual connection."""

    def __init__(self, width: int, heads: int, hidden: int, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attn = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = MLP(width, hidden)
        self.drop = drop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = (lambda t: drop_path(t, self.drop)) if self.training and self.drop else (lambda t: t)
        h = self.norm1(x)
        x = x + skip(self.attn(h, h))
        return x + skip(self.mlp(self.norm2(x)))


class AttentionPool(nn.Module):
    """One learned query collects the information of all patches."""

    def __init__(self, width: int, heads: int, hidden: int):
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1, 1, width))
        self.attn = Attention(width, heads)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = MLP(width, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn(self.probe.expand(len(x), -1, -1), x)
        return (h + self.mlp(self.norm(h)))[:, 0]


class FoodViT(nn.Module):
    """Image (N x 3 x 224 x 224, values -1 .. 1) -> unit vector per image (N x 768)."""

    def __init__(self, drop: float = 0.0):
        super().__init__()
        self.patches = nn.Conv2d(3, WIDTH, PATCH, stride=PATCH)
        self.position = nn.Parameter(torch.zeros(1, (IMAGE_SIZE // PATCH) ** 2, WIDTH))
        rates = [drop * i / (DEPTH - 1) for i in range(DEPTH)]
        self.blocks = nn.ModuleList(Block(WIDTH, HEADS, MLP_WIDTH, r) for r in rates)
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.pool = AttentionPool(WIDTH, HEADS, MLP_WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patches(x).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            x = block(x)
        return F.normalize(self.pool(self.norm(x)).float(), dim=-1)


def siglip_to_foodvit(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename the image-encoder weights of a Hugging Face SigLIP checkpoint."""
    names = [
        (r"^vision_model\.embeddings\.patch_embedding\.", "patches."),
        (r"^vision_model\.embeddings\.position_embedding\.weight$", "position"),
        (r"^vision_model\.post_layernorm\.", "norm."),
        (r"^vision_model\.head\.probe$", "pool.probe"),
        (r"^vision_model\.head\.layernorm\.", "pool.norm."),
        (r"^vision_model\.head\.mlp\.", "pool.mlp."),
        (r"^vision_model\.head\.attention\.out_proj\.", "pool.attn.out."),
        (r"^vision_model\.encoder\.layers\.(\d+)\.layer_norm(\d)\.", r"blocks.\1.norm\2."),
        (r"^vision_model\.encoder\.layers\.(\d+)\.mlp\.", r"blocks.\1.mlp."),
        (r"^vision_model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.", r"blocks.\1.attn.query."),
        (r"^vision_model\.encoder\.layers\.(\d+)\.self_attn\.k_proj\.", r"blocks.\1.attn.key."),
        (r"^vision_model\.encoder\.layers\.(\d+)\.self_attn\.v_proj\.", r"blocks.\1.attn.value."),
        (r"^vision_model\.encoder\.layers\.(\d+)\.self_attn\.out_proj\.", r"blocks.\1.attn.out."),
    ]
    out = {}
    for key, value in state.items():
        if not key.startswith("vision_model."):
            continue
        if key.startswith("vision_model.head.attention.in_proj_"):  # query, key and value in one matrix
            kind = key.rsplit("_", 1)[1]
            for name, part in zip(("query", "key", "value"), value.chunk(3)):
                out[f"pool.attn.{name}.{kind}"] = part.clone()
            continue
        for pattern, new in names:
            renamed, hits = re.subn(pattern, new, key)
            if hits:
                out[renamed] = value[None] if renamed == "position" else value
                break
        else:
            raise KeyError(f"unknown SigLIP weight: {key}")
    return out


def load_siglip_weights(model: FoodViT, path: str) -> FoodViT:
    from safetensors.torch import load_file

    model.load_state_dict(siglip_to_foodvit(load_file(path)))
    return model
