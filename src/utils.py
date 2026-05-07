"""
Shared helpers: deterministic seeding, EMA weight tracking, image grid
construction for periodic visualizations, and a tiny JSON logger.
"""
from __future__ import annotations
import json
import math
import random
from copy import deepcopy
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image


def set_seed(seed: int) -> None:
    """Make random / numpy / torch reproducible across CPU + CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EMA:
    """
    Exponential moving average of model weights, with warm-up.

    Diffusion models reliably produce sharper, more coherent samples when
    inference uses an EMA copy of the weights rather than the raw training
    weights. We keep a shadow model on the same device and update it after
    every optimizer step.

    Warm-up: with a target decay of 0.9999 and only a few thousand steps,
    the shadow stays close to the random initialization for most of training
    (0.9999^2000 ≈ 0.82). We instead use the standard schedule from
    Karras et al. — `effective_decay = min(target_decay, (step + 1) / (step + 10))`
    — which starts near 0.1 and ramps smoothly toward `target_decay`,
    so even short training runs produce a useful shadow.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.step = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.data.mul_(d).add_(p.data, alpha=1 - d)
        # Buffers (e.g. running stats) are copied directly.
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.data.copy_(p.data)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, sd):
        self.shadow.load_state_dict(sd)


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] tensor back to [0, 1] for display/saving."""
    return (x.clamp(-1, 1) + 1) / 2


def make_grid(images: torch.Tensor, nrow: int | None = None) -> Image.Image:
    """
    Stitch a batch of images (B, C, H, W) in [-1, 1] into a single PIL grid.
    Avoids the torchvision.utils.make_grid dependency to keep things explicit.
    """
    images = denormalize(images.detach().cpu())
    b, c, h, w = images.shape
    nrow = nrow or int(math.ceil(math.sqrt(b)))
    ncol = int(math.ceil(b / nrow))
    canvas = torch.zeros(c, ncol * h, nrow * w)
    for idx in range(b):
        r, q = divmod(idx, nrow)
        canvas[:, r * h:(r + 1) * h, q * w:(q + 1) * w] = images[idx]
    arr = (canvas.permute(1, 2, 0).numpy() * 255).astype("uint8")
    if c == 1:
        arr = arr.squeeze(-1)
    return Image.fromarray(arr)


def save_image(tensor: torch.Tensor, path: Path | str) -> None:
    """Save a single image tensor (C, H, W) in [-1, 1] to disk."""
    img = denormalize(tensor.detach().cpu())
    arr = (img.permute(1, 2, 0).numpy() * 255).astype("uint8")
    if arr.shape[-1] == 1:
        arr = arr.squeeze(-1)
    Image.fromarray(arr).save(str(path))


class JsonLogger:
    """Append-only JSONL logger — easy to plot or grep later."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("a", encoding="utf-8")

    def log(self, **kwargs) -> None:
        self.f.write(json.dumps(kwargs) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def chunked(iterable: Iterable, size: int):
    """Yield successive *size* sized chunks from *iterable*."""
    buf = []
    for item in iterable:
        buf.append(item)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf
