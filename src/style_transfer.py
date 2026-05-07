"""
Bonus: zero-shot style transfer via SDEdit-style image-to-image.

Given a source image and a new text prompt, we noise the source up to
some intermediate timestep `t_start` and then run the denoising loop
from there, conditioned on the new prompt. The model preserves the
overall structure of the source while shifting its style/content toward
the target prompt — a form of style transfer that emerges naturally
from the diffusion model with no extra training.

Key knob: `strength` in [0, 1]
   * 0.0 = identity (no change)
   * 1.0 = full re-generation (ignores the source)
   * 0.4–0.7 is the sweet spot for "same shape, new style".
"""
from __future__ import annotations
from typing import List

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

from src.diffusion import GaussianDiffusion


def _load_and_preprocess(image: Image.Image | str, image_size: int) -> torch.Tensor:
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    transform = T.Compose([
        T.Resize(image_size),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize([0.5] * 3, [0.5] * 3),
    ])
    return transform(image).unsqueeze(0)


@torch.no_grad()
def style_transfer(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    text_encoder: torch.nn.Module,
    tokenizer,
    source_image: Image.Image | str,
    prompts: List[str],
    image_size: int,
    image_channels: int,
    device: str,
    strength: float = 0.55,
    sampling_steps: int = 50,
    guidance_scale: float = 3.0,
) -> torch.Tensor:
    """
    Returns (len(prompts), C, H, W) tensor in [-1, 1] — one re-styled image
    per prompt, all anchored on the same source image.
    """
    assert 0.0 <= strength <= 1.0
    model.eval()
    text_encoder.eval()

    src = _load_and_preprocess(source_image, image_size).to(device)
    if image_channels == 1:
        src = src.mean(dim=1, keepdim=True)
    b = len(prompts)
    src = src.expand(b, -1, -1, -1).contiguous()

    # Pick the intermediate timestep to start denoising from.
    t_start = int(diffusion.timesteps * strength) - 1
    t_start = max(t_start, 0)

    # --- forward-noise the source up to t_start ---
    t_init = torch.full((b,), t_start, device=device, dtype=torch.long)
    x = diffusion.q_sample(src, t_init)

    # --- text features (cond and uncond for CFG) ---
    cond_ids = tokenizer.encode_batch(prompts).to(device)
    uncond_ids = tokenizer.encode_batch([""] * b).to(device)
    cond_tokens, cond_pooled, cond_mask = text_encoder(cond_ids)
    uncond_tokens, uncond_pooled, uncond_mask = text_encoder(uncond_ids)

    # Subset of the DDIM trajectory from t_start back to 0.
    n_steps = max(1, int(sampling_steps * strength))
    step_indices = torch.linspace(t_start, 0, n_steps, device=device).long()

    for i, step in enumerate(step_indices):
        t = torch.full((b,), step.item(), device=device, dtype=torch.long)

        eps_cond = model(x, t, cond_tokens, cond_pooled, cond_mask)
        eps_uncond = model(x, t, uncond_tokens, uncond_pooled, uncond_mask)
        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

        alpha_t = diffusion.alphas_cumprod[step]
        alpha_prev = (
            diffusion.alphas_cumprod[step_indices[i + 1]]
            if i + 1 < len(step_indices)
            else torch.tensor(1.0, device=device)
        )
        x0_pred = (x - (1 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
        x0_pred = x0_pred.clamp(-1, 1)
        dir_xt = (1 - alpha_prev).clamp(min=0).sqrt() * eps
        x = alpha_prev.sqrt() * x0_pred + dir_xt

    return x.clamp(-1, 1)
