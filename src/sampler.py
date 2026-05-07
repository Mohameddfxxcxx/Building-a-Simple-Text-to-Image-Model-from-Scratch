"""
DDIM sampler with classifier-free guidance.

* DDIM (Song et al., 2020) lets us generate images in ~50 steps instead of
  the 1000 used at training time, while keeping the same trained model.
* Classifier-free guidance (Ho & Salimans, 2021) interpolates between an
  unconditional pass and a text-conditioned pass. With `guidance_scale=3`
  we get noticeably stronger adherence to the prompt at modest extra cost.
"""
from __future__ import annotations
from typing import List

import torch

from src.diffusion import GaussianDiffusion


@torch.no_grad()
def ddim_sample(
    model: torch.nn.Module,
    diffusion: GaussianDiffusion,
    text_encoder: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    image_size: int,
    image_channels: int,
    device: str,
    sampling_steps: int = 50,
    guidance_scale: float = 3.0,
    eta: float = 0.0,
    seed: int | None = None,
) -> torch.Tensor:
    """
    Generate one image per prompt with DDIM and CFG.

    Returns a tensor in [-1, 1] of shape (len(prompts), C, H, W).
    """
    if seed is not None:
        # Local generator so we don't disturb the global RNG.
        gen = torch.Generator(device=device).manual_seed(seed)
    else:
        gen = None

    model.eval()
    text_encoder.eval()

    b = len(prompts)
    # ---- prepare conditional + unconditional text features ----
    cond_ids = tokenizer.encode_batch(prompts).to(device)
    # An empty prompt is our "null" token sequence for CFG.
    uncond_ids = tokenizer.encode_batch([""] * b).to(device)
    cond_tokens, cond_pooled, cond_mask = text_encoder(cond_ids)
    uncond_tokens, uncond_pooled, uncond_mask = text_encoder(uncond_ids)

    shape = (b, image_channels, image_size, image_size)
    x = torch.randn(shape, device=device, generator=gen)

    # Pick `sampling_steps` evenly-spaced timesteps from [0, T-1].
    step_indices = torch.linspace(
        diffusion.timesteps - 1, 0, sampling_steps, device=device
    ).long()

    for i, step in enumerate(step_indices):
        t = torch.full((b,), step.item(), device=device, dtype=torch.long)

        if guidance_scale != 1.0:
            # Two passes, one conditional, one unconditional, then interpolate.
            eps_cond = model(x, t, cond_tokens, cond_pooled, cond_mask)
            eps_uncond = model(x, t, uncond_tokens, uncond_pooled, uncond_mask)
            eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        else:
            eps = model(x, t, cond_tokens, cond_pooled, cond_mask)

        # DDIM update step.
        alpha_t = diffusion.alphas_cumprod[step]
        alpha_prev = (
            diffusion.alphas_cumprod[step_indices[i + 1]]
            if i + 1 < len(step_indices)
            else torch.tensor(1.0, device=device)
        )
        x0_pred = (x - (1 - alpha_t).sqrt() * eps) / alpha_t.sqrt()
        x0_pred = x0_pred.clamp(-1, 1)

        sigma = eta * ((1 - alpha_prev) / (1 - alpha_t)).sqrt() * (1 - alpha_t / alpha_prev).sqrt()
        dir_xt = (1 - alpha_prev - sigma ** 2).clamp(min=0).sqrt() * eps
        noise = torch.randn(shape, device=device, generator=gen) if eta > 0 else 0.0
        x = alpha_prev.sqrt() * x0_pred + dir_xt + sigma * noise

    return x.clamp(-1, 1)
