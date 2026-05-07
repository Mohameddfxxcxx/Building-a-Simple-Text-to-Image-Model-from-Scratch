"""
DDPM forward (noising) process and training loss.

Closely follows Ho et al., "Denoising Diffusion Probabilistic Models", 2020,
with the cosine schedule from Nichol & Dhariwal, 2021. We predict the noise
epsilon (the "v_prediction" / x0 variants weren't necessary for our quality
target).
"""
from __future__ import annotations
import math

import torch
import torch.nn.functional as F


def linear_beta_schedule(timesteps: int, beta_start: float, beta_end: float):
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    """Nichol & Dhariwal cosine schedule — empirically better at low resolutions."""
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos(((t + s) / (1 + s)) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(min=0.0001, max=0.999)


class GaussianDiffusion:
    """
    Holds the noise schedule and exposes:
      - q_sample(x_0, t)  : forward diffusion
      - loss(model, x_0, ...) : training objective
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "cosine",
        device: str = "cpu",
    ):
        if schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        self.timesteps = timesteps
        self.device = device

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Pre-compute every quantity the sampler / loss needs and stash on device.
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alphas_cumprod = alphas_cumprod.to(device)
        self.alphas_cumprod_prev = alphas_cumprod_prev.to(device)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod).to(device)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod).to(device)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1).to(device)
        # posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        ).to(device)
        self.posterior_log_variance_clipped = torch.log(
            self.posterior_variance.clamp(min=1e-20)
        )
        self.posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        ).to(device)
        self.posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        ).to(device)

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
        out = a.gather(0, t).float()
        return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        """Sample x_t given x_0 (closed-form forward noising)."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_omac = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_ac * x_0 + sqrt_omac * noise

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor):
        sqrt_recip = self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        sqrt_recipm1 = self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return sqrt_recip * x_t - sqrt_recipm1 * eps

    def p_loss(
        self,
        model,
        x_0: torch.Tensor,
        text_tokens: torch.Tensor,
        text_pooled: torch.Tensor,
        text_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Standard DDPM noise-prediction loss. We pick a random t per sample,
        sample x_t = q(x_t | x_0), and ask the model to predict the noise.
        """
        b = x_0.size(0)
        t = torch.randint(0, self.timesteps, (b,), device=x_0.device)
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, noise=noise)
        pred_noise = model(x_t, t, text_tokens, text_pooled, text_pad_mask)
        return F.mse_loss(pred_noise, noise)
