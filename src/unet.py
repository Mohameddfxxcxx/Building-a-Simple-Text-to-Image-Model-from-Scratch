"""
Conditional UNet for the diffusion model.

Conditioning sources:
  1. Diffusion timestep `t`  -> sinusoidal embed -> MLP -> per-block scale/shift.
  2. Pooled text vector      -> MLP -> added to the time embedding.
  3. Per-token text features -> CROSS-ATTENTION at attention-resolution stages.

Architecture:
    Down: ResBlock x N (+ optional self/cross-attention) — 32 -> 16 -> 8 -> 4
    Mid:  ResBlock + self-attn + cross-attn + ResBlock
    Up:   reverse of down, with skip connections concatenated

The cross-attention bonus is implemented as a `CrossAttentionBlock` that
attends from spatial features (queries) to text tokens (keys/values), with
the text PAD mask propagated so empty positions are ignored.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Time embedding
# ---------------------------------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def norm(channels: int) -> nn.Module:
    # GroupNorm with 32 groups is the diffusion-community default. When
    # `channels` isn't divisible by 32 (e.g. base_channels=48), fall back
    # to the largest divisor that is.
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class ResBlock(nn.Module):
    """Residual block with FiLM-style time/text conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        # 2 * out_ch -> scale and shift parameters (FiLM)
        self.cond_proj = nn.Linear(cond_dim, 2 * out_ch)
        self.norm2 = norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Spatial self-attention over flattened HxW feature map."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.norm = norm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, c // self.num_heads, n)
        q, k, v = qkv.unbind(dim=1)              # each (B, heads, head_dim, N)
        attn = torch.einsum("bhdn,bhdm->bhnm", q, k) * (q.shape[2] ** -0.5)
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bhnm,bhdm->bhdn", attn, v)
        out = out.reshape(b, c, h, w)
        return x + self.proj(out)


class CrossAttention(nn.Module):
    """
    Spatial-to-text cross-attention.

    Queries come from the image feature map (B, C, H, W); keys/values come
    from the text encoder's token sequence (B, L, D_text). The text padding
    mask is honored so attention scores over PAD tokens are zeroed out.
    """

    def __init__(self, channels: int, text_dim: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = norm(channels)
        self.to_q = nn.Conv2d(channels, channels, 1)
        self.to_k = nn.Linear(text_dim, channels)
        self.to_v = nn.Linear(text_dim, channels)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        text_tokens: torch.Tensor,
        text_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        q = self.to_q(self.norm(x)).reshape(b, self.num_heads, self.head_dim, n)
        k = self.to_k(text_tokens).reshape(b, -1, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        v = self.to_v(text_tokens).reshape(b, -1, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        # q: (B, H, D, N); k,v: (B, H, D, L)
        attn = torch.einsum("bhdn,bhdl->bhnl", q, k) * (self.head_dim ** -0.5)
        if text_pad_mask is not None:
            # mask shape (B, L) -> (B, 1, 1, L)
            attn = attn.masked_fill(text_pad_mask[:, None, None, :], float("-inf"))
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bhnl,bhdl->bhdn", attn, v).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.op(F.interpolate(x, scale_factor=2, mode="nearest"))


# ---------------------------------------------------------------------------
# Full UNet
# ---------------------------------------------------------------------------
class ConditionalUNet(nn.Module):
    def __init__(
        self,
        image_channels: int = 3,
        base_channels: int = 96,
        channel_multipliers=(1, 2, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions=(16, 8),
        text_embed_dim: int = 192,
        cross_attn_heads: int = 4,
        dropout: float = 0.1,
        image_size: int = 32,
    ):
        super().__init__()
        self.image_size = image_size
        self.attn_resolutions = set(attn_resolutions)

        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.text_pool_mlp = nn.Sequential(
            nn.Linear(text_embed_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        cond_dim = time_dim

        self.input_conv = nn.Conv2d(image_channels, base_channels, 3, padding=1)

        # Track channel counts at every level of the encoder so the decoder
        # can allocate matching skip-connection projections.
        chans = [base_channels]
        cur_ch = base_channels
        cur_res = image_size

        # -------- Encoder --------
        self.down_blocks = nn.ModuleList()
        for level, mult in enumerate(channel_multipliers):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                block = nn.ModuleDict({
                    "res": ResBlock(cur_ch, out_ch, cond_dim, dropout),
                })
                if cur_res in self.attn_resolutions:
                    block["self_attn"] = SelfAttention(out_ch, cross_attn_heads)
                    block["cross_attn"] = CrossAttention(out_ch, text_embed_dim, cross_attn_heads)
                self.down_blocks.append(block)
                cur_ch = out_ch
                chans.append(cur_ch)
            if level != len(channel_multipliers) - 1:
                self.down_blocks.append(nn.ModuleDict({"down": Downsample(cur_ch)}))
                chans.append(cur_ch)
                cur_res //= 2

        # -------- Mid --------
        self.mid_res1 = ResBlock(cur_ch, cur_ch, cond_dim, dropout)
        self.mid_self_attn = SelfAttention(cur_ch, cross_attn_heads)
        self.mid_cross_attn = CrossAttention(cur_ch, text_embed_dim, cross_attn_heads)
        self.mid_res2 = ResBlock(cur_ch, cur_ch, cond_dim, dropout)

        # -------- Decoder --------
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_multipliers))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):  # +1 to absorb the upsample skip
                skip_ch = chans.pop()
                block = nn.ModuleDict({
                    "res": ResBlock(cur_ch + skip_ch, out_ch, cond_dim, dropout),
                })
                if cur_res in self.attn_resolutions:
                    block["self_attn"] = SelfAttention(out_ch, cross_attn_heads)
                    block["cross_attn"] = CrossAttention(out_ch, text_embed_dim, cross_attn_heads)
                self.up_blocks.append(block)
                cur_ch = out_ch
            if level != 0:
                self.up_blocks.append(nn.ModuleDict({"up": Upsample(cur_ch)}))
                cur_res *= 2

        # -------- Output --------
        self.out_norm = norm(cur_ch)
        self.out_conv = nn.Conv2d(cur_ch, image_channels, 3, padding=1)

        # Sanity-check that we consumed every recorded skip channel.
        assert not chans, f"Skip-channel bookkeeping mismatch: {chans} left over."

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_tokens: torch.Tensor,
        text_pooled: torch.Tensor,
        text_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.time_mlp(t) + self.text_pool_mlp(text_pooled)

        h = self.input_conv(x)
        skips = [h]

        # ---- encoder ----
        for block in self.down_blocks:
            if "down" in block:
                h = block["down"](h)
                skips.append(h)
                continue
            h = block["res"](h, cond)
            if "self_attn" in block:
                h = block["self_attn"](h)
                h = block["cross_attn"](h, text_tokens, text_pad_mask)
            skips.append(h)

        # ---- mid ----
        h = self.mid_res1(h, cond)
        h = self.mid_self_attn(h)
        h = self.mid_cross_attn(h, text_tokens, text_pad_mask)
        h = self.mid_res2(h, cond)

        # ---- decoder ----
        for block in self.up_blocks:
            if "up" in block:
                h = block["up"](h)
                continue
            h = torch.cat([h, skips.pop()], dim=1)
            h = block["res"](h, cond)
            if "self_attn" in block:
                h = block["self_attn"](h)
                h = block["cross_attn"](h, text_tokens, text_pad_mask)

        return self.out_conv(F.silu(self.out_norm(h)))
