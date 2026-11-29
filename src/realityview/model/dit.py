"""Minimal Diffusion Transformer (DiT) with cross-attention to camera tokens.

Prototype for benchmarking and the first training run:
  - input: noisy target latent (4 x 32 x 32 for a 256x256 image through the SD VAE),
    concatenated with the previous output latent (warm start / temporal context)
  - conditioning: timestep (adaLN-Zero, as in DiT) + camera tokens via cross-attention
    (e.g. 3 cameras x 256 DINOv2 ViT-S/14 tokens x 384 dims, plus a camera-id embedding)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * 1000 * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], -1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, ctx_dim: int | None = None):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(ctx_dim or dim, 2 * dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, ctx=None):
        B, N, C = x.shape
        ctx = x if ctx is None else ctx
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ctx_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)
        self.cross = Attention(dim, heads, ctx_dim)
        self.n3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(approximate="tanh"),
                                 nn.Linear(int(dim * mlp_ratio), dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c, ctx):
        s1, g1, a1, s2, g2, a2 = self.ada(c)[:, None].chunk(6, -1)
        x = x + a1 * self.attn(self.n1(x) * (1 + g1) + s1)
        x = x + self.cross(self.n2(x), ctx)
        x = x + a2 * self.mlp(self.n3(x) * (1 + g2) + s2)
        return x


class ChaseDiT(nn.Module):
    """DiT over latent patches, conditioned on camera tokens."""

    CONFIGS = {
        "S": dict(dim=384, depth=12, heads=6),
        "B": dict(dim=768, depth=12, heads=12),
    }

    def __init__(self, size: str = "S", latent_ch: int = 4, latent_hw: int = 32, patch: int = 2,
                 ctx_dim: int = 384, n_cams: int = 3, warm_start: bool = True):
        super().__init__()
        cfg = self.CONFIGS[size]
        dim = cfg["dim"]
        self.patch, self.latent_ch, self.hw = patch, latent_ch, latent_hw
        in_ch = latent_ch * (2 if warm_start else 1)
        self.warm_start = warm_start
        self.embed = nn.Conv2d(in_ch, dim, patch, patch)
        n = (latent_hw // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.cam_emb = nn.Parameter(torch.zeros(n_cams, 1, ctx_dim))
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], ctx_dim) for _ in range(cfg["depth"]))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, patch * patch * latent_ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z_t, t, cam_tokens, z_prev=None):
        """z_t: (B, 4, H, W) noisy latent; t: (B,) in [0, 1];
        cam_tokens: (B, n_cams, T, ctx_dim); z_prev: (B, 4, H, W) previous-frame latent."""
        B = z_t.shape[0]
        if self.warm_start:
            z_t = torch.cat([z_t, z_prev if z_prev is not None else torch.zeros_like(z_t)], 1)
        x = self.embed(z_t).flatten(2).transpose(1, 2) + self.pos
        c = self.t_mlp(timestep_embedding(t, 256))
        ctx = (cam_tokens + self.cam_emb[None]).flatten(1, 2)
        for blk in self.blocks:
            x = blk(x, c, ctx)
        s, g = self.final_ada(c)[:, None].chunk(2, -1)
        x = self.out(self.norm(x) * (1 + g) + s)
        p, hp = self.patch, self.hw // self.patch
        x = x.view(B, hp, hp, p, p, self.latent_ch).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, self.latent_ch, self.hw, self.hw)
