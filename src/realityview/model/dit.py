"""ChaseDiT: Diffusion Transformer for the chase-camera view.

Inputs per sample
  z_t          (B, 4, 32, 32)   noisy target latent at flow time t
  t            (B,)             flow time in [0, 1] (0 = data, 1 = noise)
  cam_tokens   (B, 3, 330, 384) frozen DINOv2 tokens of the left/front/right HDR images
  cam_rays     (3, 330, 3)      calibration: unit ray direction of every input token, robot base frame
  chase_rays   (B, 256, 6)      virtual camera: Plücker ray (d, o x d) of every DiT token, base frame
  z_prev       (B, 4, 32, 32)   previous-frame latent, noise-augmented to level tau
  tau          (B,)             noise level of z_prev (1 = no information / first frame)

Conditioning paths
  - camera tokens + linear(patch colours) + linear(ray dir) + camera-id embedding
                                                           -> keys/values of cross-attention
    (patch colours: DINOv2 is trained to be colour-invariant, so exact colours enter separately)
  - DiT tokens   = patchify(concat(z_t, z_prev)) + learned pos + linear(chase Plücker ray)
  - t and tau    -> sinusoidal embeddings -> MLP -> adaLN-Zero modulation of every block
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

RGB_DIM = 12  # per camera token: mean colour of the 2x2 sub-cells of its 14x14 patch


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
    CONFIGS = {
        "S": dict(dim=384, depth=12, heads=6),
        "B": dict(dim=768, depth=12, heads=12),
    }

    def __init__(self, size: str = "S", latent_ch: int = 4, latent_hw: int = 32, patch: int = 2,
                 ctx_dim: int = 384, n_cams: int = 3, warp: bool = False):
        super().__init__()
        cfg = self.CONFIGS[size]
        dim = cfg["dim"]
        self.size, self.patch, self.latent_ch, self.hw, self.warp = size, patch, latent_ch, latent_hw, warp
        # input channels: [z_t, z_prev] (+ z_warp: latent of the ground-plane warp prior, model/warp.py)
        self.embed = nn.Conv2d((3 if warp else 2) * latent_ch, dim, patch, patch)
        n = (latent_hw // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.chase_ray = nn.Linear(6, dim)          # virtual camera pose + intrinsics
        self.cam_ray = nn.Linear(3, ctx_dim)        # input camera calibration
        self.cam_id = nn.Parameter(torch.zeros(n_cams, 1, ctx_dim))
        self.ctx_dim = ctx_dim
        self.cam_rgb = nn.Linear(RGB_DIM, ctx_dim)  # raw patch colours (DINOv2 is colour-invariant)
        self.ctx_norm = nn.LayerNorm(ctx_dim)
        self.t_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.tau_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(Block(dim, cfg["heads"], ctx_dim) for _ in range(cfg["depth"]))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, patch * patch * latent_ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def encode_context(self, cam_tokens, cam_rays):
        """(B, 3, T, C) tokens + rays (3, T, 3) shared or (B, 3, T, 3) per sample (e.g. per mission)
        -> (B, 3*T, C). Reusable across denoising steps."""
        r = self.cam_ray(cam_rays)
        if r.dim() == 3:
            r = r[None]
        tok = cam_tokens.float()
        if tok.shape[-1] == self.ctx_dim + RGB_DIM:  # DINOv2 tokens with patch colours appended
            tok = tok[..., :self.ctx_dim] + self.cam_rgb(tok[..., self.ctx_dim:])
        ctx = tok + r + self.cam_id[None]
        return self.ctx_norm(ctx.flatten(1, 2))

    def forward(self, z_t, t, ctx, chase_rays, z_prev, tau, z_warp=None):
        B = z_t.shape[0]
        inp = [z_t, z_prev] + ([z_warp] if self.warp else [])
        x = self.embed(torch.cat(inp, 1)).flatten(2).transpose(1, 2)
        x = x + self.pos + self.chase_ray(chase_rays)
        c = self.t_mlp(timestep_embedding(t, 256)) + self.tau_mlp(timestep_embedding(tau, 256))
        for blk in self.blocks:
            x = blk(x, c, ctx)
        s, g = self.final_ada(c)[:, None].chunk(2, -1)
        x = self.out(self.norm(x) * (1 + g) + s)
        p, hp = self.patch, self.hw // self.patch
        x = x.view(B, hp, hp, p, p, self.latent_ch).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, self.latent_ch, self.hw, self.hw)
