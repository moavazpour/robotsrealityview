"""Rectified-flow objective, masked latent loss, noise schedule and samplers.

Objective (rectified flow / flow matching, as in SD3):
    z_t = (1 - t) * z_0 + t * eps,  eps ~ N(0, I),  t in [0, 1]
    the model predicts the velocity v = eps - z_0
    training t ~ logit-normal(0, 1)  (more weight on mid noise levels)
Loss: mean squared velocity error over latent cells with loss weight 1
    (robot region and empty renders excluded, see precompute_features.py).
Sampling: Euler integration of dz/dt = v from t_start down to 0.
    cold start: t_start = 1, z = eps
    warm start: t_start = s (e.g. 0.5), z = (1 - s) * z_prev_output + s * eps
Temporal conditioning (Diffusion-Forcing style): the previous frame's latent is
    an extra input, corrupted to a random level tau during training:
    z_prev_in = (1 - tau) * z_prev + tau * eps'; tau = 1 means "no previous frame".
"""

from __future__ import annotations

import torch


def sample_t(b: int, device) -> torch.Tensor:
    return torch.sigmoid(torch.randn(b, device=device))


def noisy(z0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    t = t.view(-1, 1, 1, 1)
    return (1 - t) * z0 + t * eps


def masked_flow_loss(v_pred: torch.Tensor, v_true: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """v_*: (B, C, H, W); weight: (B, H, W) in {0,1}. Mean over unmasked cells and channels.
    Masked cells contribute exactly zero loss and zero gradient."""
    w = weight[:, None].to(v_pred.dtype)
    se = (v_pred.float() - v_true.float()) ** 2 * w
    return se.sum() / (w.sum() * v_pred.shape[1]).clamp_min(1.0)


def prev_augment(z_prev: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    return noisy(z_prev, torch.randn_like(z_prev), tau)


@torch.no_grad()
def euler_sample(model, ctx, chase_rays, z_prev_in, tau, steps: int, z_init: torch.Tensor,
                 t_start: float = 1.0, z_warp: torch.Tensor | None = None) -> torch.Tensor:
    """Integrate from t_start to 0 in `steps` equal Euler steps. z_init must be at level t_start."""
    z = z_init
    ts = torch.linspace(t_start, 0.0, steps + 1, device=z.device)
    for i in range(steps):
        t = ts[i].expand(z.shape[0])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(z, t, ctx, chase_rays, z_prev_in, tau, z_warp=z_warp).float()
        z = z + (ts[i + 1] - ts[i]) * v
    return z
