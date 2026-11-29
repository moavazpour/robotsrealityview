"""Frozen pretrained models: DINOv2 image encoder and Stable Diffusion VAE.

Weights are cached under $HF_HOME / $TORCH_HOME; `cache_env()` points both
into the project work dir so nothing is written elsewhere on the server.
"""

from __future__ import annotations

import os

import torch

from .paths import WORK_DIR

DINO_NAME = "vit_small_patch14_dinov2.lvd142m"   # timm, 21 M params, 384-dim tokens, patch 14
VAE_NAME = "stabilityai/sd-vae-ft-mse"            # diffusers AutoencoderKL, 8x downsampling, 4 channels
VAE_SCALE = 0.18215                                # SD latent scaling factor
DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)
DINO_INPUT_HW = (210, 308)                         # 15 x 22 patches per camera (multiples of 14)


def cache_env() -> None:
    os.environ.setdefault("HF_HOME", str(WORK_DIR / ".hf-cache"))
    os.environ.setdefault("TORCH_HOME", str(WORK_DIR / ".torch-cache"))


def load_dino(device="cuda"):
    cache_env()
    import timm

    m = timm.create_model(DINO_NAME, pretrained=True, num_classes=0, dynamic_img_size=True)
    return m.eval().requires_grad_(False).to(device)


@torch.no_grad()
def dino_tokens(model, imgs: torch.Tensor) -> torch.Tensor:
    """imgs: (B, 3, H, W) float in [0, 1] at DINO_INPUT_HW -> patch tokens (B, H/14*W/14, 384)."""
    mean = torch.tensor(DINO_MEAN, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(DINO_STD, device=imgs.device).view(1, 3, 1, 1)
    feats = model.forward_features((imgs - mean) / std)
    return feats[:, model.num_prefix_tokens:]  # drop CLS (+ registers if any)


def load_vae(device="cuda"):
    cache_env()
    from diffusers import AutoencoderKL

    return AutoencoderKL.from_pretrained(VAE_NAME).eval().requires_grad_(False).to(device)


@torch.no_grad()
def vae_encode(vae, imgs: torch.Tensor) -> torch.Tensor:
    """imgs (B, 3, 256, 256) in [0, 1] -> scaled latents (B, 4, 32, 32) (posterior mean)."""
    return vae.encode(imgs * 2 - 1).latent_dist.mean * VAE_SCALE


TAESD_NAME = "madebyollin/taesd"   # tiny distilled decoder for the same SD latent space (~10 MB)


def load_taesd(device="cuda"):
    cache_env()
    from diffusers import AutoencoderTiny

    return AutoencoderTiny.from_pretrained(TAESD_NAME).eval().requires_grad_(False).to(device)


@torch.no_grad()
def vae_decode(vae, z: torch.Tensor) -> torch.Tensor:
    """scaled latents -> images in [0, 1]. Works with the SD VAE and with TAESD
    (TAESD takes the scaled latents directly: its scaling_factor is 1)."""
    from diffusers import AutoencoderTiny

    if isinstance(vae, AutoencoderTiny):
        return ((vae.decode(z).sample + 1) / 2).clamp(0, 1)
    return ((vae.decode(z / VAE_SCALE).sample + 1) / 2).clamp(0, 1)
