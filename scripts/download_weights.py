"""Download and smoke-test the frozen pretrained models (into the project cache dirs).

  DINOv2 ViT-S/14   timm `vit_small_patch14_dinov2.lvd142m`      (~88 MB)
  SD VAE            diffusers `stabilityai/sd-vae-ft-mse`          (~335 MB)
  LPIPS (AlexNet)   torchvision AlexNet + lpips linear heads       (~240 MB, metric only)

Usage:
    python scripts/download_weights.py
"""

from __future__ import annotations

import torch

from realityview.pretrained import (DINO_INPUT_HW, cache_env, dino_tokens, load_dino, load_vae,
                                    vae_decode, vae_encode)


def main() -> None:
    cache_env()
    dino = load_dino()
    x = torch.rand(2, 3, *DINO_INPUT_HW, device="cuda")
    print("DINOv2 tokens:", tuple(dino_tokens(dino, x).shape))

    vae = load_vae()
    img = torch.rand(2, 3, 256, 256, device="cuda")
    z = vae_encode(vae, img)
    print("VAE latent:", tuple(z.shape), "decoded:", tuple(vae_decode(vae, z).shape))

    import lpips

    m = lpips.LPIPS(net="alex", verbose=False).cuda()
    print("LPIPS(x, x) =", float(m(img * 2 - 1, img * 2 - 1).mean()))


if __name__ == "__main__":
    main()
