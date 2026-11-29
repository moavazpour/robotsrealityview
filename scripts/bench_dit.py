"""Measure DiT training and inference speed on this GPU with random tensors.

Assumes pre-computed SD-VAE latents (4x32x32 for 256x256 images) and DINOv2
ViT-S/14 tokens (3 cams x 330 tokens x 384 dims), so the frozen encoders are
not part of the training step.

Usage:
    python scripts/bench_dit.py                  # DiT-S and DiT-B, a few batch sizes
    python scripts/bench_dit.py --size S --batch 64
"""

from __future__ import annotations

import argparse
import time

import torch

from realityview.model.dit import ChaseDiT


def bench(size: str, batch: int, steps: int = 30, warmup: int = 5) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dev = "cuda"
    model = ChaseDiT(size).to(dev)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    z = torch.randn(batch, 4, 32, 32, device=dev)
    zp = torch.randn_like(z)
    tok = torch.randn(batch, 3, 330, 384, device=dev)
    rays = torch.randn(3, 330, 3, device=dev)
    cr = torch.randn(batch, 256, 6, device=dev)
    tau = torch.rand(batch, device=dev)
    try:
        for i in range(warmup + steps):
            if i == warmup:
                torch.cuda.synchronize()
                t0 = time.time()
            t = torch.rand(batch, device=dev)
            noise = torch.randn_like(z)
            zt = (1 - t[:, None, None, None]) * z + t[:, None, None, None] * noise  # rectified flow
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(zt, t, model.encode_context(tok, rays), cr, zp, tau)
                loss = ((pred.float() - (noise - z)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        sps = steps / (time.time() - t0)
    except torch.cuda.OutOfMemoryError:
        return dict(size=size, batch=batch, params_M=round(params, 1), oom=True)
    mem = torch.cuda.max_memory_allocated() / 1e9

    # inference: one denoising step at batch 1 (warm start uses 2-4 of these per frame)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            model(z[:1], t[:1], model.encode_context(tok[:1], rays), cr[:1], zp[:1], tau[:1])
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            model(z[:1], t[:1], model.encode_context(tok[:1], rays), cr[:1], zp[:1], tau[:1])
        torch.cuda.synchronize()
    ms = (time.time() - t0) / 50 * 1e3
    del model, opt
    return dict(size=size, batch=batch, params_M=round(params, 1), steps_per_s=round(sps, 2),
                imgs_per_s=round(sps * batch), peak_mem_GB=round(mem, 2), infer_step_ms_b1=round(ms, 2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", nargs="+", default=["S", "B"])
    ap.add_argument("--batch", type=int, nargs="+", default=[32, 64, 128])
    args = ap.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__)
    for s in args.size:
        for b in args.batch:
            print(bench(s, b))


if __name__ == "__main__":
    main()
