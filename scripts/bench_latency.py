"""End-to-end inference latency, batch 1, per output frame (CUDA-event timed).

Pipeline measured (what runs on the robot for every new camera frame):
  1. upload 3 raw HDR images (1920x1280 uint8, already decoded) to the GPU
  2. resize + normalize to 308x210 on the GPU
  3. DINOv2 ViT-S/14 on the 3 images (one batch) + context projection
  4. chase-camera Plücker rays from the current pose (CPU, numpy) + upload
  5. DiT: warm start, k Euler steps (k = 1..4), or cold start (20 steps)
  6. SD-VAE decode 32x32x4 -> 256x256 RGB
  7. download the image to the CPU
JPEG decoding is not included (a live camera delivers raw frames).

Usage:
    python scripts/bench_latency.py                       # random weights (latency does not depend on them)
    python scripts/bench_latency.py --ckpt runs/sanity_s/checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from realityview.model.diffusion import euler_sample, noisy
from realityview.model.dit import ChaseDiT
from realityview.model.rays import chase_plucker
from realityview.paths import WORK_DIR
from realityview.pretrained import DINO_INPUT_HW, dino_tokens, load_dino, load_taesd, load_vae, vae_decode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--size", default="S")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--decoder", choices=["vae", "taesd"], default="vae")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True

    dino = load_dino()
    vae = load_taesd() if args.decoder == "taesd" else load_vae()
    lat_std = 0.7089
    model = ChaseDiT(args.size).cuda().eval()
    if args.ckpt:
        st = torch.load(args.ckpt, map_location="cuda")
        model.load_state_dict(st["ema"])
        lat_std = st["lat_std"]
    cam_rays = torch.randn(3, 330, 3, device="cuda")
    K = np.array([[128.0, 0, 128], [0, 128.0, 128], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = [-3.0, 0, 1.5]
    raw = torch.randint(0, 255, (3, 1280, 1920, 3), dtype=torch.uint8).pin_memory()
    mean = torch.tensor((0.485, 0.456, 0.406), device="cuda").view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device="cuda").view(1, 3, 1, 1)
    prev = torch.randn(1, 4, 32, 32, device="cuda")

    def frame(steps: int, warm: bool) -> dict:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
        ev[0].record()
        x = raw.cuda(non_blocking=True)
        ev[1].record()
        x = x.permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=DINO_INPUT_HW, mode="bilinear", antialias=True, align_corners=False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tok = dino_tokens(dino, x).float()  # normalization inside
            rgb = F.pixel_unshuffle(F.avg_pool2d(x, 7), 2).flatten(2).transpose(1, 2) * 2 - 1  # colour path
            tok = torch.cat([tok, rgb], -1)
            ctx = model.encode_context(tok.view(1, 3, 330, -1), cam_rays)
        ev[2].record()
        cr = torch.from_numpy(chase_plucker(K, T, 256, 16)).cuda()[None]
        ev[3].record()
        eps = torch.randn(1, 4, 32, 32, device="cuda")
        if warm:
            tau = torch.full((1,), 0.1, device="cuda")
            z = euler_sample(model, ctx, cr, noisy(prev, eps, tau), tau, steps,
                             noisy(prev, eps, torch.tensor([0.5], device="cuda")), 0.5)
        else:
            z = euler_sample(model, ctx, cr, torch.zeros_like(eps), torch.ones(1, device="cuda"), steps, eps, 1.0)
        ev[4].record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = vae_decode(vae, z * lat_std)
        ev[5].record()
        img.cpu()
        ev[6].record()
        torch.cuda.synchronize()
        names = ["upload", "resize+dino+ctx", "chase_rays", "dit", "vae_decode", "download"]
        return {n: ev[i].elapsed_time(ev[i + 1]) for i, n in enumerate(names)} | {"total": ev[0].elapsed_time(ev[6])}

    res = {}
    for label, steps, warm in [("warm_k1", 1, True), ("warm_k2", 2, True), ("warm_k3", 3, True),
                               ("warm_k4", 4, True), ("cold_20", 20, False)]:
        for _ in range(20):
            frame(steps, warm)
        runs = [frame(steps, warm) for _ in range(args.iters)]
        res[label] = {k: dict(median_ms=round(float(np.median([r[k] for r in runs])), 2),
                              p95_ms=round(float(np.percentile([r[k] for r in runs], 95)), 2)) for k in runs[0]}
        tot = res[label]["total"]
        print(f"{label:8s} total median {tot['median_ms']:6.1f} ms  p95 {tot['p95_ms']:6.1f} ms  "
              f"(~{1000 / tot['median_ms']:.0f} fps)  | " +
              "  ".join(f"{k} {v['median_ms']:.1f}" for k, v in res[label].items() if k != "total"))
    out = WORK_DIR / "outputs" / f"latency_{args.decoder}.json"
    json.dump(dict(gpu=torch.cuda.get_device_name(), iters=args.iters, results=res), open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
