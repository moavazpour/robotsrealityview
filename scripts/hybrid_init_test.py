"""Inference-only test: hole-aware warm init (no training).

warm_prior starts every frame from the geometric prior noised to s=0.5 -> covered pixels are accurate, but the
holes (black in the prior) are never filled in 4 steps. warm_prev starts from the previous output -> holes are
filled, but covered pixels drift away from the geometry. The hybrid init takes the geometry latent where the
prior covers the latent cell and the previous output elsewhere, then the same 4 steps from s=0.5.

Usage: python scripts/hybrid_init_test.py [--n 6] [--frames 150]
Writes outputs/deep_eval/<run>/hybrid_test.json and one comparison video per split.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isaac_deep_eval as de  # noqa: E402
from isaac_deep_eval import (Episode, FrameMetrics, contexts, dec, episode_lists, euler_sample, load_model,  # noqa: E402
                             noisy, run_mode, spread, tokens, WORK_DIR, train_multi)
from realityview.pretrained import load_dino, load_vae  # noqa: E402


@torch.no_grad()
def run_hybrid(model, E, ctx, cov_lat, seed, restart=0):
    d, gen = E.d, torch.Generator(device="cuda").manual_seed(seed)
    zs, prev = [], None
    for j in range(E.n):
        q = E.gt[j:j + 1]
        eps = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
        en = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
        zw = d.zw(q)
        if restart and j % restart == 0:
            prev = None
        if prev is None:
            z = euler_sample(model, ctx[j:j + 1], d.chase[q], en, torch.ones(1, device="cuda"), 20, eps, 1.0, z_warp=zw)
        else:
            tau = torch.full((1,), 0.1, device="cuda")
            c = cov_lat[j:j + 1]
            init = c * zw + (1 - c) * prev
            z = euler_sample(model, ctx[j:j + 1], d.chase[q], noisy(prev, en, tau), tau, 4,
                             noisy(init, eps, torch.tensor([0.5], device="cuda")), 0.5, z_warp=zw)
        zs.append(z)
        prev = z
    return torch.cat(zs)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="isaac_c5")
    ap.add_argument("--n", type=int, default=6, help="episodes per split")
    ap.add_argument("--frames", type=int, default=150)
    a = ap.parse_args()
    ds = WORK_DIR / "datasets" / "isaac_v1"
    train_multi.DS_ROOT = ds
    run = WORK_DIR / "runs" / a.run
    out = WORK_DIR / "outputs" / "deep_eval" / a.run
    cfg = json.load(open(run / "config.json"))
    sel, seen, unseen, infos = episode_lists(ds, cfg)
    sw = json.load(open(out / "sweep.json"))
    model = load_model(WORK_DIR / sw["best_warm"])[0]
    dino, vae, fm = load_dino(), load_vae(), FrameMetrics()
    modes = ["warm_prior", "warm_prev_r30", "hybrid", "hybrid_r30"]
    res = {}
    for split, lst in (("val_seen", seen), ("val_unseen", unseen)):
        for k, ep in enumerate(spread(lst, a.n, infos)):
            E = Episode(ds, ep, cfg["lat_std"], a.frames)
            tok = torch.cat([tokens(dino, torch.from_numpy(E.d.images(E.g[s:s + 32])).cuda()).bfloat16()
                             for s in range(0, E.n, 32)])
            cov = torch.stack([E.prior(int(i))[1] for i in E.d.idx[E.g]])[:, None]
            cov_lat = (F.avg_pool2d(cov, 8) > 0.9).float()          # latent cell fully covered by geometry
            ctx = contexts(model, E, tok)
            for mode in modes:
                if mode.startswith("hybrid"):
                    z = run_hybrid(model, E, ctx, cov_lat, 2000 + k, 30 if mode.endswith("r30") else 0)
                else:
                    z = run_mode(model, E, ctx, mode, 2000 + k)
                x = dec(vae, z, E.d.lat_std)
                r = fm(x, E.tgt, E.m, cov)
                v = E.valid
                row = {m: float(np.nanmean(r[m][v])) for m in ("psnr", "lpips", "psnr_cov", "psnr_hole", "edge_f1")}
                vp = v.copy(); vp[0] = False
                row["tlpips"] = float(np.nanmean(r["tlpips"][vp]))
                res.setdefault(split, {}).setdefault(mode, []).append(row)
            print(split, ep, " ".join(f"{m}={res[split][m][-1]['lpips']:.3f}" for m in modes), flush=True)
            del E, tok, ctx
            torch.cuda.empty_cache()
    summ = {s: {m: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} for m, rows in d.items()}
            for s, d in res.items()}
    json.dump(dict(per_episode=res, mean=summ), open(out / "hybrid_test.json", "w"), indent=1)
    for s, d in summ.items():
        print(s)
        for m, r in d.items():
            print(f"  {m:14s} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
