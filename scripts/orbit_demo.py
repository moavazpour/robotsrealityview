"""Orbit demo: the virtual camera circles the robot while it drives (look beside / in front of / behind it).

The episodes come from the Isaac generator with --orbit (the true view is rendered from the orbiting camera
too, so it can be shown and scored), prepared with isaac_prep.py:
    rv_gen.py --out /dataset/isaac_orbit_v1 --orbit 15 --only <ids>
    python scripts/isaac_prep.py --src ~/dataset/isaac_orbit_v1 --dst datasets/isaac_orbit_v1
    python scripts/orbit_demo.py --ds datasets/isaac_orbit_v1 [--period 15]
The model runs in its real-time mode (hybrid warm start, 4 steps). It was trained ONLY with the camera
behind the robot; every other angle is new to it. The robot body is drawn from its 3D model (the robot
pixels of the render), as in Tesla's view; the model does not generate it.

Writes outputs/orbit_demo/<episode>_orbit_gt.mp4 (with the true view) and <episode>_orbit.mp4 (cameras + model
only), plus metrics.json (PSNR / LPIPS per camera angle, vs the geometry baseline).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isaac_deep_eval as de  # noqa: E402
from hybrid_init_test import run_hybrid  # noqa: E402
from isaac_deep_eval import Episode, FrameMetrics, WORK_DIR, contexts, dec, load_model, tokens, train_multi  # noqa: E402
from realityview.pretrained import load_dino, load_vae  # noqa: E402

YEL, WHITE, GREY = (255, 220, 0), (240, 240, 240), (30, 30, 34)


def text(img, s, x, y, scale=0.6, col=YEL, th=1):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def fit(img, s):
    return cv2.resize(img, (s, s), interpolation=cv2.INTER_CUBIC if s > img.shape[0] else cv2.INTER_AREA)


def orbit_icon(theta, s=320):
    """top view: robot in the middle (forward = up), camera on a circle, looking at the robot."""
    im = np.full((s, s, 3), GREY, np.uint8)
    c, r = s // 2, int(s * 0.34)
    cv2.circle(im, (c, c), r, (90, 90, 100), 1, cv2.LINE_AA)
    cv2.rectangle(im, (c - 14, c - 22), (c + 14, c + 22), (255, 200, 0), -1)
    cv2.arrowedLine(im, (c, c + 10), (c, c - 34), (0, 0, 0), 2, tipLength=0.4)
    dx, dy = math.sin(theta), math.cos(theta)                  # theta = 0: behind the robot
    p = (int(c + r * dx), int(c + r * dy))
    cv2.circle(im, p, 11, (0, 200, 255), -1, cv2.LINE_AA)
    q = (int(p[0] - 26 * dx), int(p[1] - 26 * dy))
    cv2.arrowedLine(im, p, q, (0, 200, 255), 2, cv2.LINE_AA, tipLength=0.5)
    deg = (math.degrees(theta) + 180) % 360 - 180
    where = "behind" if abs(deg) < 30 else "in front" if abs(deg) > 150 else ("right side" if deg > 0 else "left side")
    text(im, "virtual camera (top view)", 10, 24, 0.55, WHITE)
    text(im, f"{where}  ({deg:+.0f} deg)", 10, s - 14, 0.6)
    return im


def cams_grid(E, j, s):
    ims = [fit(E.d.inputs[0][E.d.local[E.g[j]], c], s // 2) for c in range(4)]
    for im, n in zip(ims, ("front", "left", "back", "right")):
        text(im, n, 6, 18, 0.5)
    return np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:], 1)], 0)


def write(path, E, geom, out, period, with_gt):
    w = imageio.get_writer(path, fps=10, codec="libx264", quality=8, macro_block_size=8)
    gt, ge, mo = (de.to_u8(x) for x in (E.tgt, geom, out))
    B = 640
    for j in range(E.n):
        th = 2 * math.pi * j / (period * 10)
        rm = E.robot[j]
        m, g = mo[j].copy(), ge[j].copy()
        m[rm] = gt[j][rm]
        g[rm] = gt[j][rm]
        big = fit(m, B)
        text(big, "Reality View: model output (real time, 20 fps)", 12, 30, 0.75, YEL, 2)
        text(big, "generated only from the 4 on-board cameras", 12, B - 16, 0.6, WHITE)
        cams = cams_grid(E, j, 320)
        text(cams, "on-board cameras (input)", 6, 314, 0.5, WHITE)
        left = np.concatenate([cams, orbit_icon(th)], 0)
        cols = [left, big]
        if with_gt:
            gi, ti = fit(g, 320), fit(gt[j], 320)
            text(gi, "geometry only (no learning)", 8, 22, 0.55)
            text(ti, "ground truth (simulator)", 8, 22, 0.55)
            cols.append(np.concatenate([ti, gi], 0))
        w.append_data(np.concatenate(cols, 1))
    w.close()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="isaac_c5")
    ap.add_argument("--ds", default="datasets/isaac_orbit_v1")
    ap.add_argument("--period", type=float, default=15.0, help="seconds per turn (as rendered)")
    ap.add_argument("--out", default="outputs/orbit_demo")
    a = ap.parse_args()
    ds = WORK_DIR / a.ds
    train_multi.DS_ROOT = ds
    out = WORK_DIR / a.out
    out.mkdir(parents=True, exist_ok=True)
    run = WORK_DIR / "runs" / a.run
    cfg = json.load(open(run / "config.json"))
    sw = json.load(open(WORK_DIR / "outputs/deep_eval" / a.run / "sweep.json"))
    model = load_model(WORK_DIR / sw["best_warm"])[0]
    dino, vae, fm = load_dino(), load_vae(), FrameMetrics()
    metrics = {}
    for k, ep in enumerate(sorted(p.name for p in ds.glob("ep*") if (p / "features/DONE").exists())):
        E = Episode(ds, ep, cfg["lat_std"], 300)
        tok = torch.cat([tokens(dino, torch.from_numpy(E.d.images(E.g[s:s + 32])).cuda()).bfloat16()
                         for s in range(0, E.n, 32)])
        pri = [E.prior(int(i)) for i in E.d.idx[E.g]]
        geom, cov = torch.stack([p[0] for p in pri]), torch.stack([p[1] for p in pri])[:, None]
        z = run_hybrid(model, E, contexts(model, E, tok), (F.avg_pool2d(cov, 8) > 0.9).float(), 4000 + k)
        x = dec(vae, z, E.d.lat_std)
        # scores per camera angle (robot pixels excluded, valid frames only)
        ang = np.array([((360 * j / (a.period * 10)) + 180) % 360 - 180 for j in range(E.n)])
        bins = {"behind (|a|<45)": np.abs(ang) < 45, "side (45-135)": (np.abs(ang) >= 45) & (np.abs(ang) <= 135),
                "front (|a|>135)": np.abs(ang) > 135}
        rm_, rg_ = fm(x, E.tgt, E.m, cov), fm(geom, E.tgt, E.m, cov)
        metrics[ep] = {b: dict(n=int((sel & E.valid).sum()),
                               model_psnr=float(np.nanmean(rm_["psnr"][sel & E.valid])),
                               model_lpips=float(np.nanmean(rm_["lpips"][sel & E.valid])),
                               geom_psnr=float(np.nanmean(rg_["psnr"][sel & E.valid])),
                               geom_lpips=float(np.nanmean(rg_["lpips"][sel & E.valid])))
                       for b, sel in bins.items()}
        print(ep, json.dumps(metrics[ep]), flush=True)
        write(out / f"{ep}_orbit_gt.mp4", E, geom, x, a.period, True)
        write(out / f"{ep}_orbit.mp4", E, geom, x, a.period, False)
        del E, tok, pri
        torch.cuda.empty_cache()
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
