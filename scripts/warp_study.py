"""Diagnostic (no training): how good can the geometric prior get, and what limits it?

Builds the chase-view warp of evenly spaced frames of one mission in several ways and scores each
against the teacher (same metric code and mask as the model, pixel space, no VAE):

  ground_1f_lo   current method: flat ground / far sphere, current frame, 308x210 inputs
  ground_1f_hi   same with 960x640 inputs (from the raw image tars)
  ground_mf_hi   + past frames: a pixel no current camera sees is taken from the most recent of
                 the last 3 s of frames that sees it (poses from the robot's own odometry)
  depth_1f_hi    3D points from the teacher's depth map instead of the flat ground (ORACLE: an
                 upper bound for what a LiDAR / depth estimate could give)
  depth_mf_hi    oracle depth + past frames

Pixels no camera sees stay black and count. Writes outputs/warp_study/<mission>.json and a
comparison sheet <mission>.jpg (target | ground_1f_lo | ground_mf_hi | depth_mf_hi).

Usage:
    RRV_MISSION=<mission> python scripts/warp_study.py --n 200
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from precompute_warp import warp_for  # noqa: E402
from train_dit import Metrics  # noqa: E402

from realityview.images import ImageReader  # noqa: E402
from realityview.model.warp import GroundWarp, up_in_base  # noqa: E402
from realityview.paths import WORK_DIR  # noqa: E402

CAMS = ("hdr_left", "hdr_front", "hdr_right")        # order of the warp / inputs_u8
META_CAMS = ("hdr_front", "hdr_left", "hdr_right")   # order of meta cam_idx
PAST = (3, 6, 10, 15, 20, 30)                        # frames back (10 fps): 0.3 .. 3 s
HI = (640, 960)


def hi_warp(root: Path) -> GroundWarp:
    lo = warp_for(root)
    h, w = lo.h, lo.w
    K = lo.K.clone()
    K[:, 0] *= HI[1] / w
    K[:, 1] *= HI[0] / h
    info = json.load(open(root / "info.json"))
    T = np.array([info["inputs"][c]["T_base_cam"] for c in CAMS])
    return GroundWarp(K.cpu().numpy(), lo.D.cpu().numpy(), T, HI, np.array(info["target"]["K"]), lo.res)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    m = os.environ["RRV_MISSION"]
    root = WORK_DIR / "datasets" / "chase_v0" / m
    info = json.load(open(root / "info.json"))
    idx = json.load(open(root / "features" / "index.json"))["idx"]
    meta = {r["idx"]: r for r in map(json.loads, open(root / "meta.jsonl"))}
    pos_of = {i: p for p, i in enumerate(idx)}
    Tb = np.array([meta[i]["T_splat_base"] for i in idx])
    Tc = np.array([meta[i]["T_splat_chase"] for i in idx])
    up = up_in_base(Tb, info["world_up"])
    inp = np.load(root / "features" / "inputs_u8.npy", mmap_mode="r")
    lw = np.load(root / "features" / "loss_weight.npy", mmap_mode="r")
    readers = {c: ImageReader(c) for c in CAMS}
    lo, hi = warp_for(root), hi_warp(root)
    metrics = Metrics()

    def hi_imgs(i):
        ims = [cv2.resize(readers[c].read(meta[i]["cam_idx"][META_CAMS.index(c)]), (HI[1], HI[0]),
                          interpolation=cv2.INTER_AREA) for c in CAMS]
        return torch.from_numpy(np.stack(ims)).cuda().permute(0, 3, 1, 2).float() / 255

    first = max(PAST) + 1
    sel = np.linspace(first, len(idx) - 1, args.n).round().astype(int)
    names = ["ground_1f_lo", "ground_1f_hi", "ground_mf_hi", "depth_1f_hi", "depth_mf_hi"]
    acc = {k: [] for k in names}
    sheet = []
    for s in range(0, len(sel), args.batch):
        P = sel[s:s + args.batch]
        B = len(P)
        T_bc = torch.from_numpy(np.linalg.inv(Tb[P]) @ Tc[P]).float().cuda()
        upb = torch.from_numpy(up[P]).float().cuda()
        x_lo = torch.from_numpy(np.ascontiguousarray(inp[P])).cuda().permute(0, 1, 4, 2, 3).float() / 255
        x_hi = torch.stack([hi_imgs(idx[p]) for p in P])
        aux = [np.load(root / "target" / "aux" / f"{idx[p]:06d}.npz") for p in P]
        depth = torch.from_numpy(np.stack([a["depth"].astype(np.float32) for a in aux])).cuda()
        tgt = torch.from_numpy(np.stack([cv2.cvtColor(cv2.imread(str(root / "target/rgb" / f"{idx[p]:06d}.png")),
                                                      cv2.COLOR_BGR2RGB) for p in P])).cuda()
        tgt = tgt.permute(0, 3, 1, 2).float() / 255
        w = torch.from_numpy(np.ascontiguousarray(lw[P])).cuda().float()

        pg = hi.ground_points(T_bc, upb)
        pd = hi.depth_points(T_bc, depth, pg)
        out = {}
        col, _ = lo.sample(x_lo, pg)
        out["ground_1f_lo"] = col
        for tag, p in (("ground", pg), ("depth", pd)):
            col, th = hi.sample(x_hi, p)
            out[f"{tag}_1f_hi"] = col.clone()
            # past frames fill what the current cameras do not see (most recent first)
            pw = torch.einsum("bij,bpj->bpi", torch.from_numpy(Tb[P]).float().cuda()[:, :3, :3], p) + \
                torch.from_numpy(Tb[P]).float().cuda()[:, None, :3, 3]                    # splat world
            for k in PAST:
                miss = th > 1e8
                if not miss.any():
                    break
                Q = P - k
                Tq_inv = torch.from_numpy(np.linalg.inv(Tb[Q])).float().cuda()
                pq = torch.einsum("bij,bpj->bpi", Tq_inv[:, :3, :3], pw) + Tq_inv[:, None, :3, 3]
                xq = torch.stack([hi_imgs(idx[q]) for q in Q])
                cq, tq = hi.sample(xq, pq)
                take = miss & (tq < 1e8)
                col = torch.where(take[:, None], cq, col)
                th = torch.where(take, tq, th)
            out[f"{tag}_mf_hi"] = col
        for k in names:
            img = out[k].view(B, 3, lo.res, lo.res).clamp(0, 1)
            out[k] = img
            acc[k].append((metrics(img, tgt, w), B))
        if s % (args.batch * 3) == 0:
            row = [tgt[0]] + [out[k][0] for k in ("ground_1f_lo", "ground_mf_hi", "depth_mf_hi")]
            sheet.append(np.concatenate([(r.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for r in row], 1))
        print(f"{s + B}/{len(sel)}", flush=True)

    res = {k: {key: sum(r[key] * n for r, n in v) / len(sel) for key in ("psnr", "ssim", "lpips")}
           for k, v in acc.items()}
    od = WORK_DIR / "outputs" / "warp_study"
    od.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(od / f"{m}.json", "w"), indent=1)
    cv2.imwrite(str(od / f"{m}.jpg"), cv2.cvtColor(np.concatenate(sheet[:12], 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    for k, r in res.items():
        print(f"{k:14s} psnr {r['psnr']:6.2f}  ssim {r['ssim']:.3f}  lpips {r['lpips']:.3f}")


if __name__ == "__main__":
    main()
