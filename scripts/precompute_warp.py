"""Pre-compute the ground-plane warp prior for a mission (see src/realityview/model/warp.py).

Writes features/warp_latents.npy (N, 4, 32, 32) float16: TAESD encoding of the 256x256 warp image
(same SD latent space as the targets, scaled), and features/warp_valid.npy (N,) float16 (fraction
of chase pixels some camera could see). previews/warp_samples.jpg: front | warp | target.

Usage:
    python scripts/precompute_warp.py --dataset datasets/chase_v0/<mission>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from realityview.model.warp import GroundWarp, up_in_base
from realityview.pretrained import load_taesd

CAMS = ("hdr_left", "hdr_front", "hdr_right")


def warp_for(root: Path, device="cuda") -> GroundWarp:
    info = json.load(open(root / "info.json"))
    inp = np.load(root / "features" / "inputs_u8.npy", mmap_mode="r")
    H, W = inp.shape[2], inp.shape[3]
    K, D, T = [], [], []
    for c in CAMS:
        k_in = np.array(info["inputs"][c]["K"])          # at 512-wide stored inputs (scale 512/1920)
        k_full = k_in.copy()
        k_full[:2] /= 512 / 1920
        k = k_full.copy()
        k[0] *= W / 1920
        k[1] *= H / 1280
        K.append(k)
        D.append(info["inputs"][c]["D"])
        T.append(info["inputs"][c]["T_base_cam"])
    return GroundWarp(np.stack(K), np.array(D), np.array(T), (H, W), np.array(info["target"]["K"]),
                      info["target"]["res"], device)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    root = Path(args.dataset)
    info = json.load(open(root / "info.json"))
    idx = json.load(open(root / "features" / "index.json"))["idx"]
    meta = {r["idx"]: r for r in map(json.loads, open(root / "meta.jsonl"))}
    Tb = np.array([meta[i]["T_splat_base"] for i in idx])
    Tc = np.array([meta[i]["T_splat_chase"] for i in idx])
    T_base_chase = torch.from_numpy(np.linalg.inv(Tb) @ Tc).float().cuda()
    up = torch.from_numpy(up_in_base(Tb, info["world_up"])).float().cuda()
    inp = np.load(root / "features" / "inputs_u8.npy", mmap_mode="r")
    warp, taesd = warp_for(root), load_taesd()
    N = len(idx)
    lat = np.lib.format.open_memmap(root / "features" / "warp_latents.npy", "w+", np.float16, (N, 4, 32, 32))
    val = np.zeros(N, np.float16)
    previews = []
    for s in tqdm(range(0, N, args.batch), desc="warp"):
        x = torch.from_numpy(np.ascontiguousarray(inp[s:s + args.batch])).cuda()
        x = x.permute(0, 1, 4, 2, 3).float() / 255                       # (B, 3cams, 3, H, W)
        w, v = warp(x, T_base_chase[s:s + len(x)], up[s:s + len(x)])
        lat[s:s + len(x)] = taesd.encode(w * 2 - 1).latents.cpu().numpy().astype(np.float16)
        val[s:s + len(x)] = v.mean((1, 2, 3)).cpu().numpy()
        if s % (args.batch * 25) == 0:
            i = idx[s]
            front = cv2.resize(cv2.cvtColor(np.ascontiguousarray(inp[s, 1]), cv2.COLOR_RGB2BGR), (384, 256))
            wi = cv2.cvtColor((w[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            tg = cv2.imread(str(root / "target/rgb" / f"{i:06d}.png"))
            previews.append(np.concatenate([front, wi, tg], 1))
    lat.flush()
    np.save(root / "features" / "warp_valid.npy", val)
    cv2.imwrite(str(root / "previews" / "warp_samples.jpg"), np.concatenate(previews[:8], 0),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote warp latents {N} frames, mean valid {float(val.mean()):.3f}")


if __name__ == "__main__":
    main()
