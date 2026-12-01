"""Turn finished Isaac episodes (isaac/rv_gen.py) into training features, same layout as chase_v0.

Per episode -> datasets/isaac_v1/<episode>/
  target/rgb -> symlink to the episode's chase/ folder (TRUE chase-camera images, 256x256)
  features/index.json        frame indices
  features/valid.npy         generator validity flag (chase camera not inside geometry, robot visible)
  features/latents.npy       (N, 4, 32, 32) f16  SD-VAE latents of the chase images (scaled)
  features/loss_weight.npy   (N, 32, 32)    u8   0 on the ego robot (dilated 8 px): the robot is drawn
                                                  from its 3D model at display time, like Tesla's car
  features/chase_rays.npy    (N, 256, 6)    f32  Plücker rays of the DiT tokens, robot base frame
  features/cam_rays.npy      (4, 256, 3)    f32  ray of every DINOv2 token of the 4 ego cameras, base frame
  features/inputs_u8.npy     (N, 4, 224, 224, 3) ego images front/left/back/right for DINOv2 (16x16 tokens)
  features/warp_latents.npy  (N, 4, 32, 32) f16  geometric prior: the ego images of the current frame AND
                                                  the last 2 s, back-projected with their depth (the robot's
                                                  depth sensors) and z-buffered into the chase view (TAESD)
  previews/warp_samples.jpg  front | warp prior | target
An episode is done when features/DONE exists; the script skips those, so it can run repeatedly while
the generator is still producing episodes.

Usage:
    python scripts/isaac_prep.py [--src ~/dataset/isaac_rv_v1] [--limit 5]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from realityview.model.rays import chase_plucker
from realityview.paths import WORK_DIR
from realityview.pretrained import load_taesd, load_vae, vae_encode

IN_HW = 224
GRID = 16
PAST = (0, 3, 6, 10, 15, 20)    # frames (10 fps) whose images feed the geometric prior
SPLAT_RES = 128                 # z-buffer resolution of the prior (upsampled to 256)


def pinhole_rays(K, T_base_cam, res, grid):
    c = (np.arange(grid) + 0.5) * res / grid
    uu, vv = np.meshgrid(c, c)
    d = np.stack([uu.ravel(), vv.ravel(), np.ones(grid * grid)], -1) @ np.linalg.inv(K).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return (d @ np.asarray(T_base_cam)[:3, :3].T).astype(np.float32)


def loss_weight(robot_mask: torch.Tensor) -> torch.Tensor:
    r = F.max_pool2d(robot_mask[:, None].float(), 17, stride=1, padding=8)
    return (F.max_pool2d(r, 8)[:, 0] < 0.5).to(torch.uint8)


@torch.no_grad()
def warp_prior(rgb, depth, T_wc, K_ego, T_wchase, K_chase, i, res_out=256, past=PAST, ret_depth=False):
    """rgb (N,4,h,w,3) u8 GPU, depth (N,4,h,w) f32 GPU, T_wc (N,4,4,4), T_wchase (N,4,4) -> (3,256,256) + valid
    (+ chase-camera z-depth of the visible points, 0 where empty, if ret_depth). past: frame offsets used
    ((0,) = current frame only, no spatial memory)."""
    N, C, h, w, _ = rgb.shape
    dev = rgb.device
    Kin = torch.as_tensor(K_ego, dtype=torch.float32, device=dev)
    v, u = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    ray = torch.stack([(u - Kin[0, 2]) / Kin[0, 0], (v - Kin[1, 2]) / Kin[1, 1], torch.ones_like(u)], -1)  # (h,w,3)
    pts, cols, age = [], [], []
    for k in past:
        s = i - k
        if s < 0:
            continue
        z = depth[s]                                                  # (4,h,w)
        p = ray[None] * z[..., None]                                  # camera frame
        R, t = T_wc[s, :, :3, :3], T_wc[s, :, :3, 3]
        pw = torch.einsum("cij,chwj->chwi", R, p) + t[:, None, None]
        ok = z > 0.05
        pts.append(pw[ok]); cols.append(rgb[s][ok].float() / 255)
        age.append(torch.full((int(ok.sum()),), float(k), device=dev))
    pw, col, age = torch.cat(pts), torch.cat(cols), torch.cat(age)
    Tc = torch.linalg.inv(T_wchase[i])
    pc = pw @ Tc[:3, :3].T + Tc[:3, 3]
    sc = SPLAT_RES / res_out
    Kc = torch.as_tensor(K_chase, dtype=torch.float32, device=dev)
    zc = pc[:, 2]
    keep = zc > 0.1
    pc, zc, col, age = pc[keep], zc[keep], col[keep], age[keep]
    uu = (Kc[0, 0] * pc[:, 0] / zc + Kc[0, 2]) * sc
    vv = (Kc[1, 1] * pc[:, 1] / zc + Kc[1, 2]) * sc
    inb = (uu >= 0) & (uu < SPLAT_RES) & (vv >= 0) & (vv < SPLAT_RES)
    uu, vv, zc, col, age = uu[inb].long(), vv[inb].long(), zc[inb], col[inb], age[inb]
    lin = vv * SPLAT_RES + uu
    key = zc + 0.02 * age            # older observations lose ties (moving objects leave fewer ghosts)
    zbuf = torch.full((SPLAT_RES * SPLAT_RES,), 1e9, device=dev).scatter_reduce(0, lin, key, "amin")
    win = key <= zbuf[lin] + 1e-4
    img = torch.zeros(SPLAT_RES * SPLAT_RES, 3, device=dev)
    img[lin[win]] = col[win]
    valid = (zbuf < 1e8).float()
    dep = torch.zeros(SPLAT_RES * SPLAT_RES, device=dev)
    dep[lin[win]] = zc[win]
    img = img.view(SPLAT_RES, SPLAT_RES, 3).permute(2, 0, 1)[None]
    valid = valid.view(1, 1, SPLAT_RES, SPLAT_RES)
    # fill 1-px holes: average of valid neighbours
    num = F.avg_pool2d(img * valid, 3, 1, 1)
    den = F.avg_pool2d(valid, 3, 1, 1)
    img = torch.where(valid > 0, img, num / den.clamp_min(1e-6))
    valid = torch.maximum(valid, (den > 0).float())
    img = F.interpolate(img, size=(res_out, res_out), mode="bilinear", align_corners=False)
    valid = F.interpolate(valid, size=(res_out, res_out), mode="nearest")
    if ret_depth:
        dep = F.interpolate(dep.view(1, 1, SPLAT_RES, SPLAT_RES), size=(res_out, res_out), mode="nearest")[0, 0]
        return (img * valid)[0], valid[0, 0], dep
    return (img * valid)[0], valid[0, 0]


def frame_valid(ep_dir: Path, meta: list[dict]) -> np.ndarray:
    """Generator validity AND a non-blank chase image (dark unlit corners of some scenes render pure black:
    camera images and target both black, nothing to learn from)."""
    ok = np.array([m["valid"] for m in meta])
    for i in np.where(ok)[0]:
        im = cv2.imread(str(ep_dir / f"chase/{i:06d}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        ok[i] = im.std() > 1
    return ok


@torch.no_grad()
def prep(ep_dir: Path, out: Path, vae, taesd):
    info = json.load(open(ep_dir / "info.json"))
    meta = [json.loads(l) for l in open(ep_dir / "meta.jsonl")]
    N = len(meta)
    f = out / "features"
    f.mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(exist_ok=True)
    (out / "target").mkdir(exist_ok=True)
    if not (out / "target" / "rgb").exists():
        os.symlink(ep_dir / "chase", out / "target" / "rgb")
    json.dump(dict(idx=list(range(N))), open(f / "index.json", "w"))
    valid = frame_valid(ep_dir, meta)
    np.save(f / "valid.npy", valid)
    T_wb = np.array([m["T_world_base"] for m in meta])
    T_wc = np.array([m["T_world_ego"] for m in meta])            # (N,4,4,4)
    T_wch = np.array([m["T_world_chase"] for m in meta])
    T_bch = np.linalg.inv(T_wb) @ T_wch
    Kch = np.array(info["chase"]["K"])
    np.save(f / "chase_rays.npy", chase_plucker(Kch, T_bch, info["chase"]["res"], GRID))
    Ke = np.array(info["ego"]["K"])
    Kin = Ke.copy(); Kin[:2] *= IN_HW / info["ego"]["res"]
    np.save(f / "cam_rays.npy", np.stack([pinhole_rays(Kin, T, IN_HW, GRID) for T in info["ego"]["T_base_cam"]]))

    inp = np.lib.format.open_memmap(f / "inputs_u8.npy", "w+", np.uint8, (N, 4, IN_HW, IN_HW, 3))
    half = info["ego"]["res"] // 2
    rgb_s = np.empty((N, 4, half, half, 3), np.uint8)
    dep_s = np.empty((N, 4, half, half), np.float32)
    for i in range(N):
        for c in range(4):
            im = cv2.cvtColor(cv2.imread(str(ep_dir / f"ego/cam{c}/{i:06d}.jpg")), cv2.COLOR_BGR2RGB)
            inp[i, c] = cv2.resize(im, (IN_HW, IN_HW), interpolation=cv2.INTER_AREA)
            rgb_s[i, c] = cv2.resize(im, (half, half), interpolation=cv2.INTER_AREA)
        d = np.load(ep_dir / f"ego_depth/{i:06d}.npz")["depth"].astype(np.float32)
        dep_s[i] = d[:, ::2, ::2]
    inp.flush()

    lat = np.empty((N, 4, 32, 32), np.float16)
    wts = np.empty((N, 32, 32), np.uint8)
    wlat = np.empty((N, 4, 32, 32), np.float16)
    rgb_g, dep_g = torch.from_numpy(rgb_s).cuda(), torch.from_numpy(dep_s).cuda()
    Kh = Ke.copy(); Kh[:2] *= 0.5
    T_wc_g = torch.from_numpy(T_wc).float().cuda()
    T_wch_g = torch.from_numpy(T_wch).float().cuda()
    prev_rows = []
    for s in range(0, N, 16):
        idx = range(s, min(N, s + 16))
        tg = torch.from_numpy(np.stack([cv2.cvtColor(cv2.imread(str(ep_dir / f"chase/{i:06d}.png")), cv2.COLOR_BGR2RGB)
                                        for i in idx])).cuda().permute(0, 3, 1, 2).float() / 255
        rm = torch.from_numpy(np.stack([np.load(ep_dir / f"chase_aux/{i:06d}.npz")["robot_mask"] for i in idx])).cuda()
        lat[s:s + len(idx)] = torch.cat([vae_encode(vae, x) for x in tg.split(4)]).cpu().numpy().astype(np.float16)
        wts[s:s + len(idx)] = loss_weight(rm).cpu().numpy()
        wi = torch.stack([warp_prior(rgb_g, dep_g, T_wc_g, Kh, T_wch_g, Kch, i)[0] for i in idx])
        wlat[s:s + len(idx)] = taesd.encode(wi * 2 - 1).latents.cpu().numpy().astype(np.float16)
        if s % 96 == 0:
            prev_rows.append(np.concatenate([cv2.resize(rgb_s[s, 0], (256, 256)),
                                             (wi[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                             (tg[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)], 1))
    np.save(f / "latents.npy", lat)
    np.save(f / "loss_weight.npy", wts)
    np.save(f / "warp_latents.npy", wlat)
    cv2.imwrite(str(out / "previews" / "warp_samples.jpg"), cv2.cvtColor(np.concatenate(prev_rows, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump(dict(episode=info["episode"], n=N, valid=int(valid.sum()),
                   robot=info["episode"]["robot"], robot_class=info["robot_class"], env=info["episode"]["env"],
                   split=info["episode"]["split"]), open(out / "info.json", "w"), indent=1)
    (f / "DONE").touch()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.expanduser("~/dataset/isaac_rv_v1"))
    ap.add_argument("--dst", default=str(WORK_DIR / "datasets" / "isaac_v1"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--revalidate", action="store_true",
                    help="only recompute features/valid.npy (+ info.json count) of prepared episodes, then exit")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    eps = sorted(p for p in src.glob("*/ep*") if p.is_dir() and not p.name.endswith(".partial")
                 and (p / "info.json").exists())
    if args.revalidate:
        changed = 0
        for p in eps:
            f = dst / p.name / "features"
            if not (f / "DONE").exists():
                continue
            old = np.load(f / "valid.npy")
            new = frame_valid(p, [json.loads(l) for l in open(p / "meta.jsonl")])
            if (old != new).any():
                np.save(f / "valid.npy", new)
                inf = json.load(open(dst / p.name / "info.json"))
                inf["valid"] = int(new.sum())
                json.dump(inf, open(dst / p.name / "info.json", "w"), indent=1)
                changed += int((old != new).sum())
                print(f"{p.name}: {int((old != new).sum())} blank frames now invalid", flush=True)
        print(f"revalidated {len(eps)} episodes, {changed} frames changed")
        return
    todo = [p for p in eps if not (dst / p.name / "features" / "DONE").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(eps)} finished episodes, {len(todo)} to prepare", flush=True)
    vae, taesd = load_vae(), load_taesd()
    for k, p in enumerate(todo):
        prep(p, dst / p.name, vae, taesd)
        print(f"[{k + 1}/{len(todo)}] {p.name}", flush=True)


if __name__ == "__main__":
    main()
