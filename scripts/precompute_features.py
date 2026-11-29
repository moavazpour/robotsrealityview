"""Pre-compute everything the DiT needs, once per mission (frozen encoders run here, not in training).

Writes into <dataset>/features/:
  dino_tokens.npy   (N, 3, 330, 384) float16  DINOv2 ViT-S/14 patch tokens of left/front/right
                                              (inputs resized 512x341 -> 308x210 = 22x15 patches)
  latents.npy       (N, 4, 32, 32)  float16  SD-VAE posterior mean of the target, x 0.18215
  loss_weight.npy   (N, 32, 32)     uint8    1 = pixel counts in the loss, 0 = masked (see below)
  chase_rays.npy    (N, 256, 6)     float32  Plücker rays of the 16x16 DiT tokens, base frame
  cam_rays.npy      (3, 330, 3)     float32  input-camera ray directions per DINO token, base frame
  index.json        frame idx order of the arrays + shapes + VAE reconstruction check

Latent loss mask (one latent cell = 8x8 target pixels):
  masked if ANY pixel of the cell (after dilating the robot mask by 8 px) belongs to
  the robot (the VAE's receptive field mixes neighbouring pixels), or if the cell's
  mean splat alpha < 0.5 (empty / unseen render).

Usage:
    python scripts/precompute_features.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from realityview.model.rays import chase_plucker, input_camera_rays
from realityview.paths import MISSION, WORK_DIR
from realityview.pretrained import (DINO_INPUT_HW, dino_tokens, load_dino, load_vae, vae_decode,
                                    vae_encode)

CAMS = ("hdr_left", "hdr_front", "hdr_right")
GRID = 16  # DiT tokens per side: 32x32 latent, patch 2


def latent_loss_weight(robot_mask: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """robot_mask, alpha: (B, 256, 256) in {0,1} / [0,1] -> (B, 32, 32) weight in {0,1}."""
    robot = F.max_pool2d(robot_mask[:, None].float(), 17, stride=1, padding=8)  # dilate 8 px
    robot = F.max_pool2d(robot, 8)[:, 0]                                            # any pixel in cell
    a = F.avg_pool2d(alpha[:, None].float(), 8)[:, 0]
    return ((robot < 0.5) & (a >= 0.5)).to(torch.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(WORK_DIR / "datasets" / "chase_v0" / MISSION))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--skip-dino", action="store_true", help="no dino_tokens.npy (DINOv2 runs online in training)")
    args = ap.parse_args()

    root = Path(args.dataset)
    out = root / "features"
    out.mkdir(exist_ok=True)
    info = json.load(open(root / "info.json"))
    meta = [json.loads(l) for l in open(root / "meta.jsonl")]
    idx = [m["idx"] for m in meta]
    N = len(idx)
    Hd, Wd = DINO_INPUT_HW
    ntok = (Hd // 14) * (Wd // 14)

    # ---- geometry (cheap, CPU)
    cam_rays = np.stack([
        input_camera_rays(np.array(info["inputs"][c]["K"]) * np.array([[1920 / 512], [1920 / 512], [1]]),
                          np.array(info["inputs"][c]["D"]), np.array(info["inputs"][c]["T_base_cam"]),
                          (1920, 1280), (Wd // 14, Hd // 14))
        for c in CAMS])
    np.save(out / "cam_rays.npy", cam_rays)
    Tb = np.array([m["T_splat_base"] for m in meta])
    Tc = np.array([m["T_splat_chase"] for m in meta])
    T_base_chase = np.linalg.inv(Tb) @ Tc
    np.save(out / "chase_rays.npy", chase_plucker(np.array(info["target"]["K"]), T_base_chase,
                                                  info["target"]["res"], GRID))

    # ---- frozen encoders (GPU)
    vae = load_vae()
    dino = None if args.skip_dino else load_dino()
    tok = None if args.skip_dino else np.lib.format.open_memmap(out / "dino_tokens.npy", "w+", np.float16,
                                                                (N, 3, ntok, 384))
    lat = np.lib.format.open_memmap(out / "latents.npy", "w+", np.float16, (N, 4, 32, 32))
    wts = np.lib.format.open_memmap(out / "loss_weight.npy", "w+", np.uint8, (N, 32, 32))
    psnr_rec, n_rec = 0.0, 0
    for s in tqdm(range(0, N, args.batch), desc="features"):
        b = idx[s:s + args.batch]
        if dino is not None:
            ims = np.stack([[cv2.cvtColor(cv2.resize(cv2.imread(str(root / "inputs" / c / f"{i:06d}.jpg")),
                                                     (Wd, Hd), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                             for c in CAMS] for i in b])  # (B, 3, H, W, 3)
            x = torch.from_numpy(ims).cuda().permute(0, 1, 4, 2, 3).float().div(255).flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t = dino_tokens(dino, x)
            tok[s:s + len(b)] = t.view(len(b), 3, ntok, 384).float().cpu().numpy().astype(np.float16)

        tg = np.stack([cv2.cvtColor(cv2.imread(str(root / "target/rgb" / f"{i:06d}.png")), cv2.COLOR_BGR2RGB)
                       for i in b])
        y = torch.from_numpy(tg).cuda().permute(0, 3, 1, 2).float().div(255)
        z = torch.cat([vae_encode(vae, yc) for yc in y.split(4)])  # small fp32 chunks: fits next to a training run
        lat[s:s + len(b)] = z.cpu().numpy().astype(np.float16)
        aux = [np.load(root / "target/aux" / f"{i:06d}.npz") for i in b]
        rm = torch.from_numpy(np.stack([a["robot_mask"] for a in aux])).cuda()
        al = torch.from_numpy(np.stack([a["alpha"] for a in aux])).cuda().float() / 255
        wts[s:s + len(b)] = latent_loss_weight(rm, al).cpu().numpy()
        if s % (args.batch * 8) == 0:  # VAE reconstruction quality = ceiling for any latent model
            rec = torch.cat([vae_decode(vae, zc) for zc in z.split(4)])
            psnr_rec += float((10 * torch.log10(1 / ((rec - y) ** 2).mean((1, 2, 3)))).sum())
            n_rec += len(b)
    if tok is not None:
        tok.flush()
    lat.flush(), wts.flush()

    json.dump(dict(idx=idx, cams=list(CAMS), dino_input_hw=[Hd, Wd], dino_grid=[Hd // 14, Wd // 14],
                   latent_scale=0.18215, dit_grid=GRID, latent_std=float(np.asarray(lat).astype(np.float32).std()),
                   loss_weight_mean=float(np.asarray(wts).mean()),
                   vae_recon_psnr_db=round(psnr_rec / max(n_rec, 1), 2), vae_recon_n=n_rec),
              open(out / "index.json", "w"), indent=1)
    print(json.load(open(out / "index.json")) | {"idx": f"{N} frames"})


if __name__ == "__main__":
    main()
