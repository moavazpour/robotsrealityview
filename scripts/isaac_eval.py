"""Evaluate a ChaseDiT trained on the Isaac data on held-out episodes; metrics + demo videos.

For every evaluation episode the model runs as it would on the robot: frame by frame, each frame from
its own geometric prior (noised to --s-warm), the previous output as temporal conditioning. Scored
against the TRUE chase-camera image (PSNR / SSIM / LPIPS, robot pixels excluded: on the robot the robot
itself is drawn from its 3D model, like the car in Tesla's view). Baseline: the geometric prior alone.

Demo video per episode: top = the 4 on-board cameras (model input), bottom = geometric prior | model
output (robot model composited) | ground truth.

Usage:
    python scripts/isaac_eval.py --ckpt runs/isaac_c5/checkpoints/best.pt --n-episodes 8 --video-seconds 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_multi  # noqa: E402
from train_dit import Metrics, decode  # noqa: E402
from train_multi import MultiData, tokens  # noqa: E402

from realityview.model.diffusion import euler_sample, noisy  # noqa: E402
from realityview.model.dit import ChaseDiT  # noqa: E402
from realityview.paths import WORK_DIR  # noqa: E402
from realityview.pretrained import load_dino, load_taesd, load_vae  # noqa: E402


def to_u8(x):
    return (x.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ds-root", default=str(WORK_DIR / "datasets" / "isaac_v1"))
    ap.add_argument("--episodes", nargs="*", default=None, help="default: all val_unseen + val_seen episodes")
    ap.add_argument("--n-episodes", type=int, default=0)
    ap.add_argument("--s-warm", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--tau-prev", type=float, default=0.1)
    ap.add_argument("--video-seconds", type=float, default=30)
    ap.add_argument("--decoder", choices=["vae", "taesd"], default="vae")
    ap.add_argument("--tag", default="final")
    args = ap.parse_args()
    root = Path(args.ds_root)
    train_multi.DS_ROOT = root
    st = torch.load(args.ckpt, map_location="cuda")
    cfg = st["config"]
    if args.episodes is None:
        infos = {p.parent.name: json.load(open(p)) for p in sorted(root.glob("*/info.json"))
                 if (p.parent / "features" / "DONE").exists()}
        args.episodes = [k for k, v in infos.items() if v["split"] == "val_unseen"] + \
                        [k for k, v in infos.items() if v["split"] == "val_seen"]
    if args.n_episodes:
        args.episodes = args.episodes[: args.n_episodes]
    d = MultiData(args.episodes, st["lat_std"])
    model = ChaseDiT(cfg.get("size", "S"), warp=True, n_cams=int(d.in_shape[0])).cuda().eval()
    model.load_state_dict(st["ema"])
    dino, metrics = load_dino(), Metrics()
    dec = load_vae() if args.decoder == "vae" else load_taesd()
    out_dir = WORK_DIR / "outputs" / "eval" / Path(args.ckpt).parents[1].name / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for k, ep in enumerate(args.episodes):
        info = json.load(open(root / ep / "info.json"))
        src = Path(str((root / ep / "target" / "rgb").resolve())).parent
        g_all = np.where(d.mis_np == k)[0]
        g_all = g_all[np.argsort(d.idx[g_all])]
        gen = torch.Generator(device="cuda").manual_seed(0)
        acc = {m: dict(psnr=[], ssim=[], lpips=[]) for m in ("model", "prior")}
        writer = imageio.get_writer(out_dir / f"{ep}_demo.mp4", fps=10, codec="libx264", quality=7, macro_block_size=8)
        prev, t0, flick, last = None, time.time(), [], None
        for s in range(0, len(g_all), 32):
            g = g_all[s:s + 32]
            gt = torch.from_numpy(g).cuda()
            im = torch.from_numpy(d.images(g)).cuda()
            tok = tokens(dino, im, augment=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctx = model.encode_context(tok, d.rays[d.mis[gt]])
            zs = []
            for j in range(len(g)):
                q = gt[j:j + 1]
                eps = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
                zw = d.zw(q)
                if prev is None:
                    zp, tau = torch.randn_like(eps), torch.ones(1, device="cuda")
                else:
                    tau = torch.full((1,), args.tau_prev, device="cuda")
                    zp = noisy(prev, torch.randn((1, 4, 32, 32), generator=gen, device="cuda"), tau)
                sw = 1.0 if prev is None else args.s_warm
                z0 = noisy(zw, eps, torch.tensor([sw], device="cuda"))
                n_steps = 20 if prev is None else args.steps
                z = euler_sample(model, ctx[j:j + 1], d.chase[q], zp, tau, n_steps, z0, sw, z_warp=zw)
                zs.append(z)
                prev = z
            pred = decode(dec, torch.cat(zs), d.lat_std)
            prior = decode(dec, d.zw(gt), d.lat_std)
            tgt = d.target_imgs(g)
            vm = torch.from_numpy(d.valid[g]).cuda()   # score only valid frames (all are generated)
            if vm.any():
                for name, x in (("model", pred), ("prior", prior)):
                    r = metrics(x[vm], tgt[vm], d.w[gt][vm])
                    for key in r:
                        acc[name][key].append(r[key] * int(vm.sum()))
            seq = pred if last is None else torch.cat([last, pred])
            flick.append(float((seq[1:] - seq[:-1]).abs().mean((1, 2, 3)).sum()))
            last = pred[-1:]
            for j, p in enumerate(g):
                i = int(d.idx[p])
                if i >= args.video_seconds * 10:
                    break
                mask = np.load(src / f"chase_aux/{i:06d}.npz")["robot_mask"].astype(bool)
                tg, pr, wi = to_u8(tgt[j]), to_u8(pred[j]), to_u8(prior[j])
                pr[mask] = tg[mask]            # robot drawn from its 3D model (known pose), Tesla-style
                cams = np.concatenate([cv2.resize(d.inputs[k][d.local[p], c], (240, 240)) for c in range(4)], 1)
                bottom = np.concatenate([cv2.resize(x, (320, 320)) for x in (wi, pr, tg)], 1)
                frame = np.concatenate([cams, bottom], 0)
                for txt, x, y in (("on-board cameras: front / left / back / right (model input)", 8, 20),
                                  ("geometric prior", 8, 262), ("model output", 328, 262), ("ground truth", 648, 262)):
                    cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
                writer.append_data(frame)
        writer.close()
        n = len(g_all)
        nv = max(int(d.valid[g_all].sum()), 1)
        res = dict(episode=ep, env=info["env"], robot=info["robot"], robot_class=info["robot_class"],
                   split=info["split"], n_frames=n, n_valid=nv, seconds=round(time.time() - t0, 1),
                   flicker=sum(flick) / (n - 1))
        for name in acc:
            res |= {f"{name}_{key}": sum(v) / nv for key, v in acc[name].items()}
        print(json.dumps(res), flush=True)
        results.append(res)
    summ = {}
    for split in sorted(set(r["split"] for r in results)):
        rs = [r for r in results if r["split"] == split]
        summ[split] = {key: float(np.mean([r[key] for r in rs])) for key in rs[0] if key.startswith(("model_", "prior_"))}
    json.dump(dict(results=results, summary=summ, settings=vars(args)), open(out_dir / "results.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
