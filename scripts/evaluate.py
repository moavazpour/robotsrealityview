"""Final evaluation of a trained ChaseDiT on whole held-out missions, plus demo videos.

For every val mission the model runs over the ENTIRE mission in time order, exactly as it would
live: frame 1 cold (20 steps), every next frame warm-started from the model's own previous output
(3 steps); the sequence restarts cold only where frames are missing (gap > 0.3 s).
Metrics vs the splat-teacher target, with robot / empty-render pixels masked:
PSNR, SSIM, LPIPS (AlexNet), flicker (mean |frame_t - frame_t-1|, vs the target's own).
Cold-start (20-step) metrics on 200 evenly spaced frames are reported too.

Demo video per mission (outputs/eval/<run>/<mission>_demo.mp4):
  top:    the three real on-board cameras (left | front | right)  -- the model's only input
  bottom: teacher target (splat render) | model output, robot placeholder box drawn in orange

Usage:
    python scripts/evaluate.py --ckpt runs/multi_c_s/checkpoints/best.pt \
        --val 2024-11-04-10-57-34 2024-11-25-14-57-08
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_dit import Metrics, decode  # noqa: E402
from train_multi import BRIDGE, DS_ROOT, MultiData, source, tokens  # noqa: E402

from realityview.model.diffusion import euler_sample, noisy  # noqa: E402
from realityview.model.dit import ChaseDiT  # noqa: E402
from realityview.paths import WORK_DIR  # noqa: E402
from realityview.pretrained import load_dino, load_taesd, load_vae  # noqa: E402
from realityview.render import ROBOT_BOX, project_points  # noqa: E402


def robot_outline(img: np.ndarray, T_base, T_chase, K) -> np.ndarray:
    pw = ROBOT_BOX @ np.asarray(T_base)[:3, :3].T + np.asarray(T_base)[:3, 3]
    uv, z = project_points(np.asarray(T_chase), K, pw)
    if (z > 0.1).all():
        uv = uv.round().astype(int)
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    cv2.line(img, tuple(uv[i]), tuple(uv[j]), (255, 140, 0), 2, cv2.LINE_AA)
    return img


@torch.no_grad()
def cold_sample(model, ctx, chase, z_warp, eps, cold_from_warp: float, steps: int = 20):
    """First frame / no history. cold_from_warp = s > 0 starts from the warp prior noised to level s
    (like a warm start, with the geometric preview in place of the previous output) and integrates
    s -> 0 in proportionally fewer steps; 0 starts from pure noise."""
    n = len(eps)
    no_prev, ones = torch.randn_like(eps), torch.ones(n, device="cuda")
    if BRIDGE["on"]:  # bridge model: start at the warp prior itself
        return euler_sample(model, ctx, chase, no_prev, ones, BRIDGE["steps"], source(eps, z_warp), 1.0,
                            z_warp=z_warp)
    if cold_from_warp > 0 and z_warp is not None:
        s = cold_from_warp
        z0 = noisy(z_warp, eps, torch.full((n,), s, device="cuda"))
        return euler_sample(model, ctx, chase, no_prev, ones, max(2, round(steps * s)), z0, s, z_warp=z_warp)
    return euler_sample(model, ctx, chase, no_prev, ones, steps, eps, 1.0, z_warp=z_warp)


@torch.no_grad()
def run_mission(model, dino, vae, metrics, d: MultiData, k: int, out_dir: Path, video_s: float,
                warm_steps=3, s_warm=0.5, tau_prev=0.1, max_frames=0, cold_from_warp=0.0, frame_init="prev"):
    m = d.missions[k]
    meta = {r["idx"]: r for r in map(json.loads, open(DS_ROOT / m / "meta.jsonl"))}
    K = np.array(json.load(open(DS_ROOT / m / "info.json"))["target"]["K"])
    g_all = np.where(d.mis_np == k)[0]
    g_all = g_all[np.argsort(d.idx[g_all])]
    if max_frames:  # quick sweeps: a contiguous stretch from the middle of the mission
        mid = len(g_all) // 2
        g_all = g_all[max(0, mid - max_frames // 2):mid + max_frames // 2]
    t_all = np.array([meta[int(d.idx[p])]["t_rel"] for p in g_all])
    gen = torch.Generator(device="cuda").manual_seed(0)
    acc = dict(psnr=[], ssim=[], lpips=[])
    flick, flick_t, n_cold = [], [], 0
    writer = imageio.get_writer(out_dir / f"{m}_demo.mp4", fps=10, codec="libx264", quality=7,
                                macro_block_size=8)
    n_video = int(video_s * 10)
    prev_z, prev_img, prev_tgt, prev_t = None, None, None, None
    t0 = time.time()
    for s in range(0, len(g_all), 64):
        g = g_all[s:s + 64]
        gt = torch.from_numpy(g).cuda()
        im = torch.from_numpy(d.images(g)).cuda()
        tok = tokens(dino, im, augment=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(tok, d.rays[d.mis[gt]])
        zs = []
        for j, p in enumerate(g):
            q = gt[j:j + 1]
            eps = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
            restart = prev_z is None or t_all[s + j] - prev_t > 0.3
            if restart:
                z = cold_sample(model, ctx[j:j + 1], d.chase[q], d.zw(q), eps, cold_from_warp)
                n_cold += 1
            elif BRIDGE["on"]:  # bridge: every frame starts at its own warp; previous output conditions it
                tau = torch.full((1,), tau_prev, device="cuda")
                zp = noisy(prev_z, torch.randn((1, 4, 32, 32), generator=gen, device="cuda"), tau)
                z = euler_sample(model, ctx[j:j + 1], d.chase[q], zp, tau, BRIDGE["steps"],
                                 source(eps, d.zw(q)), 1.0, z_warp=d.zw(q))
            else:
                tau = torch.full((1,), tau_prev, device="cuda")
                zp = noisy(prev_z, torch.randn((1, 4, 32, 32), generator=gen, device="cuda"), tau)
                # start point: previous output (classic warm start) or the current frame's warp prior;
                # the previous output is always given as temporal conditioning (zp)
                base = d.zw(q) if (frame_init == "warp" and d.warp is not None) else prev_z
                z = euler_sample(model, ctx[j:j + 1], d.chase[q], zp, tau, warm_steps,
                                 noisy(base, eps, torch.tensor([s_warm], device="cuda")), s_warm,
                                 z_warp=d.zw(q))
            zs.append(z)
            prev_z, prev_t = z, t_all[s + j]
        pred = decode(vae, torch.cat(zs), d.lat_std)
        wimg = None if d.warp is None else decode(vae, d.zw(gt), d.lat_std)  # what the warp prior shows
        tgt = d.target_imgs(g)
        r = metrics(pred, tgt, d.w[gt])
        for key in acc:
            acc[key].append(r[key] * len(g))
        seq_pred = pred if prev_img is None else torch.cat([prev_img, pred])
        seq_tgt = tgt if prev_tgt is None else torch.cat([prev_tgt, tgt])
        flick.append(float((seq_pred[1:] - seq_pred[:-1]).abs().mean((1, 2, 3)).sum()))
        flick_t.append(float((seq_tgt[1:] - seq_tgt[:-1]).abs().mean((1, 2, 3)).sum()))
        prev_img, prev_tgt = pred[-1:], tgt[-1:]
        # demo frames
        for j, p in enumerate(g):
            if s + j >= n_video:
                break
            cams = [cv2.resize(d.inputs[k][d.local[p], c], (320, 216)) for c in range(3)]
            top = np.concatenate(cams, 1)
            mr = meta[int(d.idx[p])]
            tg = (tgt[j].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pr = (pred[j].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pr = robot_outline(np.ascontiguousarray(pr), mr["T_splat_base"], mr["T_splat_chase"], K)
            tg = robot_outline(np.ascontiguousarray(tg), mr["T_splat_base"], mr["T_splat_chase"], K)
            if wimg is None:
                panels = [tg, pr]
                labels = [("teacher (splat render)", 8), ("model output (3 cameras only)", 488)]
            else:
                wi = (wimg[j].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                panels = [wi, tg, pr]
                labels = [("geometric warp (input)", 8), ("teacher (splat)", 328), ("model output", 648)]
            side = 960 // len(panels)
            bottom = np.concatenate([cv2.resize(x, (side, side)) for x in panels], 1)
            frame = np.zeros((216 + side + (-side % 8), 960, 3), np.uint8)
            frame[:216] = top
            frame[216:216 + side] = bottom
            for txt, x, y in [("on-board cameras (model input)", 8, 20)] + [(t, x, 236) for t, x in labels]:
                cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
            writer.append_data(frame)
    writer.close()
    n = len(g_all)
    res = {key: sum(v) / n for key, v in acc.items()}
    res |= dict(mission=m, n_frames=n, n_cold_restarts=n_cold, flicker=sum(flick) / (n - 1),
                target_flicker=sum(flick_t) / (n - 1), seconds=round(time.time() - t0, 1))
    # cold-start reference on 200 evenly spaced frames
    gc = g_all[np.linspace(0, n - 1, min(200, n)).round().astype(int)]
    gct = torch.from_numpy(gc).cuda()
    tokc = torch.cat([tokens(dino, torch.from_numpy(d.images(gc[i:i + 64])).cuda(), False)
                      for i in range(0, len(gc), 64)])
    zs = []
    for i in range(0, len(gc), 32):
        q = gct[i:i + 32]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(tokc[i:i + 32], d.rays[d.mis[q]])
        z = torch.randn((len(q), 4, 32, 32), generator=gen, device="cuda")
        zs.append(cold_sample(model, ctx, d.chase[q], d.zw(q), z, cold_from_warp))
    rc = metrics(decode(vae, torch.cat(zs), d.lat_std), d.target_imgs(gc), d.w[gct])
    res |= {f"cold_{k_}": v for k_, v in rc.items()}
    rv = metrics(decode(vae, d.lat[gct], d.lat_std), d.target_imgs(gc), d.w[gct])
    res |= {f"ceiling_vae_{k_}": v for k_, v in rv.items()}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--video-seconds", type=float, default=120.0)
    ap.add_argument("--s-warm", type=float, default=0.5, help="noise level the warm start begins at")
    ap.add_argument("--warm-steps", type=int, default=3)
    ap.add_argument("--tau-prev", type=float, default=0.1)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole mission")
    ap.add_argument("--bridge-steps", type=int, default=0, help="Euler steps for bridge models (0 = from config)")
    ap.add_argument("--frame-init", choices=["prev", "warp"], default="prev",
                    help="start point of every non-first frame: previous output or current warp prior")
    ap.add_argument("--cold-from-warp", type=float, default=0.0,
                    help="start cold frames from the warp prior noised to this level (0 = from pure noise)")
    ap.add_argument("--tag", default="", help="output sub-folder, e.g. for parameter sweeps")
    ap.add_argument("--decoder", choices=["vae", "taesd"], default="vae", help="latent -> image decoder")
    args = ap.parse_args()

    st = torch.load(args.ckpt, map_location="cuda")
    cfg = st["config"]
    BRIDGE.update(on=cfg.get("bridge", False), sigma=cfg.get("bridge_sigma", 0.1),
                  steps=args.bridge_steps or cfg.get("bridge_steps", 4))
    model = ChaseDiT(cfg.get("size", "S"), warp=cfg.get("warp", False)).cuda().eval()
    model.load_state_dict(st["ema"])
    d = MultiData(args.val, st["lat_std"])
    dino, metrics = load_dino(), Metrics()
    vae = load_taesd() if args.decoder == "taesd" else load_vae()
    out_dir = WORK_DIR / "outputs" / "eval" / Path(args.ckpt).parents[1].name / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    results = dict(ckpt=args.ckpt, step=st["step"], train_missions=cfg.get("train"), val_missions=args.val,
                   per_mission=[])
    for k in range(len(args.val)):
        r = run_mission(model, dino, vae, metrics, d, k, out_dir, args.video_seconds, args.warm_steps,
                        args.s_warm, args.tau_prev, args.max_frames, args.cold_from_warp, args.frame_init)
        r |= dict(s_warm=args.s_warm, warm_steps=args.warm_steps, tau_prev=args.tau_prev, decoder=args.decoder,
                  bridge=BRIDGE["on"], bridge_steps=BRIDGE["steps"],
                  cold_from_warp=args.cold_from_warp, frame_init=args.frame_init)
        print(json.dumps({k_: round(v, 4) if isinstance(v, float) else v for k_, v in r.items()}), flush=True)
        results["per_mission"].append(r)
    w = np.array([r["n_frames"] for r in results["per_mission"]], float)
    for key in ("psnr", "ssim", "lpips", "flicker", "target_flicker", "cold_psnr", "cold_ssim", "cold_lpips",
                "ceiling_vae_psnr", "ceiling_vae_ssim", "ceiling_vae_lpips"):
        results[key] = float(np.average([r[key] for r in results["per_mission"]], weights=w))
    json.dump(results, open(out_dir / "results.json", "w"), indent=1)
    print("wrote", out_dir / "results.json")


if __name__ == "__main__":
    main()
