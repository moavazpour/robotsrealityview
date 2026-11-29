"""Train ChaseDiT on pre-computed features (single mission for now).

Data: datasets/chase_v0/<mission>/{features/, split.json, target/, inputs/}. The whole
feature set is moved to the GPU once, so there is no data-loading bottleneck.

Each training step (see src/realityview/model/diffusion.py and docs/02-training-setup.md):
  z0 = target latent (normalized to unit std), t ~ logit-normal, z_t = (1-t) z0 + t eps
  previous frame: latent of frame i-k (k in 1..3, same split, contiguous) corrupted to
  level tau ~ U(0, 0.6); with prob p_no_prev (or at sequence start) tau = 1 (no info)
  loss = masked MSE(v_pred, eps - z0) over latent cells with loss weight 1

Evaluation every --eval-every steps (EMA weights):
  loss_{train,val}      fixed protocol: 512 frames, t in {.1,.3,.5,.7,.9}, fixed noise,
                        with and without previous frame
  cold_*                48 val frames, 20 Euler steps from noise, no previous frame
  warm_*                sequential rollout over a contiguous val clip: first frame cold,
                        then warm start from the model's own previous output (s=0.5, 3 steps)
  metrics: PSNR (masked MSE), SSIM, LPIPS(alex) vs the target PNG; masked pixels
  (robot / empty render) are copied from the target into the prediction first.
  reference rows logged once: VAE reconstruction (ceiling), mean train image (floor).
Outputs: runs/<name>/{tb/, metrics.jsonl, samples/, checkpoints/, config.json}

Usage:
    python scripts/train_dit.py --name sanity_s --steps 15000
    python scripts/train_dit.py --name smoke --steps 200 --eval-every 100
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from realityview.model.diffusion import (euler_sample, masked_flow_loss, noisy, prev_augment,
                                         sample_t)
from realityview.model.dit import ChaseDiT
from realityview.paths import MISSION, WORK_DIR
from realityview.pretrained import load_vae, vae_decode

EVAL_TS = (0.1, 0.3, 0.5, 0.7, 0.9)


# ------------------------------------------------------------------ data
class GpuData:
    def __init__(self, root: Path, device="cuda"):
        f = root / "features"
        ix = json.load(open(f / "index.json"))
        self.idx = ix["idx"]
        self.pos = {i: p for p, i in enumerate(self.idx)}
        self.tok = torch.from_numpy(np.load(f / "dino_tokens.npy")).to(device)        # f16
        lat = torch.from_numpy(np.load(f / "latents.npy").astype(np.float32))
        self.lat_std = float(lat.std())
        self.lat = (lat / self.lat_std).to(device)
        self.w = torch.from_numpy(np.load(f / "loss_weight.npy")).to(device)
        self.chase = torch.from_numpy(np.load(f / "chase_rays.npy")).to(device)
        self.cam_rays = torch.from_numpy(np.load(f / "cam_rays.npy")).to(device)
        sp = json.load(open(root / "split.json"))
        self.train = torch.tensor([self.pos[i] for i in sp["train"]], device=device)
        self.val = torch.tensor([self.pos[i] for i in sp["val"]], device=device)
        # prev[k][p] = position of frame idx-k if it is in the same split set, else -1
        self.prev = {}
        for k in (1, 2, 3):
            pv = torch.full((len(self.idx),), -1, dtype=torch.long)
            for name in ("train", "val"):
                s = set(sp[name])
                for i in sp[name]:
                    if i - k in s:
                        pv[self.pos[i]] = self.pos[i - k]
            self.prev[k] = pv.to(device)
        self.root = root


def load_target_imgs(root: Path, idxs, device="cuda") -> torch.Tensor:
    ims = [cv2.cvtColor(cv2.imread(str(root / "target/rgb" / f"{i:06d}.png")), cv2.COLOR_BGR2RGB) for i in idxs]
    return torch.from_numpy(np.stack(ims)).to(device).permute(0, 3, 1, 2).float() / 255


# ------------------------------------------------------------------ metrics
class Metrics:
    def __init__(self, device="cuda"):
        import lpips
        from torchmetrics.functional.image import structural_similarity_index_measure as ssim

        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.ssim = ssim

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, tgt: torch.Tensor, wlat: torch.Tensor) -> dict:
        """pred/tgt (B,3,256,256) in [0,1]; wlat (B,32,32) latent loss weight -> pixel mask."""
        m = F.interpolate(wlat[:, None].float(), scale_factor=8, mode="nearest")
        pred = pred * m + tgt * (1 - m)  # masked pixels don't count
        mse = ((pred - tgt) ** 2 * m).sum((1, 2, 3)) / (m.sum((1, 2, 3)) * 3).clamp_min(1)
        psnr = 10 * torch.log10(1 / mse.clamp_min(1e-10))
        ss = torch.cat([self.ssim(a, b, data_range=1.0, reduction="none")
                        for a, b in zip(pred.split(16), tgt.split(16))])  # chunks: memory
        lp = torch.cat([self.lp(a * 2 - 1, b * 2 - 1).flatten() for a, b in zip(pred.split(16), tgt.split(16))])
        return dict(psnr=float(psnr.mean()), ssim=float(ss.mean()), lpips=float(lp.mean()))


def decode(vae, z_norm, lat_std):
    return torch.cat([vae_decode(vae, zc * lat_std) for zc in z_norm.split(4)])  # small chunks: fits next to training


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_loss(model, d: GpuData, positions, gen):
    out = {}
    for with_prev in (False, True):
        tot = 0.0
        for t_val in EVAL_TS:
            p = positions
            z0 = d.lat[p]
            eps = torch.randn(z0.shape, generator=gen, device=z0.device)
            t = torch.full((len(p),), t_val, device=z0.device)
            pv = d.prev[1][p]
            has = (pv >= 0) & with_prev
            tau = torch.where(has, torch.full_like(t, 0.1), torch.ones_like(t))
            zp = torch.where(has[:, None, None, None], d.lat[pv.clamp_min(0)], torch.zeros_like(z0))
            zp = noisy(zp, torch.randn(z0.shape, generator=gen, device=z0.device), tau)
            losses = []
            for s in range(0, len(p), 128):
                sl = slice(s, s + 128)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ctx = model.encode_context(d.tok[p[sl]], d.cam_rays)
                    v = model(noisy(z0[sl], eps[sl], t[sl]), t[sl], ctx, d.chase[p[sl]], zp[sl], tau[sl])
                losses.append(masked_flow_loss(v, eps[sl] - z0[sl], d.w[p[sl]]) * len(p[sl]))
            tot += float(sum(losses)) / len(p)
        out["with_prev" if with_prev else "no_prev"] = tot / len(EVAL_TS)
    return out


@torch.no_grad()
def generate_cold(model, d, p, steps=20, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    zs = []
    for s in range(0, len(p), 32):
        q = p[s:s + 32]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(d.tok[q], d.cam_rays)
        z = torch.randn((len(q), 4, 32, 32), generator=g, device="cuda")
        ones = torch.ones(len(q), device="cuda")
        zs.append(euler_sample(model, ctx, d.chase[q], torch.randn_like(z), ones, steps, z, 1.0))
    return torch.cat(zs)


@torch.no_grad()
def rollout_warm(model, d, clip, s_warm=0.5, warm_steps=3, cold_steps=20, tau_prev=0.1, seed=0):
    """Sequential generation; each frame starts from the previous OUTPUT (not ground truth)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    outs, prev = [], None
    for p in clip:
        q = p[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(d.tok[q], d.cam_rays)
        eps = torch.randn((1, 4, 32, 32), generator=g, device="cuda")
        if prev is None:
            z = euler_sample(model, ctx, d.chase[q], torch.randn_like(eps), torch.ones(1, device="cuda"),
                             cold_steps, eps, 1.0)
        else:
            tau = torch.full((1,), tau_prev, device="cuda")
            zp = noisy(prev, torch.randn((1, 4, 32, 32), generator=g, device="cuda"), tau)
            z = euler_sample(model, ctx, d.chase[q], zp, tau, warm_steps, noisy(prev, eps, torch.tensor([s_warm],
                             device="cuda")), s_warm)
        outs.append(z)
        prev = z
    return torch.cat(outs)


def save_grid(path, d, pos, *rows_imgs):
    """Columns: front input | target | each prediction set."""
    tiles = []
    for k, p in enumerate(pos):
        i = d.idx[int(p)]
        front = cv2.resize(cv2.imread(str(d.root / "inputs/hdr_front" / f"{i:06d}.jpg")), (384, 256))
        cols = [front] + [cv2.cvtColor((im[k].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                       cv2.COLOR_RGB2BGR) for im in rows_imgs]
        tiles.append(np.concatenate(cols, 1))
    cv2.imwrite(str(path), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(WORK_DIR / "datasets" / "chase_v0" / MISSION))
    ap.add_argument("--name", default="sanity_s")
    ap.add_argument("--size", default="S")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--p-no-prev", type=float, default=0.15)
    ap.add_argument("--tau-max", type=float, default=0.6)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = WORK_DIR / "runs" / args.name
    for sub in ("samples", "checkpoints"):
        (run / sub).mkdir(parents=True, exist_ok=True)
    d = GpuData(Path(args.dataset))
    json.dump(vars(args) | dict(lat_std=d.lat_std, n_train=len(d.train), n_val=len(d.val)),
              open(run / "config.json", "w"), indent=1)
    tb = SummaryWriter(run / "tb")
    log = open(run / "metrics.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        for k, v in rec.items():
            if isinstance(v, (int, float)) and k != "step":
                tb.add_scalar(k, v, rec["step"])

    model = ChaseDiT(args.size).cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / args.warmup) * (0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)) * 0.9 + 0.1))
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"ChaseDiT-{args.size}: {n_params:.1f} M params; train {len(d.train)} val {len(d.val)}")

    # ---- evaluation set-up + reference rows (ceiling / floor), logged once
    vae, metrics = load_vae(), Metrics()
    gen_pos = d.val[torch.linspace(0, len(d.val) - 1, 48).long()]
    clip = d.val[:80]  # 8 s contiguous val clip (val window is contiguous)
    loss_pos_val = d.val[torch.linspace(0, len(d.val) - 1, 512).long()]
    loss_pos_tr = d.train[torch.linspace(0, len(d.train) - 1, 512).long()]
    tgt_gen = load_target_imgs(d.root, [d.idx[int(p)] for p in gen_pos])
    tgt_clip = load_target_imgs(d.root, [d.idx[int(p)] for p in clip])
    ref = {"step": 0}
    rec_img = decode(vae, d.lat[gen_pos], d.lat_std)
    ref |= {f"ref_vae_recon_{k}": v for k, v in metrics(rec_img, tgt_gen, d.w[gen_pos]).items()}
    mean_img = decode(vae, d.lat[d.train].mean(0, keepdim=True), d.lat_std).expand_as(tgt_gen)
    ref |= {f"ref_mean_image_{k}": v for k, v in metrics(mean_img, tgt_gen, d.w[gen_pos]).items()}
    write(ref)
    print(ref)

    def evaluate(step):
        g = torch.Generator(device="cuda").manual_seed(1234)
        rec = {"step": step}
        rec |= {f"eval_loss_val_{k}": v for k, v in eval_loss(ema, d, loss_pos_val, g).items()}
        g = torch.Generator(device="cuda").manual_seed(1234)
        rec |= {f"eval_loss_train_{k}": v for k, v in eval_loss(ema, d, loss_pos_tr, g).items()}
        cold = decode(vae, generate_cold(ema, d, gen_pos), d.lat_std)
        rec |= {f"cold_{k}": v for k, v in metrics(cold, tgt_gen, d.w[gen_pos]).items()}
        warm = decode(vae, rollout_warm(ema, d, clip), d.lat_std)
        rec |= {f"warm_{k}": v for k, v in metrics(warm, tgt_clip, d.w[clip]).items()}
        # temporal stability: mean abs difference between consecutive warm frames vs. targets
        rec["warm_flicker"] = float((warm[1:] - warm[:-1]).abs().mean())
        rec["target_flicker"] = float((tgt_clip[1:] - tgt_clip[:-1]).abs().mean())
        sel = torch.arange(0, 48, 8)
        save_grid(run / "samples" / f"step_{step:06d}_cold.jpg", d, gen_pos[sel], tgt_gen[sel], cold[sel],
                  rec_img[sel])
        csel = torch.arange(0, 80, 16)
        save_grid(run / "samples" / f"step_{step:06d}_warm.jpg", d, clip[csel], tgt_clip[csel], warm[csel])
        return rec

    # ---- training loop
    best = float("inf")
    t0, run_loss = time.time(), []
    for step in range(1, args.steps + 1):
        model.train()
        b = d.train[torch.randint(len(d.train), (args.batch,), device="cuda")]
        z0 = d.lat[b]
        eps = torch.randn_like(z0)
        t = sample_t(len(b), "cuda")
        k = int(torch.randint(1, 4, ()).item())
        pv = d.prev[k][b]
        has = (pv >= 0) & (torch.rand(len(b), device="cuda") > args.p_no_prev)
        tau = torch.where(has, torch.rand(len(b), device="cuda") * args.tau_max, torch.ones_like(t))
        zp = prev_augment(torch.where(has[:, None, None, None], d.lat[pv.clamp_min(0)], torch.zeros_like(z0)), tau)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(d.tok[b], d.cam_rays)
            v = model(noisy(z0, eps, t), t, ctx, d.chase[b], zp, tau)
        loss = masked_flow_loss(v, eps - z0, d.w[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - args.ema)
        run_loss.append(loss.detach())

        if step % 50 == 0:
            rl = float(torch.stack(run_loss).mean())
            run_loss = []
            sps = 50 / (time.time() - t0)
            t0 = time.time()
            write(dict(step=step, train_loss=rl, grad_norm=float(gnorm), lr=sched.get_last_lr()[0],
                       steps_per_s=sps, gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9))
            if step % 500 == 0:
                print(f"step {step} loss {rl:.4f} {sps:.2f} it/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            te = time.time()
            rec = evaluate(step)
            rec["eval_seconds"] = time.time() - te
            write(rec)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
            state = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                         config=vars(args), lat_std=d.lat_std)
            torch.save(state, run / "checkpoints" / "last.pt")
            if rec["warm_lpips"] < best:
                best = rec["warm_lpips"]
                torch.save(state, run / "checkpoints" / "best.pt")
            if step % args.ckpt_every == 0:
                torch.save(state, run / "checkpoints" / f"step_{step:06d}.pt")
            t0 = time.time()

    # ---- final: rollout video of the val clip (target | warm prediction)
    warm = decode(vae, rollout_warm(ema, d, d.val[:300]), d.lat_std)
    tgt = load_target_imgs(d.root, [d.idx[int(p)] for p in d.val[:300]])
    import imageio.v2 as imageio
    w = imageio.get_writer(run / "samples" / "val_rollout.mp4", fps=10, codec="libx264", quality=7)
    for a, b_ in zip(tgt, warm):
        w.append_data((torch.cat([a, b_], 2).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    w.close()
    print("done:", run)


if __name__ == "__main__":
    main()
