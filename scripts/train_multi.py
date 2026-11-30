"""Train ChaseDiT on several missions, DINOv2 computed online, whole missions held out for validation.

Per mission (from process_mission.py): features/{latents,loss_weight,chase_rays,cam_rays,valid,
inputs_u8}.npy + index.json, target/rgb/*.png. Latents, masks and rays of all missions live on the GPU;
input images (uint8, 308x210, 3 cameras) are read from memory-mapped arrays by background CPU threads.

Each step: sample 64 valid train frames -> DINOv2 ViT-S/14 (frozen, bf16) + per-patch colours
(DINOv2 is colour-invariant) -> ChaseDiT, same objective, previous-frame conditioning and masked
loss as train_dit.py / docs/02-training-setup.md. Optional --augment (photometric jitter on the
inputs only) is off by default: it taught the model to ignore input colours (grey outputs).

Evaluation (EMA, every --eval-every): eval loss on fixed train/val frames, cold generation on 48 val
frames, warm-start rollout on an 8 s contiguous clip of the first val mission; PSNR/SSIM/LPIPS with the
robot/empty mask; flicker; reference rows (VAE ceiling, mean-image floor); sample grids; checkpoints.

Usage:
    python scripts/train_multi.py --name multi3 \
        --train 2024-10-01-11-47-44 2024-11-02-17-10-25 2024-11-03-07-52-45 \
        --val 2024-11-04-10-57-34 --steps 30000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_dit import Metrics, decode  # noqa: E402

from realityview.model.diffusion import euler_sample, masked_flow_loss, noisy, prev_augment, sample_t  # noqa: E402
from realityview.model.dit import ChaseDiT  # noqa: E402
from realityview.paths import WORK_DIR  # noqa: E402
from realityview.pretrained import dino_tokens, load_dino, load_vae  # noqa: E402

DS_ROOT = WORK_DIR / "datasets" / "chase_v0"   # --ds-root (e.g. datasets/isaac_v1 for the Isaac Sim data)
EVAL_TS = (0.1, 0.3, 0.5, 0.7, 0.9)


# ------------------------------------------------------------------ data
class MultiData:
    def __init__(self, missions: list[str], lat_std: float | None, device="cuda"):
        self.missions = missions
        lat, w, chase, rays, mis, idx, valid, warp, self.inputs = [], [], [], [], [], [], [], [], []
        for k, m in enumerate(missions):
            f = DS_ROOT / m / "features"
            ix = json.load(open(f / "index.json"))["idx"]
            idx += ix
            mis += [k] * len(ix)
            lat.append(np.load(f / "latents.npy").astype(np.float32))
            w.append(np.load(f / "loss_weight.npy"))
            chase.append(np.load(f / "chase_rays.npy"))
            rays.append(np.load(f / "cam_rays.npy"))
            valid.append(np.load(f / "valid.npy"))
            if (f / "warp_latents.npy").exists():
                warp.append(np.load(f / "warp_latents.npy"))
            self.inputs.append(np.load(f / "inputs_u8.npy", mmap_mode="r"))
        self.in_shape = self.inputs[0].shape[1:]          # (cams, H, W, 3): 3x210x308 GrandTour, 4x224x224 Isaac
        self.front = 1 if self.in_shape[0] == 3 else 0    # index of the front camera
        lat = np.concatenate(lat)
        self.lat_std = float(lat.std()) if lat_std is None else lat_std
        self.lat = torch.from_numpy(lat / self.lat_std).to(device)
        self.w = torch.from_numpy(np.concatenate(w)).to(device)
        self.chase = torch.from_numpy(np.concatenate(chase)).to(device)
        # ground-plane warp prior latents (float16 on the GPU), only if every mission has them
        self.warp = (torch.from_numpy(np.concatenate(warp).astype(np.float32) / self.lat_std).half().to(device)
                     if len(warp) == len(missions) else None)
        self.rays = torch.from_numpy(np.stack(rays)).to(device)  # (M, 3, 330, 3)
        self.mis = torch.tensor(mis, device=device)
        self.mis_np = np.array(mis)
        self.idx = np.array(idx)
        self.local = np.concatenate([np.arange(len(v)) for v in valid])  # row inside the mission arrays
        self.valid = np.concatenate(valid)
        self.pool = np.where(self.valid)[0]
        # prev[k][g] = global position of frame idx-k in the same mission, else -1
        key = {(mm, i): g for g, (mm, i) in enumerate(zip(mis, idx))}
        self.prev = {k: torch.tensor([key.get((mm, i - k), -1) for mm, i in zip(mis, idx)], device=device)
                     for k in (1, 2, 3)}

    def zw(self, g):
        """Warp-prior latents (float32) for global positions g, or None without warp."""
        return None if self.warp is None else self.warp[g].float()

    def images(self, g: np.ndarray) -> np.ndarray:
        """uint8 (B, 3, 210, 308, 3) for global positions g (any order)."""
        out = np.empty((len(g),) + tuple(self.in_shape), np.uint8)
        for m in np.unique(self.mis_np[g]):
            sel = np.where(self.mis_np[g] == m)[0]
            rows = self.local[g[sel]]
            order = np.argsort(rows)  # sorted reads are faster on a memmap
            out[sel[order]] = self.inputs[m][rows[order]]
        return out

    def target_imgs(self, g, device="cuda") -> torch.Tensor:
        ims = [cv2.cvtColor(cv2.imread(str(DS_ROOT / self.missions[self.mis_np[p]] / "target/rgb" /
                                          f"{self.idx[p]:06d}.png")), cv2.COLOR_BGR2RGB) for p in g]
        return torch.from_numpy(np.stack(ims)).to(device).permute(0, 3, 1, 2).float() / 255


class Prefetcher:
    """Background threads: sample batch indices, read images from the memmaps, pin."""

    def __init__(self, d: MultiData, batch: int, threads: int = 6, depth: int = 8, seed: int = 0):
        self.d, self.batch, self.q = d, batch, queue.Queue(depth)
        self.rng = np.random.default_rng(seed)
        self.lock = threading.Lock()
        for _ in range(threads):
            threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        while True:
            with self.lock:
                g = self.rng.choice(self.d.pool, self.batch)
            self.q.put((g, torch.from_numpy(self.d.images(g)).pin_memory()))

    def next(self):
        g, im = self.q.get()
        return g, im.cuda(non_blocking=True)


def to_float(im_u8: torch.Tensor) -> torch.Tensor:
    """(B, 3cams, H, W, 3) uint8 -> (B*3, 3, H, W) float in [0, 1]."""
    return im_u8.permute(0, 1, 4, 2, 3).flatten(0, 1).float() / 255


def photometric(x: torch.Tensor) -> torch.Tensor:
    """Per-image brightness / contrast / saturation jitter (inputs only)."""
    n = x.shape[0]
    b = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    c = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    s = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * c + mean
    gray = x.mean(1, keepdim=True)
    x = (x - gray) * s + gray
    return (x * b).clamp(0, 1)


@torch.no_grad()
def tokens(dino, im_u8: torch.Tensor, augment: bool = False) -> torch.Tensor:
    """(B, 3cams, H, W, 3) uint8 -> (B, 3, 330, 384 + 12): DINOv2 tokens with the patch colours
    appended (mean RGB of the 2x2 sub-cells of each 14x14 patch). DINOv2 is trained to ignore
    colour, so exact colours reach the model through this second path.
    augment: photometric jitter on the inputs only. OFF by default: with an unchanged target it
    teaches the model to distrust input colours (observed: grey outputs on new missions)."""
    x = to_float(im_u8)
    if augment:
        x = photometric(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t = dino_tokens(dino, x).float()
    rgb = F.pixel_unshuffle(F.avg_pool2d(x, 7), 2)            # (B*3, 12, 15, 22)
    rgb = rgb.flatten(2).transpose(1, 2) * 2 - 1              # (B*3, 330, 12), row-major like ViT tokens
    t = torch.cat([t, rgb], -1)
    return t.view(im_u8.shape[0], im_u8.shape[1], -1, t.shape[-1])


# ------------------------------------------------------------------ flow source
# Default: rectified flow from Gaussian noise (t=1) to the target (t=0).
# Bridge (--bridge): flow from the warp prior (+ a little noise) to the target, i.e.
#   z_t = (1 - t) z_target + t (z_warp + sigma * eps),   v = (z_warp + sigma * eps) - z_target.
# Sampling starts AT the warp prior, so the scene structure it carries is kept and the model only
# learns the correction (objects above the ground, blind spot, sky, shadows).
BRIDGE = dict(on=False, sigma=0.1, steps=4)


def source(eps: torch.Tensor, z_warp: torch.Tensor | None) -> torch.Tensor:
    """The t = 1 end of the flow for these samples."""
    return z_warp + BRIDGE["sigma"] * eps if BRIDGE["on"] else eps


# ------------------------------------------------------------------ evaluation helpers
@torch.no_grad()
def eval_loss(model, d: MultiData, g, tok, seed=1234):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for with_prev in (False, True):
        tot = 0.0
        for tv in EVAL_TS:
            z0 = d.lat[g]
            eps = source(torch.randn(z0.shape, generator=gen, device="cuda"), d.zw(g))
            t = torch.full((len(g),), tv, device="cuda")
            pv = d.prev[1][g]
            has = (pv >= 0) & with_prev
            tau = torch.where(has, torch.full_like(t, 0.1), torch.ones_like(t))
            zp = torch.where(has[:, None, None, None], d.lat[pv.clamp_min(0)], torch.zeros_like(z0))
            zp = noisy(zp, torch.randn(z0.shape, generator=gen, device="cuda"), tau)
            acc = 0.0
            for s in range(0, len(g), 128):
                sl = slice(s, s + 128)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ctx = model.encode_context(tok[sl], d.rays[d.mis[g[sl]]])
                    v = model(noisy(z0[sl], eps[sl], t[sl]), t[sl], ctx, d.chase[g[sl]], zp[sl], tau[sl],
                              z_warp=d.zw(g[sl]))
                acc += float(masked_flow_loss(v, eps[sl] - z0[sl], d.w[g[sl]])) * len(g[sl])
            tot += acc / len(g)
        out["with_prev" if with_prev else "no_prev"] = tot / len(EVAL_TS)
    return out


@torch.no_grad()
def gen_cold(model, d, g, tok, steps=20, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    zs = []
    for s in range(0, len(g), 32):
        q = g[s:s + 32]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(tok[s:s + 32], d.rays[d.mis[q]])
        z = source(torch.randn((len(q), 4, 32, 32), generator=gen, device="cuda"), d.zw(q))
        zs.append(euler_sample(model, ctx, d.chase[q], torch.randn_like(z), torch.ones(len(q), device="cuda"),
                               BRIDGE["steps"] if BRIDGE["on"] else steps, z, 1.0, z_warp=d.zw(q)))
    return torch.cat(zs)


@torch.no_grad()
def rollout(model, d, g, tok, s_warm=0.5, warm_steps=3, cold_steps=20, tau_prev=0.1, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    outs, prev = [], None
    for k, p in enumerate(g):
        q = p[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(tok[k:k + 1], d.rays[d.mis[q]])
        eps = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
        if BRIDGE["on"]:  # every frame starts at its own warp prior; the previous output conditions it
            if prev is None:
                zp, tau = torch.randn_like(eps), torch.ones(1, device="cuda")
            else:
                tau = torch.full((1,), tau_prev, device="cuda")
                zp = noisy(prev, torch.randn((1, 4, 32, 32), generator=gen, device="cuda"), tau)
            z = euler_sample(model, ctx, d.chase[q], zp, tau, BRIDGE["steps"], source(eps, d.zw(q)), 1.0,
                             z_warp=d.zw(q))
        elif prev is None:
            z = euler_sample(model, ctx, d.chase[q], torch.randn_like(eps), torch.ones(1, device="cuda"),
                             cold_steps, eps, 1.0, z_warp=d.zw(q))
        else:
            tau = torch.full((1,), tau_prev, device="cuda")
            zp = noisy(prev, torch.randn((1, 4, 32, 32), generator=gen, device="cuda"), tau)
            z = euler_sample(model, ctx, d.chase[q], zp, tau, warm_steps,
                             noisy(prev, eps, torch.tensor([s_warm], device="cuda")), s_warm, z_warp=d.zw(q))
        outs.append(z)
        prev = z
    return torch.cat(outs)


def grid(path, d: MultiData, g, *cols):
    rows = []
    for k, p in enumerate(g):
        front = cv2.resize(d.inputs[d.mis_np[p]][d.local[p], d.front], (384, 256))
        cs = [cv2.cvtColor(front, cv2.COLOR_RGB2BGR)] + [
            cv2.cvtColor((c[k].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            for c in cols]
        rows.append(np.concatenate(cs, 1))
    cv2.imwrite(str(path), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])


def contiguous_clip(d: MultiData, mission_k: int, length: int) -> np.ndarray:
    """`length` consecutive valid frames from the middle of a mission."""
    g = np.where((d.mis_np == mission_k) & d.valid)[0]
    g = g[np.argsort(d.idx[g])]
    for start in range(len(g) // 2, len(g) - length):
        seg = g[start:start + length]
        if np.all(np.diff(d.idx[seg]) == 1):
            return seg
    return g[:length]


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", nargs="+", default=[])
    ap.add_argument("--val", nargs="+", default=[])
    ap.add_argument("--ds-root", default=None, help="dataset root (default datasets/chase_v0)")
    ap.add_argument("--split-from-info", action="store_true",
                    help="Isaac data: train = episodes with split 'train', val = up to --n-val 'val_*' episodes")
    ap.add_argument("--n-val", type=int, default=8)
    ap.add_argument("--size", default="S")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--p-no-prev", type=float, default=0.15)
    ap.add_argument("--tau-max", type=float, default=0.6)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--augment", action="store_true", help="photometric jitter on inputs (off: hurts colours)")
    ap.add_argument("--warp", action="store_true", help="condition on the ground-plane warp prior (model/warp.py)")
    ap.add_argument("--bridge", action="store_true", help="flow from the warp prior to the target (needs --warp)")
    ap.add_argument("--bridge-sigma", type=float, default=0.1)
    ap.add_argument("--bridge-steps", type=int, default=4, help="Euler steps at evaluation in bridge mode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    global DS_ROOT
    if args.ds_root:
        DS_ROOT = Path(args.ds_root)
    if args.split_from_info:
        infos = {p.parent.name: json.load(open(p)) for p in sorted(DS_ROOT.glob("*/info.json"))
                 if (p.parent / "features" / "DONE").exists()}
        args.train = [k for k, v in infos.items() if v["split"] == "train"]
        vals = [k for k, v in infos.items() if v["split"].startswith("val")]
        unseen = [k for k in vals if infos[k]["split"] == "val_unseen"]
        seen = [k for k in vals if infos[k]["split"] == "val_seen"]
        args.val = (unseen[: (args.n_val + 1) // 2] + seen)[: args.n_val]
    assert args.train and args.val, "no train / val episodes"
    assert not set(args.train) & set(args.val), "train and val missions overlap"

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = WORK_DIR / "runs" / args.name
    for sub in ("samples", "checkpoints"):
        (run / sub).mkdir(parents=True, exist_ok=True)

    tr = MultiData(args.train, None)
    va = MultiData(args.val, tr.lat_std)
    cfg = vars(args) | dict(lat_std=tr.lat_std, n_train_frames=int(len(tr.pool)), n_val_frames=int(len(va.pool)))
    json.dump(cfg, open(run / "config.json", "w"), indent=1)
    print(json.dumps({k: cfg[k] for k in ("train", "val", "n_train_frames", "n_val_frames", "lat_std")}))
    tb = SummaryWriter(run / "tb")
    log = open(run / "metrics.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        for k, v in rec.items():
            if isinstance(v, (int, float)) and k != "step":
                tb.add_scalar(k, v, rec["step"])

    dino, vae, metrics = load_dino(), load_vae(), Metrics()
    BRIDGE.update(on=args.bridge, sigma=args.bridge_sigma, steps=args.bridge_steps)
    assert not args.bridge or args.warp, "--bridge needs --warp"
    if args.warp:
        assert tr.warp is not None and va.warp is not None, "warp_latents.npy missing (precompute_warp.py)"
    model = ChaseDiT(args.size, warp=args.warp, n_cams=int(tr.in_shape[0])).cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / args.warmup) *
        (0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)) * 0.9 + 0.1))
    start = 1
    if args.resume and (run / "checkpoints" / "last.pt").exists():
        st = torch.load(run / "checkpoints" / "last.pt", map_location="cuda")
        model.load_state_dict(st["model"]), ema.load_state_dict(st["ema"]), opt.load_state_dict(st["opt"])
        sched.last_epoch = st["step"]
        start = st["step"] + 1
        print("resumed at", start)

    # ---- fixed evaluation sets (+ their DINOv2 tokens, cached once, no augmentation)
    rng = np.random.default_rng(123)
    ev = dict(
        loss_val=np.sort(rng.choice(va.pool, min(512, len(va.pool)), replace=False)),
        loss_tr=np.sort(rng.choice(tr.pool, 512, replace=False)),
        gen=va.pool[np.linspace(0, len(va.pool) - 1, 48).round().astype(int)],
        clip=contiguous_clip(va, 0, 80),
    )
    etok = {k: torch.cat([tokens(dino, torch.from_numpy((va if k != "loss_tr" else tr).images(g[s:s + 64])).cuda(),
                                 False) for s in range(0, len(g), 64)]) for k, g in ev.items()}
    tgt_gen, tgt_clip = va.target_imgs(ev["gen"]), va.target_imgs(ev["clip"])
    gen_t, clip_t = torch.from_numpy(ev["gen"]).cuda(), torch.from_numpy(ev["clip"]).cuda()
    if start == 1:
        rec = {"step": 0}
        rec_img = decode(vae, va.lat[gen_t], va.lat_std)
        rec |= {f"ref_vae_recon_{k}": v for k, v in metrics(rec_img, tgt_gen, va.w[gen_t]).items()}
        mean_img = decode(vae, tr.lat[torch.from_numpy(tr.pool).cuda()].mean(0, keepdim=True),
                          tr.lat_std).expand_as(tgt_gen)
        rec |= {f"ref_mean_image_{k}": v for k, v in metrics(mean_img, tgt_gen, va.w[gen_t]).items()}
        write(rec)
        print(rec)

    def evaluate(step):
        rec = {"step": step}
        rec |= {f"eval_loss_val_{k}": v for k, v in
                eval_loss(ema, va, torch.from_numpy(ev["loss_val"]).cuda(), etok["loss_val"]).items()}
        rec |= {f"eval_loss_train_{k}": v for k, v in
                eval_loss(ema, tr, torch.from_numpy(ev["loss_tr"]).cuda(), etok["loss_tr"]).items()}
        cold = decode(vae, gen_cold(ema, va, gen_t, etok["gen"]), va.lat_std)
        rec |= {f"cold_{k}": v for k, v in metrics(cold, tgt_gen, va.w[gen_t]).items()}
        warm = decode(vae, rollout(ema, va, clip_t, etok["clip"]), va.lat_std)
        rec |= {f"warm_{k}": v for k, v in metrics(warm, tgt_clip, va.w[clip_t]).items()}
        rec["warm_flicker"] = float((warm[1:] - warm[:-1]).abs().mean())
        rec["target_flicker"] = float((tgt_clip[1:] - tgt_clip[:-1]).abs().mean())
        sel = np.arange(0, 48, 6)
        extra = [] if va.warp is None else [decode(vae, va.zw(gen_t[sel]), va.lat_std)]  # warp prior column
        grid(run / "samples" / f"step_{step:06d}_cold.jpg", va, ev["gen"][sel], *extra, tgt_gen[sel], cold[sel])
        csel = np.arange(0, 80, 16)
        grid(run / "samples" / f"step_{step:06d}_warm.jpg", va, ev["clip"][csel], tgt_clip[csel], warm[csel])
        return rec

    # ---- training
    pf = Prefetcher(tr, args.batch, threads=args.threads, seed=args.seed + start)
    best = float("inf")
    t0, run_loss, t_data = time.time(), [], 0.0
    for step in range(start, args.steps + 1):
        model.train()
        td = time.time()
        g_np, im = pf.next()
        t_data += time.time() - td
        b = torch.from_numpy(g_np).cuda()
        tok = tokens(dino, im, augment=args.augment)
        z0 = tr.lat[b]
        eps = source(torch.randn_like(z0), tr.zw(b))  # noise, or warp + sigma*noise in bridge mode
        t = sample_t(len(b), "cuda")
        k = int(torch.randint(1, 4, ()).item())
        pv = tr.prev[k][b]
        has = (pv >= 0) & (torch.rand(len(b), device="cuda") > args.p_no_prev)
        tau = torch.where(has, torch.rand(len(b), device="cuda") * args.tau_max, torch.ones_like(t))
        zp = prev_augment(torch.where(has[:, None, None, None], tr.lat[pv.clamp_min(0)], torch.zeros_like(z0)), tau)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(tok, tr.rays[tr.mis[b]])
            v = model(noisy(z0, eps, t), t, ctx, tr.chase[b], zp, tau, z_warp=tr.zw(b))
        loss = masked_flow_loss(v, eps - z0, tr.w[b])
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
            el = time.time() - t0
            write(dict(step=step, train_loss=float(torch.stack(run_loss).mean()), grad_norm=float(gnorm),
                       lr=sched.get_last_lr()[0], steps_per_s=50 / el, data_wait_frac=t_data / el,
                       gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9))
            if step % 500 == 0:
                print(f"step {step} loss {float(torch.stack(run_loss).mean()):.4f} {50 / el:.2f} it/s "
                      f"data-wait {t_data / el:.0%}", flush=True)
            run_loss, t0, t_data = [], time.time(), 0.0
        if step % args.eval_every == 0 or step == args.steps:
            te = time.time()
            rec = evaluate(step)
            rec["eval_seconds"] = time.time() - te
            write(rec)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
            state = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                         config=cfg, lat_std=tr.lat_std)
            torch.save(state, run / "checkpoints" / "last.pt")
            if rec["warm_lpips"] < best:
                best = rec["warm_lpips"]
                torch.save(state, run / "checkpoints" / "best.pt")
            if step % args.ckpt_every == 0:
                torch.save({k: v for k, v in state.items() if k != "opt"},
                           run / "checkpoints" / f"step_{step:06d}.pt")
            t0, t_data = time.time(), 0.0
    print("done:", run)


if __name__ == "__main__":
    main()
