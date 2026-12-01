"""Detailed evaluation of an Isaac-trained ChaseDiT: every method on the SAME frames, seen vs unseen.

Methods (per evaluation episode, all 300 frames run in order; only valid frames are scored):
  geom_1f       geometric prior from the CURRENT frame only (4 cameras + depth, z-buffered), pixel space
  geom_mem      geometric prior + spatial memory (current + past 2 s of frames), pixel space
  geom_mem_lat  geom_mem after TAESD encode + VAE decode: exactly what the model is given
  vae_recon     ground truth through the VAE: ceiling of any latent model
  cold          model, every frame independently from noise (20 steps, no previous frame)
  warm_prev     model, frame t starts from frame t-1's OUTPUT noised to s=0.5 (3 steps), prev conditioning
                (the rollout used for best.pt selection during training)
  warm_prior    model, frame t starts from its OWN geometric prior noised to s=0.5 (4 steps), prev conditioning
  prior_noprev  as warm_prior without the previous frame (isolates what temporal conditioning does)
  warm_prev_r30 warm_prev with a cold restart every 30 frames (drift study: is the error accumulated?)

Metrics (robot pixels excluded, as everywhere in this project):
  appearance  PSNR / SSIM / LPIPS(alex); PSNR split into pixels the geometry covers vs holes it leaves
  temporal    tE = mean |(o_t - o_t-1) - (g_t - g_t-1)|; flicker ratio = mean|o_t - o_t-1| / mean|g_t - g_t-1|;
              tLPIPS = |LPIPS(o_t, o_t-1) - LPIPS(g_t, g_t-1)|
  geometry    edge F1 (Canny, 2 px tolerance) vs ground truth for every method (structure in the right
              place); for the geometric priors also depth AbsRel / delta<1.10 against the true chase depth
              and coverage (fraction of non-robot pixels that get a colour)
  drift       per-frame-index LPIPS curves, early (first 3 s) vs late (last 10 s), slope per 10 s
  latency     batch-1 end-to-end per output frame, CUDA-event timed (--latency)

Checkpoint choice (--sweep): every saved checkpoint is scored with cold / warm_prev / warm_prior on the 8
episodes that were already used for model selection during training (first 100 frames each); best-cold and
best-warm checkpoints are picked there, and the main evaluation runs on the OTHER val episodes only.

Writes outputs/deep_eval/<tag>/: sweep.json, frames.jsonl (one record per frame x method x checkpoint),
summary.json, summary.md, drift.png, latency.json, videos/<episode>.mp4

Usage (server):
    python scripts/isaac_deep_eval.py --run isaac_c5 --sweep
    python scripts/isaac_deep_eval.py --run isaac_c5 --n-seen 12 --n-unseen 12 --videos 3 --latency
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_multi  # noqa: E402
from isaac_prep import warp_prior  # noqa: E402
from train_dit import decode  # noqa: E402
from train_multi import MultiData, tokens  # noqa: E402

from realityview.model.diffusion import euler_sample, noisy  # noqa: E402
from realityview.model.dit import ChaseDiT  # noqa: E402
from realityview.paths import WORK_DIR  # noqa: E402
from realityview.pretrained import load_dino, load_taesd, load_vae  # noqa: E402

GEOM = ("geom_1f", "geom_mem", "geom_mem_lat", "vae_recon")
MODEL = ("cold", "warm_prev", "warm_prior", "prior_noprev", "warm_prev_r30")
FPS = 10


# ------------------------------------------------------------------ data
class Episode:
    def __init__(self, ds: Path, ep: str, lat_std: float, frames: int):
        self.ep = ep
        self.d = MultiData([ep], lat_std)
        self.info = json.load(open(ds / ep / "info.json"))
        self.src = (ds / ep / "target" / "rgb").resolve().parent
        sinfo = json.load(open(self.src / "info.json"))
        meta = [json.loads(l) for l in open(self.src / "meta.jsonl")]
        g = np.argsort(self.d.idx)[:frames]
        self.g = g
        self.gt = torch.from_numpy(g).cuda()
        self.n = len(g)
        self.valid = self.d.valid[g]
        self.tgt = self.d.target_imgs(g)                                       # (n,3,256,256)
        self.m = F.interpolate(self.d.w[self.gt][:, None].float(), scale_factor=8, mode="nearest")  # 1 = scored
        aux = [np.load(self.src / f"chase_aux/{i:06d}.npz") for i in self.d.idx[g]]
        self.depth = torch.from_numpy(np.stack([a["depth"].astype(np.float32) for a in aux])).cuda()
        self.robot = np.stack([a["robot_mask"].astype(bool) for a in aux])
        # raw half-res ego images + depth for the geometric prior (as in isaac_prep.py)
        half = sinfo["ego"]["res"] // 2
        N = len(meta)
        rgb = np.empty((N, 4, half, half, 3), np.uint8)
        dep = np.empty((N, 4, half, half), np.float32)
        for i in range(N):
            for c in range(4):
                im = cv2.cvtColor(cv2.imread(str(self.src / f"ego/cam{c}/{i:06d}.jpg")), cv2.COLOR_BGR2RGB)
                rgb[i, c] = cv2.resize(im, (half, half), interpolation=cv2.INTER_AREA)
            dep[i] = np.load(self.src / f"ego_depth/{i:06d}.npz")["depth"].astype(np.float32)[:, ::2, ::2]
        self.rgb, self.dep = torch.from_numpy(rgb).cuda(), torch.from_numpy(dep).cuda()
        Ke = np.array(sinfo["ego"]["K"])
        self.Kh = Ke.copy()
        self.Kh[:2] *= 0.5
        self.Kch = np.array(sinfo["chase"]["K"])
        self.T_wc = torch.tensor(np.array([m["T_world_ego"] for m in meta]), dtype=torch.float32).cuda()
        self.T_wch = torch.tensor(np.array([m["T_world_chase"] for m in meta]), dtype=torch.float32).cuda()

    def prior(self, i: int, past=None):
        kw = {} if past is None else dict(past=past)
        return warp_prior(self.rgb, self.dep, self.T_wc, self.Kh, self.T_wch, self.Kch, int(i), ret_depth=True, **kw)


# ------------------------------------------------------------------ metrics
class FrameMetrics:
    def __init__(self):
        import lpips
        from torchmetrics.functional.image import structural_similarity_index_measure as ssim
        self.lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        self.ssim = ssim

    @torch.no_grad()
    def lpips(self, a, b):
        return torch.cat([self.lp(x * 2 - 1, y * 2 - 1).flatten() for x, y in zip(a.split(32), b.split(32))])

    @torch.no_grad()
    def __call__(self, pred, tgt, m, cov):
        """pred/tgt (n,3,H,W) [0,1]; m (n,1,H,W) 1 = scored; cov (n,1,H,W) 1 = geometry gives a colour.
        -> dict of per-frame numpy arrays."""
        pred = pred * m + tgt * (1 - m)
        se = ((pred - tgt) ** 2).mean(1, keepdim=True)

        def psnr(w):
            mse = (se * w).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp_min(1)
            out = 10 * torch.log10(1 / mse.clamp_min(1e-10))
            return torch.where(w.sum((1, 2, 3)) > 50, out, torch.full_like(out, float("nan")))

        ss = torch.cat([self.ssim(a, b, data_range=1.0, reduction="none") for a, b in zip(pred.split(16), tgt.split(16))])
        lp = self.lpips(pred, tgt)
        # temporal: consecutive frames
        do, dg = pred[1:] - pred[:-1], tgt[1:] - tgt[:-1]
        mm = m[1:] * m[:-1]
        den = (mm.sum((1, 2, 3)) * 3).clamp_min(1)
        te = ((do - dg).abs() * mm).sum((1, 2, 3)) / den
        fo, fg = (do.abs() * mm).sum((1, 2, 3)) / den, (dg.abs() * mm).sum((1, 2, 3)) / den
        tlp = (self.lpips(pred[1:], pred[:-1]) - self.lpips(tgt[1:], tgt[:-1])).abs()
        nan = torch.full((1,), float("nan"), device=pred.device)
        r = dict(psnr=psnr(m), psnr_cov=psnr(m * cov), psnr_hole=psnr(m * (1 - cov)), ssim=ss, lpips=lp,
                 tE=torch.cat([nan, te]), flick_o=torch.cat([nan, fo]), flick_g=torch.cat([nan, fg]),
                 tlpips=torch.cat([nan, tlp]))
        r = {k: v.float().cpu().numpy() for k, v in r.items()}
        r["edge_f1"] = edge_f1(pred, tgt, m)
        return r


def edge_f1(pred, tgt, m, tol=2):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    P = (pred.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    T = (tgt.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    M = m[:, 0].cpu().numpy() > 0.5
    out = np.empty(len(P), np.float32)
    for j in range(len(P)):
        ep = (cv2.Canny(cv2.cvtColor(P[j], cv2.COLOR_RGB2GRAY), 80, 160) > 0) & M[j]
        eg = (cv2.Canny(cv2.cvtColor(T[j], cv2.COLOR_RGB2GRAY), 80, 160) > 0) & M[j]
        if eg.sum() < 20:
            out[j] = np.nan
            continue
        prec = (ep & (cv2.dilate(eg.astype(np.uint8), k) > 0)).sum() / max(ep.sum(), 1)
        rec = (eg & (cv2.dilate(ep.astype(np.uint8), k) > 0)).sum() / eg.sum()
        out[j] = 2 * prec * rec / max(prec + rec, 1e-9)
    return out


def depth_metrics(dpred, dgt, m):
    """per-frame AbsRel, delta<1.10 on pixels where both depths exist, coverage of scored pixels."""
    ok = (dpred > 0) & torch.isfinite(dgt) & (dgt > 0) & (m[:, 0] > 0.5)
    rel = ((dpred - dgt).abs() / dgt.clamp_min(1e-3))
    ratio = torch.maximum(dpred / dgt.clamp_min(1e-3), dgt / dpred.clamp_min(1e-3))
    n = ok.sum((1, 2)).clamp_min(1)
    absrel = (rel * ok).sum((1, 2)) / n
    d110 = ((ratio < 1.10) & ok).sum((1, 2)) / n
    cov = ((dpred > 0) & (m[:, 0] > 0.5)).sum((1, 2)) / (m[:, 0] > 0.5).sum((1, 2)).clamp_min(1)
    return dict(depth_absrel=absrel.cpu().numpy(), depth_d110=d110.cpu().numpy(), coverage=cov.cpu().numpy())


# ------------------------------------------------------------------ inference
def load_model(path):
    st = torch.load(path, map_location="cuda")
    n_cams = 4
    model = ChaseDiT(st["config"].get("size", "S"), warp=True, n_cams=n_cams).cuda().eval()
    model.load_state_dict(st["ema"])
    return model, st


@torch.no_grad()
def contexts(model, E: Episode, tok):
    out = []
    for s in range(0, E.n, 32):
        gt = E.gt[s:s + 32]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.encode_context(tok[s:s + 32], E.d.rays[E.d.mis[gt]]))
    return torch.cat(out)


@torch.no_grad()
def run_mode(model, E: Episode, ctx, mode: str, seed: int):
    d, gen = E.d, torch.Generator(device="cuda").manual_seed(seed)
    if mode == "cold":
        zs = []
        for s in range(0, E.n, 32):
            q = E.gt[s:s + 32]
            eps = torch.randn((len(q), 4, 32, 32), generator=gen, device="cuda")
            zp = torch.randn((len(q), 4, 32, 32), generator=gen, device="cuda")
            zs.append(euler_sample(model, ctx[s:s + 32], d.chase[q], zp, torch.ones(len(q), device="cuda"), 20,
                                   eps, 1.0, z_warp=d.zw(q)))
        return torch.cat(zs)
    zs, prev = [], None
    for j in range(E.n):
        q = E.gt[j:j + 1]
        eps = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
        en = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
        zw = d.zw(q)
        if mode == "warm_prev_r30" and j % 30 == 0:
            prev = None
        use_prev = prev is not None and mode != "prior_noprev"
        if use_prev:
            tau = torch.full((1,), 0.1, device="cuda")
            zp = noisy(prev, en, tau)
        else:
            tau, zp = torch.ones(1, device="cuda"), en
        if prev is None:                                          # first frame (or restart): cold, 20 steps
            z = euler_sample(model, ctx[j:j + 1], d.chase[q], zp, tau, 20, eps, 1.0, z_warp=zw)
        elif mode in ("warm_prev", "warm_prev_r30"):
            z = euler_sample(model, ctx[j:j + 1], d.chase[q], zp, tau, 3,
                             noisy(prev, eps, torch.tensor([0.5], device="cuda")), 0.5, z_warp=zw)
        else:                                                     # warm_prior / prior_noprev
            z = euler_sample(model, ctx[j:j + 1], d.chase[q], zp, tau, 4,
                             noisy(zw, eps, torch.tensor([0.5], device="cuda")), 0.5, z_warp=zw)
        zs.append(z)
        prev = z
    return torch.cat(zs)


def dec(vae, z, lat_std):
    return torch.cat([decode(vae, c, lat_std) for c in z.split(16)]).clamp(0, 1)


def to_u8(x):
    return (x.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)


# ------------------------------------------------------------------ latency
@torch.no_grad()
def latency(model, E: Episode, dino, vae, taesd, n=60):
    names = ["upload", "geometry", "taesd_enc", "dino_ctx", "dit_warm4", "dit_cold20", "vae_dec", "taesd_dec", "download"]
    acc = {k: [] for k in names}
    n = min(n, E.n - 10)
    imgs_cpu = torch.from_numpy(E.d.images(E.g[:n + 10])).pin_memory()
    rgb_cpu, dep_cpu = E.rgb.cpu().pin_memory(), E.dep.cpu().pin_memory()
    for j in range(n + 10):
        i = int(E.d.idx[E.g[j]])
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(len(names) + 1)]
        q = E.gt[j:j + 1]
        ev[0].record()
        im = imgs_cpu[j:j + 1].cuda(non_blocking=True)
        E.rgb[i].copy_(rgb_cpu[i], non_blocking=True)
        E.dep[i].copy_(dep_cpu[i], non_blocking=True)
        ev[1].record()
        wi, _, _ = E.prior(i)
        ev[2].record()
        zw = taesd.encode(wi[None] * 2 - 1).latents / E.d.lat_std
        ev[3].record()
        tok = tokens(dino, im)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(tok, E.d.rays[E.d.mis[q]])
        ev[4].record()
        zp, tau = torch.randn_like(zw), torch.full((1,), 0.1, device="cuda")
        z = euler_sample(model, ctx, E.d.chase[q], zp, tau, 4, noisy(zw, torch.randn_like(zw), torch.tensor([0.5], device="cuda")),
                         0.5, z_warp=zw)
        ev[5].record()
        euler_sample(model, ctx, E.d.chase[q], zp, torch.ones(1, device="cuda"), 20, torch.randn_like(zw), 1.0, z_warp=zw)
        ev[6].record()
        x = decode(vae, z, E.d.lat_std)
        ev[7].record()
        x2 = decode(taesd, z, E.d.lat_std)
        ev[8].record()
        x2.clamp(0, 1).mul(255).byte().cpu()
        ev[9].record()
        torch.cuda.synchronize()
        if j >= 10:
            for k, nme in enumerate(names):
                acc[nme].append(ev[k].elapsed_time(ev[k + 1]))
    ms = {k: float(np.median(v)) for k, v in acc.items()}
    common = ms["upload"] + ms["geometry"] + ms["taesd_enc"] + ms["dino_ctx"] + ms["download"]
    tot = {"warm4_vae": common + ms["dit_warm4"] + ms["vae_dec"], "warm4_taesd": common + ms["dit_warm4"] + ms["taesd_dec"],
           "cold20_vae": common + ms["dit_cold20"] + ms["vae_dec"], "cold20_taesd": common + ms["dit_cold20"] + ms["taesd_dec"],
           "geometry_only": ms["upload"] + ms["geometry"] + ms["download"]}
    return dict(stage_ms=ms, total_ms=tot, fps={k: 1000 / v for k, v in tot.items()},
                gpu=torch.cuda.get_device_name(), note="median of %d frames, batch 1, warm-up excluded" % n)


# ------------------------------------------------------------------ main
def episode_lists(ds: Path, cfg: dict):
    infos = {p.parent.name: json.load(open(p)) for p in sorted(ds.glob("*/info.json"))
             if (p.parent / "features" / "DONE").exists()}
    sel = list(cfg["val"])
    seen = [k for k, v in infos.items() if v["split"] == "val_seen" and k not in sel]
    unseen = [k for k, v in infos.items() if v["split"] == "val_unseen" and k not in sel]
    return sel, seen, unseen, infos


def spread(lst, n, infos):
    """n episodes spread over robot classes / robots (round robin over robot class)."""
    if n <= 0 or n >= len(lst):
        return lst
    by = {}
    for k in lst:
        by.setdefault(infos[k]["robot_class"], []).append(k)
    out, i = [], 0
    while len(out) < n:
        for c in sorted(by):
            if i < len(by[c]) and len(out) < n:
                out.append(by[c][i])
        i += 1
    return sorted(out)


def nanmean(x):
    x = np.asarray(x, np.float64)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="isaac_c5")
    ap.add_argument("--ds-root", default=str(WORK_DIR / "datasets" / "isaac_v1"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sweep", action="store_true", help="score all checkpoints on the selection episodes, pick best")
    ap.add_argument("--sweep-frames", type=int, default=100)
    ap.add_argument("--ckpt-cold", default=None, help="default: from sweep.json")
    ap.add_argument("--ckpt-warm", default=None, help="default: from sweep.json")
    ap.add_argument("--n-seen", type=int, default=0, help="0 = all val_seen episodes not used for selection")
    ap.add_argument("--n-unseen", type=int, default=0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--videos", type=int, default=3, help="demo videos per split")
    ap.add_argument("--video-seconds", type=float, default=30)
    ap.add_argument("--latency", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    ds = Path(args.ds_root)
    train_multi.DS_ROOT = ds
    run = WORK_DIR / "runs" / args.run
    out = WORK_DIR / "outputs" / "deep_eval" / (args.tag or args.run)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(run / "config.json"))
    sel, seen, unseen, infos = episode_lists(ds, cfg)
    dino, vae, taesd, fm = load_dino(), load_vae(), load_taesd(), FrameMetrics()

    if args.sweep:
        cks = sorted(run.glob("checkpoints/step_*.pt")) + [run / "checkpoints/best.pt", run / "checkpoints/last.pt"]
        res, seen_steps = [], {}
        eps = [Episode(ds, e, cfg["lat_std"], args.sweep_frames) for e in sel]
        toks = [torch.cat([tokens(dino, torch.from_numpy(E.d.images(E.g[s:s + 32])).cuda()).bfloat16()
                           for s in range(0, E.n, 32)]) for E in eps]
        for ck in cks:
            model, st = load_model(ck)
            if st["step"] in seen_steps:
                res.append(dict(seen_steps[st["step"]], ckpt=str(ck.relative_to(WORK_DIR))))
                continue
            r = dict(ckpt=str(ck.relative_to(WORK_DIR)), step=int(st["step"]))
            for mode in ("cold", "warm_prev", "warm_prior"):
                lp = []
                for k, (E, tok) in enumerate(zip(eps, toks)):
                    x = dec(vae, run_mode(model, E, contexts(model, E, tok), mode, 1000 + k), E.d.lat_std)
                    v = E.valid
                    lp += list(fm.lpips((x * E.m + E.tgt * (1 - E.m))[v], E.tgt[v]).cpu().numpy())
                r[f"{mode}_lpips"] = float(np.mean(lp))
            print(json.dumps(r), flush=True)
            res.append(r)
            seen_steps[st["step"]] = {k: v for k, v in r.items() if k != "ckpt"}
        best_cold = min(res, key=lambda r: r["cold_lpips"])
        best_warm = min(res, key=lambda r: min(r["warm_prev_lpips"], r["warm_prior_lpips"]))
        json.dump(dict(selection_episodes=sel, frames=args.sweep_frames, results=res,
                       best_cold=best_cold["ckpt"], best_warm=best_warm["ckpt"]), open(out / "sweep.json", "w"), indent=1)
        print("best cold:", best_cold["ckpt"], "best warm:", best_warm["ckpt"], flush=True)
        return

    sw = json.load(open(out / "sweep.json")) if (out / "sweep.json").exists() else {}
    ck_cold = args.ckpt_cold or sw.get("best_cold") or str((run / "checkpoints/best.pt").relative_to(WORK_DIR))
    ck_warm = args.ckpt_warm or sw.get("best_warm") or ck_cold
    # one label per distinct checkpoint; every model method runs on each
    cks = {"best": ck_cold} if ck_cold == ck_warm else {"best_cold": ck_cold, "best_warm": ck_warm}
    models = {name: load_model(WORK_DIR / ck)[0] for name, ck in cks.items()}
    test = [("val_seen", e) for e in spread(seen, args.n_seen, infos)] + \
           [("val_unseen", e) for e in spread(unseen, args.n_unseen, infos)]
    print(json.dumps(dict(checkpoints=cks, n_test=len(test), test=[e for _, e in test])), flush=True)
    vid_eps = {e for split in ("val_seen", "val_unseen") for e in [x for s, x in test if s == split][:args.videos]}
    fl = open(out / "frames.jsonl", "w")
    curves = {}                     # (split, ckpt, method) -> list of per-frame lpips arrays (NaN = invalid)
    lat = None
    for k, (split, ep) in enumerate(test):
        t0 = time.time()
        E = Episode(ds, ep, cfg["lat_std"], args.frames)
        tok = torch.cat([tokens(dino, torch.from_numpy(E.d.images(E.g[s:s + 32])).cuda()).bfloat16()
                         for s in range(0, E.n, 32)])
        pri = [E.prior(int(i), past=(0,)) for i in E.d.idx[E.g]]
        g1 = torch.stack([p[0] for p in pri]); d1 = torch.stack([p[2] for p in pri])
        pri = [E.prior(int(i)) for i in E.d.idx[E.g]]
        gm = torch.stack([p[0] for p in pri]); cov = torch.stack([p[1] for p in pri])[:, None]
        dm = torch.stack([p[2] for p in pri])
        del pri
        outs = {("geom", "geom_1f"): g1, ("geom", "geom_mem"): gm,
                ("geom", "geom_mem_lat"): dec(vae, E.d.zw(E.gt), E.d.lat_std),
                ("geom", "vae_recon"): dec(vae, E.d.lat[E.gt], E.d.lat_std)}
        extra = {"geom_1f": depth_metrics(d1, E.depth, E.m), "geom_mem": depth_metrics(dm, E.depth, E.m)}
        vids = {}
        for cname, model in models.items():
            ctx = contexts(model, E, tok)
            for mode in MODEL:
                outs[(cname, mode)] = dec(vae, run_mode(model, E, ctx, mode, 1000 + k), E.d.lat_std)
        for (cname, mode), x in outs.items():
            r = fm(x, E.tgt, E.m, cov)
            r |= extra.get(mode, {}) if cname == "geom" else {}
            for j in range(E.n):
                rec = dict(episode=ep, split=split, env=infos[ep]["env"], robot=infos[ep]["robot"],
                           robot_class=infos[ep]["robot_class"], ckpt=cname, method=mode, frame=int(E.d.idx[E.g[j]]),
                           valid=bool(E.valid[j]), valid_prev=bool(j > 0 and E.valid[j] and E.valid[j - 1]))
                rec |= {key: (None if not np.isfinite(v[j]) else round(float(v[j]), 5)) for key, v in r.items()}
                fl.write(json.dumps(rec) + "\n")
            lp = np.where(E.valid, r["lpips"], np.nan)
            curves.setdefault((split, cname, mode), []).append(lp)
            if ep in vid_eps:
                vids[(cname, mode)] = x
        fl.flush()
        if ep in vid_eps:
            write_video(out / "videos" / f"{ep}_compare.mp4", E, vids, cks, args.video_seconds)
        if args.latency and lat is None:
            lat = latency(models[list(cks)[-1]], E, dino, vae, taesd)
            json.dump(lat, open(out / "latency.json", "w"), indent=1)
            print("latency", json.dumps(lat), flush=True)
        print(f"[{k + 1}/{len(test)}] {split} {ep} {time.time() - t0:.0f}s "
              + " ".join(f"{c[:6]}/{m}={nanmean(np.array(v[-1])):.3f}" for (s, c, m), v in curves.items()
                         if s == split), flush=True)
        del E, outs, vids, tok
        torch.cuda.empty_cache()
    fl.close()
    np.savez_compressed(out / "curves.npz", **{"|".join(k): np.stack(v) for k, v in curves.items()})
    json.dump(dict(checkpoints=cks, test=test, selection_episodes=sel, frames=args.frames),
              open(out / "settings.json", "w"), indent=1)
    print("done", out, flush=True)


def write_video(path, E: Episode, vids, cks, seconds):
    """top: 4 on-board cameras; bottom: geometry preview | cold | warm | ground truth (robot from its model)."""
    cold_c, warm_c = list(cks)[0], list(cks)[-1]
    panels = [(("geom", "geom_mem"), "geometry + memory"), ((cold_c, "cold"), "model: cold"),
              ((warm_c, "warm_prior"), "model: warm (prior init)"), ((warm_c, "warm_prev"), "model: warm (prev init)")]
    w = imageio.get_writer(path, fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    tg = to_u8(E.tgt[: int(seconds * FPS)])
    arrs = {k: to_u8(vids[k][: int(seconds * FPS)]) for k, _ in panels}
    for j in range(len(tg)):
        rm = E.robot[j]
        cams = np.concatenate([cv2.resize(E.d.inputs[0][E.d.local[E.g[j]], c], (256, 256)) for c in range(4)], 1)
        cams = np.concatenate([cams, np.zeros((256, 256, 3), np.uint8)], 1)
        row = []
        for key, _ in panels:
            p = arrs[key][j].copy()
            p[rm] = tg[j][rm]
            row.append(p)
        row.append(tg[j])
        frame = np.concatenate([cams, np.concatenate(row, 1)], 0)
        labels = [("cameras: front / left / back / right (model input)", 8, 20)] + \
                 [(t, 8 + 256 * n, 276) for n, (_, t) in enumerate(panels)] + [("ground truth", 8 + 256 * 4, 276)]
        if not E.valid[j]:
            labels.append(("(frame not scored)", 1032, 20))
        for txt, x, y in labels:
            cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        w.append_data(frame)
    w.close()


if __name__ == "__main__":
    main()
