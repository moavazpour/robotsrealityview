"""How good, and how trustworthy, is the generated chase view? Scored against real photos.

    python scripts/eval_real.py --data datasets/real_v1 --run runs/vace14b --out outputs/real_eval

Methods: the geometric preview, VACE without training, VACE + LoRA (several seeds).
Quality: PSNR, SSIM, LPIPS; also PSNR on pixels a camera saw ("covered") and on holes.
Trust:
  1. objects: people / vehicles found by a detector in the real photo and in the output.
     Read the people row with care: the photo is some seconds older than the inputs, so people
     who walked are "missed" even by a perfect view. Vehicles are mostly parked.
     missed = real object absent from the output; invented = object only in the output.
  2. uncertainty: the spread over seeds should be large where the error is large
     (Spearman rho, and AUSE: 0 = perfect ranking, 1 = no better than random).
  3. trust map: a threshold on that spread is chosen on validation missions so that at least 90 %
     of the pixels called "trusted" are correct (error < TOL). The table shows what that
     threshold really delivers on the test missions.
Confidence intervals: bootstrap over clips (95 %). Clips of one mission are correlated and there are
only two test missions, so the intervals are optimistic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from realityview import vace as V
from realityview.splits import SPLITS

TOL = 0.10          # mean absolute RGB error of a "correct" pixel, after a 9 x 9 blur
GROUPS = {"person": {1}, "vehicle": {2, 3, 4, 6, 8}}   # COCO ids
blur = lambda x: F.avg_pool2d(x, 9, 1, 4, count_include_pad=False)


def pick(data: Path, split: str, n: int) -> list[Path]:
    out = []
    for m in SPLITS[split]:
        p = sorted(q for q in (data / m).glob("*.npz") if ".tmp" not in q.name)
        k = n // len(SPLITS[split])
        out += [p[i] for i in np.linspace(0, len(p) - 1, min(k, len(p))).astype(int)] if p else []
    return out


def psnr(se: torch.Tensor, m: torch.Tensor | None = None) -> float:
    v = se.mean() if m is None else (se[m].mean() if m.sum() > 500 else torch.tensor(float("nan")))
    return float(-10 * torch.log10(v.clamp(min=1e-8)))


def ause(err: np.ndarray, unc: np.ndarray, bins: int = 20) -> float:
    """Area between the sparsification curve by `unc` and by the true error, relative to random."""
    fr = np.arange(bins) / bins
    curve = lambda key: np.array([err[np.argsort(key)][: int(len(err) * (1 - f))].mean() for f in fr])
    orc, est = curve(err), curve(unc)
    return float((est - orc).mean() / (err.mean() - orc).mean())


def match(ref, hyp, iou_min=0.4):
    from torchvision.ops import box_iou

    if len(ref) == 0 or len(hyp) == 0:
        return 0
    iou, n = box_iou(ref, hyp), 0
    while iou.numel() and iou.max() >= iou_min:
        i, j = divmod(int(iou.argmax()), iou.shape[1])
        iou[i], iou[:, j] = -1, -1
        n += 1
    return n


class Scorer:
    def __init__(self, dev):
        import lpips
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as Wt, fasterrcnn_resnet50_fpn_v2

        self.lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
        self.det = fasterrcnn_resnet50_fpn_v2(weights=Wt.DEFAULT).to(dev).eval()

    @torch.no_grad()
    def boxes(self, x, thr):
        """Confident boxes of at least 24 px height per frame and group."""
        out = []
        for r in self.det(list(x)):
            big = (r["boxes"][:, 3] - r["boxes"][:, 1]) > 24
            out.append({g: r["boxes"][big & (r["scores"] > thr) & torch.isin(r["labels"], torch.tensor(list(ids), device=x.device))]
                        for g, ids in GROUPS.items()})
        return out

    @torch.no_grad()
    def __call__(self, out, gt, hole):
        """out, gt (3, T, H, W); hole (T, H, W) bool -> dict of clip means."""
        from skimage.metrics import structural_similarity

        o, g = out.transpose(0, 1), gt.transpose(0, 1)
        se = ((o - g) ** 2).mean(1)
        r = dict(psnr=psnr(se), psnr_cov=psnr(se, ~hole), psnr_hole=psnr(se, hole),
                 lpips=float(self.lp(o * 2 - 1, g * 2 - 1).mean()),
                 ssim=float(np.mean([structural_similarity(a, b, channel_axis=2, data_range=1.0) for a, b in
                                     zip(o[::4].permute(0, 2, 3, 1).cpu().numpy(), g[::4].permute(0, 2, 3, 1).cpu().numpy())])),
                 flicker=float((o[1:] - o[:-1]).abs().mean() / (g[1:] - g[:-1]).abs().mean()))
        # a real object counts when confident (0.7); it is found if the output has it at 0.4, and
        # an output object (0.7) is invented if the real photo has nothing there even at 0.4
        idx = slice(0, None, 8)
        gh, gl, oh, ol = self.boxes(g[idx], .7), self.boxes(g[idx], .4), self.boxes(o[idx], .7), self.boxes(o[idx], .4)
        for k in GROUPS:
            r[f"{k}_real"] = sum(len(a[k]) for a in gh)
            r[f"{k}_found"] = sum(match(a[k], b[k]) for a, b in zip(gh, ol))
            r[f"{k}_shown"] = sum(len(a[k]) for a in oh)
            r[f"{k}_backed"] = sum(match(a[k], b[k]) for a, b in zip(oh, gl))
        return r


def boot(x, f=np.nanmean, n=2000):
    x = np.asarray(x, float)
    idx = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    lo, hi = np.nanpercentile([f(x[i]) for i in idx], [2.5, 97.5])
    return f(x), lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", type=int, default=0, choices=(0, 4, 8), help="bits of the frozen weights, 0 = bf16")
    ap.add_argument("--data", type=Path, default=Path("datasets/real_v1"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/real_eval"))
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--n-cal", type=int, default=16)
    ap.add_argument("--n-select", type=int, default=8, help="validation clips for the checkpoint choice")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--no-zero-shot", action="store_true")
    args = ap.parse_args()
    from diffusers import AutoencoderKLWan
    from safetensors import safe_open
    from scipy.stats import spearmanr

    dev = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)

    def read(p):
        with safe_open(p, "pt") as f:
            return f.metadata(), {k: f.get_tensor(k) for k in f.keys()}

    meta, sd = read(args.run / "best.safetensors")
    repo = V.MODELS[meta["model"]]
    ctx, neg = torch.load(args.run / "text.pt").to(dev, torch.bfloat16).split(1)
    vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.bfloat16).to(dev)
    dit = V.load_dit(repo, dev, args.quant).eval()
    V.add_lora(dit, int(meta["rank"]))
    V.load_lora(dit, sd)
    score = Scorer(dev)

    def run_clip(p, seeds, zero_shot):
        c = V.load_clip(p)
        gt, prev, hole = c["tgt"].to(dev), c["prev"].to(dev), c["hole"][0].to(dev) > 0.5
        ctrl = V.control(vae, prev[None], c["hole"][None].to(dev))
        res = {"preview": prev}
        if zero_shot:
            dit.disable_adapters()
            res["vace_zero_shot"] = V.decode(vae, V.sample(dit, ctrl, ctx, args.steps, 0, neg, cfg=4.0))[0]
            # without guidance too: "ours" runs without it, at half the cost
            res["vace_zero_shot_no_cfg"] = V.decode(vae, V.sample(dit, ctrl, ctx, args.steps, 0))[0]
            dit.enable_adapters()
        outs = torch.stack([V.decode(vae, V.sample(dit, ctrl, ctx, args.steps, s))[0] for s in range(seeds)])
        res["ours"] = outs[0]
        # blurred error and seed spread on every 4th frame and 8th pixel
        e = blur((outs[0] - gt).abs().mean(0)[::4, None])[:, 0, 4::8, 4::8]
        u = blur(outs.std(0).mean(0)[::4, None])[:, 0, 4::8, 4::8]
        return c, gt, hole, res, e.cpu().numpy().ravel(), u.cpu().numpy().ravel()

    # choose the checkpoint by LPIPS of real samples on the validation missions, not by the flow loss
    cks = [args.run / "best.safetensors", *sorted(args.run.glob("step_*.safetensors"))]
    if len(cks) > 1:
        clips = [(c := V.load_clip(p), V.control(vae, c["prev"][None].to(dev), c["hole"][None].to(dev)))
                 for p in pick(args.data, "val", args.n_select)]
        lp = {}
        for ck in cks:
            m, w = read(ck)
            V.load_lora(dit, w)
            outs = [V.decode(vae, V.sample(dit, k, ctx, args.steps, 0))[0].transpose(0, 1) for _, k in clips]
            with torch.no_grad():
                lp[ck] = float(np.mean([float(score.lp(o * 2 - 1, c["tgt"].to(dev).transpose(0, 1) * 2 - 1).mean()) for o, (c, _) in zip(outs, clips)]))
            print(f"{ck.name} (step {m['step']}): validation LPIPS {lp[ck]:.4f}", flush=True)
        meta, sd = read(min(lp, key=lp.get))
        V.load_lora(dit, sd)
        print("evaluating step", meta["step"], flush=True)

    ce, cu = map(np.concatenate, zip(*[run_clip(p, args.seeds, False)[4:] for p in pick(args.data, "val", args.n_cal)]))
    order = np.argsort(cu)
    good = np.cumsum(ce[order] < TOL) / np.arange(1, len(ce) + 1)
    k = np.nonzero(good >= 0.9)[0]
    thr = float(cu[order][k[-1]]) if len(k) else 0.0
    print(f"trust threshold {thr:.4f}: covers {np.mean(cu <= thr):.0%} of calibration pixels", flush=True)

    rows, trust, strips = [], [], []
    for n, p in enumerate(pick(args.data, "test", args.n_test)):
        c, gt, hole, res, e, u = run_clip(p, args.seeds, not args.no_zero_shot)
        for name, x in res.items():
            rows.append(dict(clip=p.stem, mission=c["meta"]["mission"], method=name, hole=c["meta"]["hole"], **score(x, gt, hole)))
        t = u <= thr
        trust.append(dict(rho=float(spearmanr(e, u)[0]), ause=ause(e, u), cover=float(t.mean()), all_ok=float((e < TOL).mean()),
                          trusted_ok=float((e[t] < TOL).mean()) if t.any() else float("nan"),
                          flagged_ok=float((e[~t] < TOL).mean()) if (~t).any() else float("nan")))
        tm = torch.from_numpy(t.reshape(-1, *gt[0, 0, 4::8, 4::8].shape)[-1].astype(np.float32))[None, None]
        tm = F.interpolate(tm, size=gt.shape[-2:])[0].to(dev)
        shade = res["ours"][:, -1] * (0.35 + 0.65 * tm)
        im = torch.cat([*(x[:, -1] for x in res.values()), shade, gt[:, -1]], 2)
        im = (im.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        strips.append(cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        print(n, {r["method"]: (round(r["psnr"], 2), round(r["lpips"], 3)) for r in rows[-len(res):]}, trust[-1], flush=True)
        json.dump(dict(threshold=thr, lora_step=meta["step"], rows=rows, trust=trust), open(args.out / "clips.json", "w"), indent=1)

    names = list(dict.fromkeys(r["method"] for r in rows))
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    L = [f"# Real-photo evaluation ({len(trust)} clips, {len({r['mission'] for r in rows})} held-out missions, LoRA step {meta['step']})", "",
         "| method | PSNR | PSNR covered | PSNR holes | SSIM | LPIPS | flicker ratio |", "|---|---|---|---|---|---|---|"]
    for m in names:
        R = [r for r in rows if r["method"] == m]
        L.append(f"| {m} | " + " | ".join(f3(boot([r[k] for r in R])) for k in ("psnr", "psnr_cov", "psnr_hole", "ssim", "lpips", "flicker")) + " |")
    L += ["", "| method | people found | people invented | vehicles found | vehicles invented |", "|---|---|---|---|---|"]
    for m in names:
        s = lambda k: sum(r[k] for r in rows if r["method"] == m)
        L.append(f"| {m} | " + " | ".join(f"{s(g + '_found')}/{s(g + '_real')} | {s(g + '_shown') - s(g + '_backed')}/{s(g + '_shown')}" for g in GROUPS) + " |")
    L += ["", "The photo is a few seconds older than the inputs: people who moved count as missed or invented, whatever the model does."]
    L += ["", "| trust measure | value |", "|---|---|"]
    for k, d in dict(rho="Spearman(error, seed spread)", ause="AUSE (0 perfect, 1 random)", all_ok="correct pixels, whole image",
                     cover="share of the image called trusted", trusted_ok="correct pixels, trusted part (target 0.90)",
                     flagged_ok="correct pixels, flagged part").items():
        L.append(f"| {d} | {f3(boot([t[k] for t in trust]))} |")
    (args.out / "summary.md").write_text("\n".join(L) + "\n")
    order = " | ".join([*names, "ours with untrusted areas dark", "real photo"])
    for i in range(0, len(strips), 8):
        cv2.imwrite(str(args.out / f"strips_{i // 8}.jpg"), np.concatenate(strips[i:i + 8])[..., ::-1])
    print("\n".join(L), "\nimage columns:", order)


if __name__ == "__main__":
    main()
