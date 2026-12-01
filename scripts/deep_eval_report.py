"""Tables + plots from scripts/isaac_deep_eval.py output (CPU only).

Aggregation: per episode the mean over its valid frames, then mean +- standard error over episodes
(every episode counts equally). Model vs geometry baseline: paired per-episode difference with a 95 %
bootstrap interval and the fraction of episodes where the model is better.

Usage:  python scripts/deep_eval_report.py [--dir outputs/deep_eval/isaac_c5]
Writes summary.md, summary.json, drift.png into that folder.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="outputs/deep_eval/isaac_c5")
a = ap.parse_args()
D = Path(a.dir)

APP = ["psnr", "ssim", "lpips", "psnr_cov", "psnr_hole", "edge_f1"]
TMP = ["tE", "tlpips"]
GEO = ["depth_absrel", "depth_d110", "coverage"]
LOWER = {"lpips", "tE", "tlpips", "depth_absrel"}
ORDER = ["geom_1f", "geom_mem", "geom_mem_lat", "cold", "warm_prev", "warm_prior", "prior_noprev", "warm_prev_r30",
         "vae_recon"]
LABEL = dict(geom_1f="geometry only (current frame)", geom_mem="geometry + spatial memory",
             geom_mem_lat="geometry + memory, as the model sees it (TAESD/VAE)", cold="model cold (20 steps)",
             warm_prev="model warm, init from previous output (3 steps)",
             warm_prior="model warm, init from geometry (4 steps)", prior_noprev="geometry init, no previous frame",
             warm_prev_r30="warm prev-init + cold restart every 3 s", vae_recon="VAE reconstruction of GT (ceiling)")

# ---- per-episode means
ep_sum = defaultdict(lambda: defaultdict(list))      # (split, ckpt, method, episode) -> metric -> values
meta = {}
for line in open(D / "frames.jsonl"):
    r = json.loads(line)
    if not r["valid"]:
        continue
    key = (r["split"], r["ckpt"], r["method"], r["episode"])
    meta[r["episode"]] = (r["env"], r["robot"], r["robot_class"])
    for m in APP + GEO:
        if r.get(m) is not None:
            ep_sum[key][m].append(r[m])
    if r["valid_prev"]:
        for m in TMP + ["flick_o", "flick_g"]:
            if r.get(m) is not None:
                ep_sum[key][m].append(r[m])
ep_mean = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in ep_sum.items()}
for k, d in ep_mean.items():
    if "flick_o" in d:
        d["flicker_ratio"] = d["flick_o"] / max(d["flick_g"], 1e-9)
TMP = TMP + ["flicker_ratio"]

splits = sorted({k[0] for k in ep_mean})
rows = sorted({(k[1], k[2]) for k in ep_mean}, key=lambda x: (x[0] != "geom", ORDER.index(x[1]) if x[1] in ORDER else 99, x[0]))


def agg(split, ck, meth, m, eps=None):
    v = [d[m] for (s, c, me, e), d in ep_mean.items() if s == split and c == ck and me == meth and m in d
         and (eps is None or e in eps)]
    return (float(np.mean(v)), float(np.std(v) / max(np.sqrt(len(v)), 1)), len(v)) if v else (np.nan, np.nan, 0)


def paired(split, a_, b_, m):
    """b - a per episode (a, b = (ckpt, method)); returns mean, 95 % CI, fraction where b better."""
    ea = {e: d[m] for (s, c, me, e), d in ep_mean.items() if s == split and (c, me) == a_ and m in d}
    eb = {e: d[m] for (s, c, me, e), d in ep_mean.items() if s == split and (c, me) == b_ and m in d}
    common = sorted(set(ea) & set(eb))
    if not common:
        return None
    diff = np.array([eb[e] - ea[e] for e in common])
    rng = np.random.default_rng(0)
    boots = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
    better = (diff < 0) if m in LOWER else (diff > 0)
    return dict(mean=float(diff.mean()), ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                frac_better=float(better.mean()), n=len(common))


summary = {"settings": json.load(open(D / "settings.json")) if (D / "settings.json").exists() else {}}
md = ["# Detailed evaluation: " + D.name, ""]
st = summary["settings"]
if st:
    md += [f"Checkpoints: {st['checkpoints']}. Test episodes: {len(st['test'])} "
           f"(the {len(st['selection_episodes'])} episodes used for checkpoint selection are excluded). "
           f"{st['frames']} frames each (30 s at 10 fps); only valid frames are scored; robot pixels excluded.", ""]
if (D / "sweep.json").exists():
    sw = json.load(open(D / "sweep.json"))
    summary["sweep"] = sw
    md += ["## Checkpoint sweep (selection episodes, first %d frames, LPIPS lower = better)" % sw["frames"], "",
           "| checkpoint | step | cold | warm (prev init) | warm (geometry init) |", "|---|---|---|---|---|"]
    md += [f"| {r['ckpt'].split('/')[-1]} | {r['step']} | {r['cold_lpips']:.4f} | {r['warm_prev_lpips']:.4f} | "
           f"{r['warm_prior_lpips']:.4f} |" for r in sw["results"]]
    md += ["", f"best cold: `{sw['best_cold']}`, best warm: `{sw['best_warm']}`", ""]

summary["table"] = {}
for split in splits:
    n_ep = agg(split, "geom", "geom_mem", "lpips")[2]
    md += [f"## {split} ({n_ep} episodes)", "",
           "| method | ckpt | PSNR | SSIM | LPIPS | PSNR covered | PSNR holes | edge F1 | tE | tLPIPS | flicker ratio |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ck, meth in rows:
        vals = {m: agg(split, ck, meth, m) for m in APP + TMP}
        summary["table"][f"{split}|{ck}|{meth}"] = vals
        cells = [f"{vals[m][0]:.3f}" if np.isfinite(vals[m][0]) else "-" for m in APP + TMP]
        md.append(f"| {LABEL.get(meth, meth)} | {ck if ck != 'geom' else '-'} | " + " | ".join(cells) + " |")
    md += ["", "Geometric accuracy of the priors (true chase-camera depth):", "",
           "| prior | depth AbsRel | depth delta<1.10 | coverage |", "|---|---|---|---|"]
    for meth in ("geom_1f", "geom_mem"):
        v = {m: agg(split, "geom", meth, m) for m in GEO}
        summary["table"][f"{split}|geom|{meth}|depth"] = v
        md.append(f"| {LABEL[meth]} | {v['depth_absrel'][0]:.3f} | {v['depth_d110'][0]:.3f} | {v['coverage'][0]:.3f} |")
    md.append("")

# ---- model vs geometry baseline (paired)
md += ["## Does the generative model beat the geometry-only baseline?", "",
       "Paired per episode, difference = model - geometry + memory; 95 % bootstrap CI; share of episodes where the "
       "model is better.", "", "| split | ckpt / method | metric | difference | 95 % CI | episodes better |", "|---|---|---|---|---|---|"]
summary["paired"] = {}
for split in splits:
    for ck, meth in rows:
        if ck == "geom" or meth not in ("cold", "warm_prior", "warm_prev"):
            continue
        for m in ("lpips", "psnr", "psnr_cov", "psnr_hole", "edge_f1"):
            p = paired(split, ("geom", "geom_mem"), (ck, meth), m)
            if p:
                summary["paired"][f"{split}|{ck}|{meth}|{m}"] = p
                md.append(f"| {split} | {ck} / {meth} | {m} | {p['mean']:+.3f} | [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] | "
                          f"{p['frac_better']:.0%} of {p['n']} |")
md.append("")

# ---- by robot class (LPIPS)
md += ["## LPIPS by robot class", "", "| split | class | geometry + memory | cold | warm (geometry init) | warm (prev init) |",
       "|---|---|---|---|---|---|"]
model_ck = [c for c in sorted({k[1] for k in ep_mean}) if c != "geom"]
for split in splits:
    for cls in sorted({v[2] for v in meta.values()}):
        eps = {e for e, v in meta.items() if v[2] == cls}
        cells = [agg(split, "geom", "geom_mem", "lpips", eps)[0]] + \
                [agg(split, model_ck[-1], m, "lpips", eps)[0] for m in ("cold", "warm_prior", "warm_prev")]
        md.append(f"| {split} | {cls} | " + " | ".join(f"{x:.3f}" for x in cells) + " |")
md.append("")

# ---- drift
if (D / "curves.npz").exists():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cv = np.load(D / "curves.npz")
    ck = model_ck[-1]
    meths = ["geom_mem", "cold", "warm_prior", "prior_noprev", "warm_prev", "warm_prev_r30"]
    fig, axs = plt.subplots(1, len(splits), figsize=(7 * len(splits), 4.5), squeeze=False)
    md += ["## Temporal drift (warm inference)", "",
           f"Per-frame LPIPS averaged over episodes (checkpoint `{ck}`). early = frames 1-30 (first 3 s, after the cold "
           "first frame), late = last 100 frames; slope from a linear fit, LPIPS per 10 s.", "",
           "| split | method | early | late | late - early | slope / 10 s |", "|---|---|---|---|---|---|"]
    summary["drift"] = {}
    for ax, split in zip(axs[0], splits):
        for meth in meths:
            k = f"{split}|{'geom' if meth.startswith('geom') else ck}|{meth}"
            if k not in cv:
                continue
            c = cv[k]
            with np.errstate(all="ignore"):
                mc = np.nanmean(c, 0)
            t = np.arange(len(mc)) / 10
            ax.plot(t, mc, label=LABEL[meth], lw=1.2)
            ok = np.isfinite(mc) & (np.arange(len(mc)) >= 1)
            slope = np.polyfit(t[ok], mc[ok], 1)[0] * 10 if ok.sum() > 10 else np.nan
            early, late = np.nanmean(mc[1:31]), np.nanmean(mc[-100:])
            summary["drift"][k] = dict(early=float(early), late=float(late), slope_per_10s=float(slope))
            md.append(f"| {split} | {LABEL[meth]} | {early:.3f} | {late:.3f} | {late - early:+.3f} | {slope:+.4f} |")
        ax.set_title(split)
        ax.set_xlabel("time in episode [s]")
        ax.set_ylabel("LPIPS (lower = better)")
        ax.grid(alpha=.3)
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(D / "drift.png", dpi=110)
    md.append("")
    md.append("![drift](drift.png)")
    md.append("")

# ---- latency
if (D / "latency.json").exists():
    lt = json.load(open(D / "latency.json"))
    summary["latency"] = lt
    md += [f"## End-to-end latency ({lt['gpu']}, {lt['note']})", "", "| stage | ms |", "|---|---|"]
    md += [f"| {k} | {v:.1f} |" for k, v in lt["stage_ms"].items()]
    md += ["", "| pipeline | ms / frame | fps |", "|---|---|---|"]
    md += [f"| {k} | {v:.1f} | {lt['fps'][k]:.1f} |" for k, v in lt["total_ms"].items()]
    md.append("")

(D / "summary.md").write_text("\n".join(md))
json.dump(summary, open(D / "summary.json", "w"), indent=1, default=float)
print("\n".join(md))
