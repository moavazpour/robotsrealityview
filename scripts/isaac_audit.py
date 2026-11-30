"""Audit of the Isaac Reality-View dataset (CPU only, safe to run next to the generator / training).

For every finished episode: valid-frame fraction, robot size in the chase view, speed, lighting, people /
movers / clutter, robot class, environment, split. Writes
    outputs/isaac_audit/stats.json     per-episode rows + totals + coverage tables
    outputs/isaac_audit/summary.md     human-readable tables (goes into the docs)
    outputs/isaac_audit/sheet_*.jpg    contact sheets: front camera | chase view, one random valid frame per episode
and flags suspicious episodes (few valid frames, robot almost invisible, robot not moving).

Usage (server):  .venv/bin/python scripts/isaac_audit.py [--src ~/dataset/isaac_rv_v1]
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", default=os.path.expanduser("~/dataset/isaac_rv_v1"))
ap.add_argument("--out", default="outputs/isaac_audit")
ap.add_argument("--per-sheet", type=int, default=24)
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
plan = json.load(open(src / "plan.json"))["episodes"]

rows = []
for e in plan:
    d = src / e["split"] / e["id"]
    if not (d / "info.json").exists():
        continue
    info = json.load(open(d / "info.json"))
    meta = [json.loads(l) for l in open(d / "meta.jsonl")]
    valid = np.array([m["valid"] for m in meta])
    px = np.array([m["robot_px"] for m in meta])
    sp = np.array([m.get("speed", 0.0) for m in meta])
    rows.append(dict(id=e["id"], env=e["env"], split=e["split"], robot=e["robot"], cls=info["robot_class"],
                     height=info["robot_height_m"], n=len(meta), valid=float(valid.mean()),
                     robot_px_med=float(np.median(px[valid])) if valid.any() else 0.0,
                     speed_mean=float(sp.mean()), moving=float((sp > 0.05).mean()),
                     light_scale=e["light_scale"], light_temp=e["light_temp"], dome=e["dome"],
                     people=e["n_people"], movers=e["n_movers"], clutter=e["n_clutter"]))

skipped = [p.name.replace(".skipped", "") for p in src.glob("*/*.skipped")]
flags = []
for r in rows:
    why = []
    if r["valid"] < 0.5:
        why.append(f"only {r['valid']:.0%} valid frames")
    if r["robot_px_med"] < 150:
        why.append(f"robot small in chase view ({r['robot_px_med']:.0f} px)")
    if r["moving"] < 0.3:
        why.append(f"robot moving only {r['moving']:.0%} of the time")
    if why:
        flags.append(dict(id=r["id"], why=why))


def table(key):
    c = defaultdict(lambda: [0, 0])
    for r in rows:
        c[r[key]][0] += 1
        c[r[key]][1] += round(r["valid"] * r["n"])
    return {k: dict(episodes=v[0], valid_frames=v[1]) for k, v in sorted(c.items())}


tot_frames = sum(r["n"] for r in rows)
tot_valid = sum(round(r["valid"] * r["n"]) for r in rows)
stats = dict(episodes=len(rows), planned=len(plan), skipped=skipped, frames=tot_frames, valid_frames=tot_valid,
             by_split=table("split"), by_env=table("env"), by_class=table("cls"), by_robot=table("robot"),
             light_scale=[min(r["light_scale"] for r in rows), max(r["light_scale"] for r in rows)],
             light_temp=[min(r["light_temp"] for r in rows), max(r["light_temp"] for r in rows)],
             people=dict(Counter(r["people"] for r in rows)), flags=flags, rows=rows)
json.dump(stats, open(out / "stats.json", "w"), indent=1)

md = [f"# Isaac dataset audit\n", f"{len(rows)} / {len(plan)} episodes finished, {len(skipped)} skipped "
      f"(no drivable path), {tot_frames} frames, {tot_valid} valid ({tot_valid / max(tot_frames, 1):.1%}).\n",
      f"Lighting: intensity x{stats['light_scale'][0]:.2f}-{stats['light_scale'][1]:.2f}, "
      f"colour temperature {stats['light_temp'][0]}-{stats['light_temp'][1]} K.\n"]
for name, key in (("split", "by_split"), ("environment", "by_env"), ("robot class", "by_class"), ("robot", "by_robot")):
    md += [f"\n| {name} | episodes | valid frames |", "|---|---:|---:|"]
    md += [f"| {k} | {v['episodes']} | {v['valid_frames']} |" for k, v in stats[key].items()]
md += ["\n## Flagged episodes\n"] + ([f"- {f['id']}: {'; '.join(f['why'])}" for f in flags] or ["none"])
(out / "summary.md").write_text("\n".join(md) + "\n")

# contact sheets: front camera | chase view, one random valid frame per episode
rng = random.Random(0)
for s in range(0, len(rows), a.per_sheet):
    tiles = []
    for r in rows[s:s + a.per_sheet]:
        d = src / r["split"] / r["id"]
        meta = [json.loads(l) for l in open(d / "meta.jsonl")]
        ok = [m["i"] for m in meta if m["valid"]] or [0]
        i = rng.choice(ok)
        front = cv2.resize(cv2.imread(str(d / "ego" / "cam0" / f"{i:06d}.jpg")), (192, 192))
        chase = cv2.resize(cv2.imread(str(d / "chase" / f"{i:06d}.png")), (192, 192))
        t = np.concatenate([front, chase], 1)
        lbl = f"{r['id'][:6]} {r['env'][:14]} {r['robot']}"
        cv2.putText(t, lbl, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, lbl, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[k:k + 4], 1) for k in range(0, len(tiles), 4)], 0)
    cv2.imwrite(str(out / f"sheet_{s // a.per_sheet:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

print(open(out / "summary.md").read())
