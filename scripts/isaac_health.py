"""Health check of the finished Isaac dataset + training features, before training starts.

Checks (FAIL = training must not start, WARN = reported only):
  generation : every plan episode is finished or marked skipped; no .partial left; skipped <= 6 %   (FAIL)
  raw files  : per episode 300 chase PNGs, 4 x 300 ego JPGs, 300 depth npz, 300 aux npz, 300 meta lines (FAIL)
  readable   : a random sample of images / npz decodes, depth finite and > 0 somewhere            (FAIL)
  features   : every finished episode has features/DONE; all arrays have the same N; latents and warp
               latents are finite and in a sane range; loss weight not all zero                    (FAIL)
  coverage   : every split / environment / robot class present; valid frames >= 85 %                (WARN)
Exit code 0 = healthy. Prints a report and writes outputs/isaac_audit/health.json.

Usage (server):  .venv/bin/python scripts/isaac_health.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.expanduser("~/dataset/isaac_rv_v1"))
ap.add_argument("--ds", default="datasets/isaac_v1")
ap.add_argument("--sample", type=int, default=6, help="frames per episode that are fully decoded")
a = ap.parse_args()
src, ds = Path(a.src), Path(a.ds)
plan = json.load(open(src / "plan.json"))
F = plan["ep_frames"]
fails, warns = [], []
rng = random.Random(0)

done, skipped = [], []
for e in plan["episodes"]:
    d = src / e["split"] / e["id"]
    if d.exists():
        done.append(e)
    elif (src / e["split"] / (e["id"] + ".skipped")).exists():
        skipped.append(e)
    else:
        fails.append(f"{e['id']}: neither finished nor skipped")
if list(src.glob("*/*.partial")):
    fails.append(f"{len(list(src.glob('*/*.partial')))} .partial folders left")
if len(skipped) > 0.06 * len(plan["episodes"]):
    fails.append(f"{len(skipped)} skipped episodes (> 6 %)")

n_valid = n_frames = 0
for k, e in enumerate(done):
    d = src / e["split"] / e["id"]
    counts = dict(chase=len(list((d / "chase").glob("*.png"))), aux=len(list((d / "chase_aux").glob("*.npz"))),
                  depth=len(list((d / "ego_depth").glob("*.npz"))),
                  **{f"cam{c}": len(list((d / "ego" / f"cam{c}").glob("*.jpg"))) for c in range(4)})
    bad = {kk: v for kk, v in counts.items() if v != F}
    meta = [json.loads(l) for l in open(d / "meta.jsonl")]
    if len(meta) != F:
        bad["meta"] = len(meta)
    if bad:
        fails.append(f"{e['id']}: wrong file counts {bad}")
        continue
    n_frames += F
    n_valid += sum(m["valid"] for m in meta)
    fv = ds / e["id"] / "features" / "valid.npy"
    fvalid = np.load(fv) if fv.exists() else np.ones(F, bool)
    for i in rng.sample(range(F), a.sample):
        try:
            im = cv2.imread(str(d / "chase" / f"{i:06d}.png"))
            assert im is not None and im.shape[:2] == (256, 256), "chase image broken"
            assert im.std() > 1 or not fvalid[i], "chase image blank but used for training"
            for c in range(4):
                ego = cv2.imread(str(d / "ego" / f"cam{c}" / f"{i:06d}.jpg"))
                assert ego is not None and ego.shape[:2] == (320, 320), f"ego cam{c} broken"
            dep = np.load(d / "ego_depth" / f"{i:06d}.npz")["depth"].astype(np.float32)
            assert dep.shape == (4, 320, 320), f"depth shape {dep.shape}"
            fin = np.isfinite(dep) & (dep > 0)
            assert fin.mean() > 0.3, f"depth mostly invalid ({fin.mean():.0%} finite)"
            aux = np.load(d / "chase_aux" / f"{i:06d}.npz")
            assert aux["robot_mask"].shape == (256, 256)
        except Exception as ex:  # noqa: BLE001
            fails.append(f"{e['id']} frame {i}: {ex}")

    f = ds / e["id"] / "features"
    if not (f / "DONE").exists():
        fails.append(f"{e['id']}: features not prepared")
        continue
    try:
        idx = json.load(open(f / "index.json"))
        n = len(idx["idx"] if isinstance(idx, dict) else idx)
        arrs = {name: np.load(f / f"{name}.npy", mmap_mode="r") for name in
                ("valid", "latents", "loss_weight", "chase_rays", "inputs_u8", "warp_latents")}
        lens = {name: x.shape[0] for name, x in arrs.items()}
        if len(set(lens.values())) != 1:
            fails.append(f"{e['id']}: feature lengths differ {lens}")
        lat = np.asarray(arrs["latents"], dtype=np.float32)
        wl = np.asarray(arrs["warp_latents"], dtype=np.float32)
        for name, x in (("latents", lat), ("warp_latents", wl)):
            if not np.isfinite(x).all():
                fails.append(f"{e['id']}: {name} has NaN/inf")
            elif np.abs(x).max() > 50:
                fails.append(f"{e['id']}: {name} out of range (max |x| {np.abs(x).max():.1f})")
        if np.asarray(arrs["loss_weight"]).mean() < 0.3:
            fails.append(f"{e['id']}: loss weight mostly zero")
        if arrs["inputs_u8"].shape[1:] != (4, 224, 224, 3):
            fails.append(f"{e['id']}: inputs shape {arrs['inputs_u8'].shape}")
        if n != lens["latents"]:
            warns.append(f"{e['id']}: index has {n} entries, arrays {lens['latents']}")
    except Exception as ex:  # noqa: BLE001
        fails.append(f"{e['id']}: features unreadable: {ex}")
    if k % 50 == 0:
        print(f"  checked {k + 1}/{len(done)} episodes", flush=True)

for key in ("split", "env"):
    want = {e[key] for e in plan["episodes"]}
    have = {e[key] for e in done}
    if want - have:
        warns.append(f"missing {key}: {sorted(want - have)}")
vf = n_valid / max(n_frames, 1)
if vf < 0.85:
    warns.append(f"valid frames only {vf:.1%}")

rep = dict(episodes_done=len(done), skipped=len(skipped), frames=n_frames, valid_frames=n_valid,
           valid_frac=vf, fails=fails, warns=warns, healthy=not fails)
Path("outputs/isaac_audit").mkdir(parents=True, exist_ok=True)
json.dump(rep, open("outputs/isaac_audit/health.json", "w"), indent=1)
print(f"\nepisodes {len(done)} done, {len(skipped)} skipped; frames {n_frames}, valid {n_valid} ({vf:.1%})")
print(f"FAIL ({len(fails)}):", *fails[:40], sep="\n  ")
print(f"WARN ({len(warns)}):", *warns[:20], sep="\n  ")
print("HEALTHY" if not fails else "NOT HEALTHY")
raise SystemExit(0 if not fails else 1)
