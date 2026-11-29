"""Make a temporally separated train/val split for one mission and verify it.

Rule: validation = ONE contiguous time window (~--val-frac of the mission);
frames within --gap seconds of that window are excluded from both sets, so no
train frame is closer than `gap` seconds to any val frame. Among all candidate
windows, pick the one whose places were least visited during train (the robot
revisits places, which is spatial leakage that a time gap cannot prevent).

Checks written to split.json:
  min_time_gap_s         min |t_val - t_train| (must be >= gap)
  spatial_overlap_frac   fraction of val frames with a train frame within
                         `--overlap-m` metres AND +-45 deg heading (near-identical
                         chase view). Reported, not hidden.

Later, with several missions, whole missions are held out instead.

Usage:
    python scripts/make_split.py
    python scripts/make_split.py --val-frac 0.2 --gap 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from realityview.paths import MISSION, WORK_DIR


def overlap(val_idx, train_idx, pos, yaw, radius):
    if len(train_idx) == 0 or len(val_idx) == 0:
        return 0.0
    d = np.linalg.norm(pos[val_idx][:, None, :2] - pos[train_idx][None, :, :2], axis=2)
    dyaw = np.abs(np.angle(np.exp(1j * (yaw[val_idx][:, None] - yaw[train_idx][None]))))
    return float(((d < radius) & (dyaw < np.pi / 4)).any(1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(WORK_DIR / "datasets" / "chase_v0" / MISSION))
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--gap", type=float, default=10.0, help="seconds excluded on each side of val")
    ap.add_argument("--overlap-m", type=float, default=2.0)
    args = ap.parse_args()

    root = Path(args.dataset)
    meta = [json.loads(l) for l in open(root / "meta.jsonl")]
    idx = np.array([m["idx"] for m in meta])
    t = np.array([m["t_rel"] for m in meta])
    Tb = np.array([m["T_splat_base"] for m in meta])
    pos, yaw = Tb[:, :3, 3], np.arctan2(Tb[:, 1, 0], Tb[:, 0, 0])
    n, n_val = len(t), int(round(args.val_frac * len(t)))

    best = None
    for start in range(0, n - n_val + 1, 10):  # candidate windows every 1 s
        v = np.arange(start, start + n_val)
        t0, t1 = t[v[0]], t[v[-1]]
        tr = np.where((t < t0 - args.gap) | (t > t1 + args.gap))[0]
        o = overlap(v[::5], tr[::5], pos, yaw, args.overlap_m)  # subsampled for speed
        if best is None or o < best[0]:
            best = (o, start)
    start = best[1]
    v = np.arange(start, start + n_val)
    t0, t1 = t[v[0]], t[v[-1]]
    tr = np.where((t < t0 - args.gap) | (t > t1 + args.gap))[0]
    ex = np.setdiff1d(np.arange(n), np.concatenate([v, tr]))

    min_gap = float(np.abs(t[v][:, None] - t[tr][None]).min())
    assert min_gap >= args.gap - 1e-6, min_gap
    assert not set(v) & set(tr)
    checks = dict(
        min_time_gap_s=round(min_gap, 3),
        spatial_overlap_frac=round(overlap(v, tr, pos, yaw, args.overlap_m), 4),
        overlap_radius_m=args.overlap_m,
        val_window_s=[round(float(t0), 2), round(float(t1), 2)],
    )
    out = dict(mission=meta[0].get("mission", MISSION), rule="contiguous val window + time gap",
               gap_s=args.gap, train=idx[tr].tolist(), val=idx[v].tolist(), excluded=idx[ex].tolist(),
               checks=checks)
    with open(root / "split.json", "w") as f:
        json.dump(out, f)
    print(f"train {len(tr)}  val {len(v)}  excluded {len(ex)}  checks {checks}")


if __name__ == "__main__":
    main()
