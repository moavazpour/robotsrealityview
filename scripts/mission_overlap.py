"""Which missions were recorded in the same places? (to pick leakage-free validation missions)

Downloads data/navsatfix_cpt7_ie_tc.tar (GNSS/INS lat/lon, ~13 MB) per mission if missing, then
reports for every pair of missions the fraction of mission A's track that lies within --radius
metres of mission B's track. Indoor missions have poor GNSS (reported as such).

Usage:
    python scripts/mission_overlap.py                      # all missions with a dataset
    python scripts/mission_overlap.py --radius 30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import zarr

from realityview.paths import DATASET_ROOT, WORK_DIR

BASE = "https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/main"
TOPIC = "navsatfix_cpt7_ie_tc"


def track(m: str) -> np.ndarray:
    tar = DATASET_ROOT / m / "data" / f"{TOPIC}.tar"
    out = WORK_DIR / "extracted" / m / "data"
    if not (out / TOPIC).exists():
        if not tar.exists():
            r = subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(tar), f"{BASE}/{m}/data/{TOPIC}.tar"])
            if r.returncode != 0 or not tar.exists() or tar.stat().st_size == 0:  # not every mission has it
                tar.unlink(missing_ok=True)
                print(f"  {m}: no {TOPIC} on Hugging Face")
                return np.zeros((0, 2))
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(out)
    g = zarr.open_group(str(out / TOPIC), mode="r")
    ll = np.stack([g["lat"][:], g["long"][:]], 1)[::50]  # 4 Hz is plenty
    return ll[np.isfinite(ll).all(1) & (np.abs(ll).sum(1) > 0)]


def to_xy(ll: np.ndarray, ref: np.ndarray) -> np.ndarray:
    r = 6371000.0
    return np.stack([np.radians(ll[:, 1] - ref[1]) * r * np.cos(np.radians(ref[0])),
                     np.radians(ll[:, 0] - ref[0]) * r], 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radius", type=float, default=30.0)
    args = ap.parse_args()
    missions = sorted(p.parent.name for p in (WORK_DIR / "datasets" / "chase_v0").glob("*/meta.jsonl"))
    missions += sorted(p.parent.name for p in DATASET_ROOT.glob("*/.rrv_download_done")
                       if p.parent.name not in missions)
    tr = {m: track(m) for m in missions}
    ref = np.concatenate(list(tr.values())).mean(0)
    xy = {m: to_xy(v, ref) for m, v in tr.items()}
    res = {}
    print(f"{'mission':22s} {'centre (km E, km N)':>20s}  overlap > 0 with (fraction of this track within {args.radius:.0f} m)")
    for a in missions:
        c = xy[a].mean(0) / 1000
        ov = {}
        for b in missions:
            if a == b or len(xy[a]) == 0 or len(xy[b]) == 0:
                continue
            d = np.linalg.norm(xy[a][:, None] - xy[b][None, ::4], axis=2).min(1)
            f = float((d < args.radius).mean())
            if f > 0:
                ov[b] = round(f, 3)
        res[a] = dict(centre_km=c.round(2).tolist(), n_fix=len(xy[a]), overlap=ov)
        print(f"{a:22s} {c[0]:9.2f} {c[1]:9.2f}   {ov}")
    out = WORK_DIR / "outputs" / "mission_overlap.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
