"""Download the parts of GrandTour missions this project needs, from Hugging Face.

Per mission (skips files that already exist; resumable):
  images/hdr_{front,left,right}.tar          the three HDR cameras (model input)
  data/hdr_*.tar, data/dlio_map_odometry.tar timestamps + robot poses
  data/anymal_state_state_estimator.tar      joint angles (to draw the robot later)
  data/.zgroup, metadata/*                   calibration / extrinsics
  splats/*/transforms.json, splats/*/splatfacto/*   Gaussian splats (teacher)
Not downloaded: LiDAR scans, other cameras, meshes, point-cloud maps.

Missions are ordered round-robin over recording days so that a partial
download is already diverse.

Usage:
    python scripts/download_missions.py --list           # show missions + sizes, download nothing
    python scripts/download_missions.py                   # all missions with HDR images + splats
    python scripts/download_missions.py --max 10 --workers 8
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from realityview.paths import DATASET_ROOT

REPO = "leggedrobotics/grand_tour_dataset"
PATTERNS = [
    "images/hdr_front.tar", "images/hdr_left.tar", "images/hdr_right.tar",
    "data/.zgroup", "data/hdr_front.tar", "data/hdr_left.tar", "data/hdr_right.tar",
    "data/dlio_map_odometry.tar", "data/anymal_state_state_estimator.tar",
    "metadata/*",
    "splats/*/transforms.json", "splats/*/splatfacto/*",
]


def usable_missions(api: HfApi) -> dict[str, int]:
    """Missions that have HDR images and splats -> bytes we would download."""
    out = {}
    for e in api.list_repo_tree(REPO, repo_type="dataset"):
        m = e.path
        if not m[:4].isdigit():
            continue
        try:
            top = {x.path.split("/")[-1] for x in api.list_repo_tree(REPO, m, repo_type="dataset")}
        except Exception:
            continue
        if not {"images", "splats", "data", "metadata"} <= top:
            continue
        imgs = {x.path.split("/")[-1]: x.size for x in api.list_repo_tree(REPO, f"{m}/images", repo_type="dataset")}
        if not all(f"hdr_{c}.tar" in imgs for c in ("front", "left", "right")):
            continue
        out[m] = sum(imgs[f"hdr_{c}.tar"] for c in ("front", "left", "right"))
    return out


def round_robin_by_day(missions: list[str]) -> list[str]:
    days = defaultdict(list)
    for m in sorted(missions):
        days[m[:10]].append(m)
    order, queues = [], [days[d] for d in sorted(days)]
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    return order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="at most N missions (0 = all)")
    ap.add_argument("--workers", type=int, default=8, help="parallel file downloads")
    ap.add_argument("--missions", nargs="*", help="explicit mission list")
    args = ap.parse_args()

    api = HfApi()
    if args.missions:
        order = args.missions
    else:
        sizes = usable_missions(api)
        order = round_robin_by_day(list(sizes))
        print(f"{len(order)} usable missions, HDR images total {sum(sizes.values()) / 1e9:.0f} GB")
        if args.list:
            for m in order:
                print(m, f"{sizes[m] / 1e9:.2f} GB")
            return
    if args.max:
        order = order[: args.max]

    for k, m in enumerate(order):
        t0 = time.time()
        print(f"[{k + 1}/{len(order)}] {m}", flush=True)
        for attempt in range(5):
            try:
                snapshot_download(
                    REPO, repo_type="dataset", local_dir=str(DATASET_ROOT),
                    allow_patterns=[f"{m}/{p}" for p in PATTERNS], max_workers=args.workers,
                )
                break
            except Exception as ex:  # network hiccups: retry, files already done are skipped
                print(f"  retry {attempt + 1}: {ex}", flush=True)
                time.sleep(30)
        (Path(DATASET_ROOT) / m / ".rrv_download_done").touch()
        print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
