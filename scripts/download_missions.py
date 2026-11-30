"""Download the parts of GrandTour missions this project needs, from Hugging Face.

Per mission (files whose size already matches are skipped; partial files resume):
  images/hdr_{front,left,right}.tar          the three HDR cameras (model input)
  data/hdr_*.tar, data/dlio_map_odometry.tar timestamps + robot poses
  data/anymal_state_state_estimator.tar      joint angles (to draw the robot later)
  data/.zgroup, metadata/*                   calibration / extrinsics
  splats/*/transforms.json, splats/*/splatfacto/*   Gaussian splats (teacher)
Not downloaded: LiDAR scans, other cameras, meshes, point-cloud maps.

Files are fetched with parallel `curl` processes (resumable, retried), which proved
more robust over the server's Wi-Fi than huggingface_hub's downloader.
Missions are ordered round-robin over recording days so a partial download is
already diverse. A `.rrv_download_done` marker is written per finished mission.

Usage:
    python scripts/download_missions.py --list            # missions + sizes, download nothing
    python scripts/download_missions.py                    # all usable missions
    python scripts/download_missions.py --max 10 --workers 6
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi

from realityview.paths import DATASET_ROOT

REPO = "leggedrobotics/grand_tour_dataset"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
PATTERNS = [
    "images/hdr_front.tar", "images/hdr_left.tar", "images/hdr_right.tar",
    "data/.zgroup", "data/hdr_front.tar", "data/hdr_left.tar", "data/hdr_right.tar",
    "data/dlio_map_odometry.tar", "data/anymal_state_state_estimator.tar",
    "metadata/*",
    "splats/*/transforms.json", "splats/*/splatfacto/*",
]


ALPHASENSE = ["images/alphasense_*.tar", "data/alphasense_*.tar"]   # 5 extra colour cameras


def mission_files(api: HfApi, m: str, patterns: list[str] | None = None) -> list[tuple[str, int]]:
    out = []
    for e in api.list_repo_tree(REPO, m, repo_type="dataset", recursive=True):
        if not hasattr(e, "size"):
            continue  # directory
        rel = e.path[len(m) + 1:]
        if any(fnmatch.fnmatch(rel, p) for p in (patterns or PATTERNS)):
            out.append((e.path, e.size))
    return out


def usable_missions(api: HfApi) -> dict[str, int]:
    """Missions with HDR images and splats -> bytes of HDR images."""
    out = {}
    for e in api.list_repo_tree(REPO, repo_type="dataset"):
        m = e.path
        if not m[:4].isdigit():
            continue
        try:
            top = {x.path.split("/")[-1] for x in api.list_repo_tree(REPO, m, repo_type="dataset")}
            if not {"images", "splats", "data", "metadata"} <= top:
                continue
            imgs = {x.path.split("/")[-1]: x.size for x in
                    api.list_repo_tree(REPO, f"{m}/images", repo_type="dataset")}
        except Exception:
            continue
        if all(f"hdr_{c}.tar" in imgs for c in ("front", "left", "right")):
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


def fetch(path: str, size: int) -> str:
    dst = Path(DATASET_ROOT) / path
    if dst.exists() and dst.stat().st_size == size:
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    for attempt in range(8):
        subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30",
                        "-C", "-", "-o", str(part), f"{BASE}/{path}"], check=False)
        if part.exists() and part.stat().st_size == size:
            part.rename(dst)
            return "ok"
        if part.exists() and part.stat().st_size > size:  # corrupt partial: start over
            part.unlink()
        time.sleep(10 * (attempt + 1))
    return "FAILED"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="at most N missions (0 = all)")
    ap.add_argument("--workers", type=int, default=6, help="parallel curl downloads")
    ap.add_argument("--missions", nargs="*", help="explicit mission list")
    ap.add_argument("--alphasense-only", action="store_true",
                    help="only the 5 Alphasense cameras (for missions downloaded before they were added)")
    args = ap.parse_args()
    pats = ALPHASENSE if args.alphasense_only else PATTERNS + ALPHASENSE
    marker = ".rrv_alphasense_done" if args.alphasense_only else ".rrv_download_done"

    api = HfApi()
    if args.missions:
        order = args.missions
    else:
        sizes = usable_missions(api)
        order = round_robin_by_day(list(sizes))
        print(f"{len(order)} usable missions, HDR images total {sum(sizes.values()) / 1e9:.0f} GB", flush=True)
        if args.list:
            for m in order:
                print(m, f"{sizes[m] / 1e9:.2f} GB")
            return
    if args.max:
        order = order[: args.max]

    for k, m in enumerate(order):
        t0 = time.time()
        files = mission_files(api, m, pats)
        total = sum(s for _, s in files)
        print(f"[{k + 1}/{len(order)}] {m}: {len(files)} files, {total / 1e9:.2f} GB", flush=True)
        # big files first so parallel streams stay busy
        files.sort(key=lambda x: -x[1])
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(lambda f: fetch(*f), files))
        failed = [f for f, r in zip(files, res) if r == "FAILED"]
        dt = time.time() - t0
        print(f"  done in {dt / 60:.1f} min ({total / max(dt, 1) / 1e6:.1f} MB/s incl. skipped), "
              f"failed: {len(failed)}", flush=True)
        if not failed:
            (Path(DATASET_ROOT) / m / marker).touch()


if __name__ == "__main__":
    main()
