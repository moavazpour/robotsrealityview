"""Live download progress for the GrandTour missions (progress bar, speed, GB done / total, ETA).

The first run fetches the expected file list + sizes of the selected missions from
Hugging Face and caches it in logs/download_manifest.json; after that it only reads
the local disk (finished files + *.part files). Ctrl+C to quit.

Usage (on the server):
    python scripts/download_status.py            # first 12 missions, refresh every 2 s
    python scripts/download_status.py --max 12 --interval 5
    python scripts/download_status.py --missions-file logs/download_batch2.txt   # explicit list
From Windows:
    ssh -t mo_avazpour@192.168.100.2 "~/RobotsRealityView/.venv/bin/python ~/RobotsRealityView/scripts/download_status.py"
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realityview.paths import DATASET_ROOT, WORK_DIR  # noqa: E402

MANIFEST = WORK_DIR / "logs" / "download_manifest.json"


def manifest_for(missions: list[str], alphasense_only: bool = False) -> dict[str, list[tuple[str, int]]]:
    """File lists for an explicit mission list (cached per mission in a manifest file)."""
    path = MANIFEST.with_name("download_manifest_alphasense.json") if alphasense_only else MANIFEST
    man = json.load(open(path)) if path.exists() else {}
    missing = [m for m in missions if m not in man]
    if missing:
        print(f"fetching file lists of {len(missing)} missions from Hugging Face ...", flush=True)
        from huggingface_hub import HfApi

        from download_missions import ALPHASENSE, PATTERNS, mission_files

        api = HfApi()
        for m in missing:
            man[m] = mission_files(api, m, ALPHASENSE if alphasense_only else PATTERNS + ALPHASENSE)
        path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(man, open(path, "w"))
    return {m: man[m] for m in missions}


def manifest(n: int) -> dict[str, list[tuple[str, int]]]:
    if MANIFEST.exists():
        man = json.load(open(MANIFEST))
        if len(man) >= n:
            return dict(list(man.items())[:n])
    print("building file list from Hugging Face (once, ~1 min) ...", flush=True)
    from huggingface_hub import HfApi

    from download_missions import mission_files, round_robin_by_day, usable_missions

    api = HfApi()
    order = round_robin_by_day(list(usable_missions(api)))[:n]
    man = {m: mission_files(api, m) for m in order}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    json.dump(man, open(MANIFEST, "w"))
    return man


def on_disk(path: str, size: int) -> int:
    p = Path(DATASET_ROOT) / path
    if p.exists():
        return min(p.stat().st_size, size)
    part = p.with_name(p.name + ".part")
    return min(part.stat().st_size, size) if part.exists() else 0


def bar(frac: float, width: int = 40) -> str:
    full = int(frac * width)
    return "█" * full + "░" * (width - full)


def fmt_t(s: float) -> str:
    if s == float("inf") or s != s:
        return "--:--:--"
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=12)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--missions-file", help="text file with one mission per line (overrides --max)")
    ap.add_argument("--alphasense-only", action="store_true", help="track only the Alphasense camera files")
    args = ap.parse_args()
    if args.missions_file:
        man = manifest_for([l.strip() for l in open(args.missions_file) if l.strip()], args.alphasense_only)
    else:
        man = manifest(args.max)
    total = sum(s for files in man.values() for _, s in files)
    hist: list[tuple[float, int]] = []
    try:
        while True:
            per = {m: (sum(on_disk(p, s) for p, s in files), sum(s for _, s in files)) for m, files in man.items()}
            done = sum(d for d, _ in per.values())
            now = time.time()
            hist = [h for h in hist if now - h[0] <= 60] + [(now, done)]  # speed over the last minute
            dt = hist[-1][0] - hist[0][0]
            speed = (hist[-1][1] - hist[0][1]) / dt if dt > 0 else 0.0
            eta = (total - done) / speed if speed > 0 else float("inf")
            lines = [
                f"GrandTour download  ({len(man)} missions)   {time.strftime('%H:%M:%S')}",
                "",
                f"  {bar(done / total)}  {done / total:6.1%}",
                f"  {done / 1e9:7.2f} / {total / 1e9:.2f} GB    speed {speed / 1e6:5.2f} MB/s"
                f"    ETA {fmt_t(eta)}",
                f"  disk free {shutil.disk_usage(DATASET_ROOT).free / 1e9:.0f} GB",
                "",
            ]
            for m, (d, t) in per.items():
                state = "done" if d >= t else ("downloading" if d > 0 else "waiting")
                qa = WORK_DIR / "datasets" / "chase_v0" / m / "qa.json"
                q = json.load(open(qa))["status"] if qa.exists() else ""
                lines.append(f"  {m}  {bar(d / t, 20)} {d / 1e9:5.2f}/{t / 1e9:5.2f} GB  {state:11s} {q}")
            lines.append("\n  Ctrl+C to quit")
            sys.stdout.write("\033[2J\033[H" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", str(WORK_DIR / ".hf-cache"))
    main()
