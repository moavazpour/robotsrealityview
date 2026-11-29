"""Extract a sample of camera frames from images/<cam>.tar into extracted/<mission>/images/<cam>/.

The raw tar is only read, never modified. Prints the space needed before writing.

Usage:
    python scripts/extract_images.py                       # first 300 frames + every 25th, 3 HDR cams
    python scripts/extract_images.py --first 200 --every 0 # first 200 only
    python scripts/extract_images.py --cams hdr_front --every 10
"""

from __future__ import annotations

import argparse
import shutil

from tqdm import tqdm

from realityview.grandtour import HDR_CAMERAS
from realityview.images import reader
from realityview.paths import extracted_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cams", nargs="+", default=list(HDR_CAMERAS))
    ap.add_argument("--first", type=int, default=300, help="extract frames [0, first)")
    ap.add_argument("--every", type=int, default=25, help="also every Nth frame of the whole mission (0 = off)")
    ap.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args()

    plan = {}
    for cam in args.cams:
        r = reader(cam)
        idx = r._index()
        sel = set(range(min(args.first, len(idx))))
        if args.every:
            sel |= set(range(0, len(idx), args.every))
        plan[cam] = sorted(sel)
    need = sum(reader(c)._index()[i].size for c, s in plan.items() for i in s)
    free = shutil.disk_usage(extracted_dir().parent if extracted_dir().parent.exists() else "/").free
    print(f"Will extract {sum(map(len, plan.values()))} frames, {need / 1e9:.2f} GB (free: {free / 1e9:.0f} GB)")
    if not args.yes and input("continue? [y/N] ").lower() != "y":
        return

    for cam, sel in plan.items():
        out = extracted_dir() / "images" / cam
        out.mkdir(parents=True, exist_ok=True)
        r = reader(cam)
        for i in tqdm(sel, desc=cam):
            p = out / f"{i:06d}.jpeg"
            if not p.exists():
                p.write_bytes(r.read_bytes(i))
        print(cam, "->", out)


if __name__ == "__main__":
    main()
