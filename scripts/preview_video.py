"""Side-by-side MP4 of the three HDR cameras (left | front | right).

Usage:
    python scripts/preview_video.py                       # first 30 s -> outputs/hdr_preview.mp4
    python scripts/preview_video.py --start 120 --seconds 30 --width 640
"""

from __future__ import annotations

import argparse

import cv2
import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from realityview.grandtour import timestamps
from realityview.images import reader
from realityview.paths import outputs_dir

ORDER = ("hdr_left", "hdr_front", "hdr_right")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=float, default=0.0, help="start time in s from mission start")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=640, help="tile width (total = 3x)")
    ap.add_argument("--out", default=str(outputs_dir() / "hdr_preview.mp4"))
    args = ap.parse_args()

    ts = timestamps("hdr_front")
    rel = ts - ts[0]
    sel = np.where((rel >= args.start) & (rel < args.start + args.seconds))[0]
    fps = 1.0 / np.median(np.diff(ts))
    h = int(args.width * 1280 / 1920) // 2 * 2
    w = imageio.get_writer(args.out, fps=round(fps), codec="libx264", quality=7, macro_block_size=8)
    for i in tqdm(sel):
        tiles = [cv2.resize(reader(c).read(int(i)), (args.width, h), interpolation=cv2.INTER_AREA) for c in ORDER]
        frame = np.concatenate(tiles, 1)
        cv2.putText(frame, f"t={rel[i]:6.1f}s  #{i}", (args.width + 10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        w.append_data(frame)
    w.close()
    print(f"wrote {args.out}: {len(sel)} frames @ {fps:.1f} fps")


if __name__ == "__main__":
    main()
