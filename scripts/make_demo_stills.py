"""Stack single frames from the deep-eval comparison videos into one figure for the README.

Usage: python scripts/make_demo_stills.py --out docs/assets/isaac_demo_frames.jpg \
           ep0096_full_warehouse_jackal:12 ep0079_warehouse_shelves_iwhub:8 ep0029_office_jackal:15
(episode:second). Reads outputs/deep_eval/<run>/videos/<episode>_compare.mp4.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("items", nargs="+")
ap.add_argument("--run", default="isaac_c5")
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=1280)
a = ap.parse_args()
vid_dir = Path("outputs/deep_eval") / a.run / "videos"
rows = []
for it in a.items:
    ep, sec = it.rsplit(":", 1)
    r = imageio.get_reader(vid_dir / f"{ep}_compare.mp4")
    fr = r.get_data(int(float(sec) * 10))
    r.close()
    split = "unseen environment" if "office" in ep else "seen environment, new trajectory"
    bar = np.full((28, fr.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"{ep}  ({split})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    rows.append(np.concatenate([bar, fr], 0))
img = np.concatenate(rows, 0)
if img.shape[1] != a.width:
    img = cv2.resize(img, (a.width, int(img.shape[0] * a.width / img.shape[1])), interpolation=cv2.INTER_AREA)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(a.out, img.shape)
