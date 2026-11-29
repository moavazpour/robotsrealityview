"""Pack a mission's three input images per frame into one uint8 array at DINOv2 resolution.

features/inputs_u8.npy   (N, 3, 210, 308, 3) uint8 RGB, cameras left/front/right,
                         frame order = features/index.json "idx"

Training reads random frames straight from this memmap (no JPEG decoding in the
loop) and runs DINOv2 online on the GPU, so the 0.74 MB/frame of DINOv2 tokens
never has to be stored. ~0.58 MB/frame. Packing runs on all CPU cores.

Usage:
    python scripts/pack_inputs.py --dataset datasets/chase_v0/<mission>
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from realityview.paths import MISSION, WORK_DIR
from realityview.pretrained import DINO_INPUT_HW

CAMS = ("hdr_left", "hdr_front", "hdr_right")
H, W = DINO_INPUT_HW


def _pack(args):
    path, root, start, idxs = args
    arr = np.load(path, mmap_mode="r+")
    for k, i in enumerate(idxs):
        for c, cam in enumerate(CAMS):
            im = cv2.imread(str(Path(root) / "inputs" / cam / f"{i:06d}.jpg"))
            arr[start + k, c] = cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA),
                                             cv2.COLOR_BGR2RGB)
    arr.flush()
    return len(idxs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(WORK_DIR / "datasets" / "chase_v0" / MISSION))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    root = Path(args.dataset)
    idx = json.load(open(root / "features" / "index.json"))["idx"]
    path = root / "features" / "inputs_u8.npy"
    np.lib.format.open_memmap(path, "w+", np.uint8, (len(idx), 3, H, W, 3)).flush()
    chunk = 64
    jobs = [(str(path), str(root), s, idx[s:s + chunk]) for s in range(0, len(idx), chunk)]
    with ProcessPoolExecutor(args.workers) as ex:
        for _ in tqdm(ex.map(_pack, jobs), total=len(jobs), desc="pack"):
            pass
    print("wrote", path, (len(idx), 3, H, W, 3))


if __name__ == "__main__":
    main()
