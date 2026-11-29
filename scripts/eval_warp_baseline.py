"""Reference: how good is the geometric warp prior on its own (no learned model)?

Decodes the stored warp latents (TAESD encoding of the ground-plane warp) with the SD-VAE and
scores them against the teacher targets with the same metric code and masks as the model
(robot / empty-render pixels excluded). Pixels no camera sees are black in the warp and are
counted, as they would be for the model.

Usage:
    python scripts/eval_warp_baseline.py --val 2024-11-04-10-57-34 2024-11-25-14-57-08
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_dit import Metrics, decode  # noqa: E402
from train_multi import MultiData  # noqa: E402

from realityview.paths import WORK_DIR  # noqa: E402
from realityview.pretrained import load_vae  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=400, help="evenly spaced frames per mission")
    args = ap.parse_args()
    d = MultiData(args.val, 0.7089)
    vae, metrics = load_vae(), Metrics()
    out = {}
    for k, m in enumerate(args.val):
        g = np.where(d.mis_np == k)[0]
        g = g[np.linspace(0, len(g) - 1, min(args.n, len(g))).round().astype(int)]
        acc = []
        for s in range(0, len(g), 64):
            gt = torch.from_numpy(g[s:s + 64]).cuda()
            r = metrics(decode(vae, d.zw(gt), d.lat_std), d.target_imgs(g[s:s + 64]), d.w[gt])
            acc.append((r, len(gt)))
        out[m] = {key: sum(r[key] * n for r, n in acc) / len(g) for key in ("psnr", "ssim", "lpips")}
        print(m, {k_: round(v, 4) for k_, v in out[m].items()})
    p = WORK_DIR / "outputs" / "eval" / "warp_only_baseline.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
