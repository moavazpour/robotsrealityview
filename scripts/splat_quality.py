"""How trustworthy is the splat teacher, frame by frame? (to drop bad training targets)

The chase-view targets are splat renders. Where the splat is wrong (floaters, holes, blur) or the
world changed (a van that was not there when the splat was trained), the target lies. We can check
the splat against reality: for every sampled frame, render the splat from the pose of each REAL
camera on the robot (3 HDR + 5 Alphasense) and compare with the photo that camera took at that
moment. Both are compared as 256x256 pinhole views (90 deg FoV, centre of each camera):

  - real photo undistorted (equidistant fisheye or radtan, from the camera_info)
  - colours normalised per channel (mean/std inside the mask): the Alphasense cameras have a
    different exposure / white balance than the HDR cameras the splat was trained on
  - mask = splat alpha > 0.5, valid undistortion, minus the robot's own body (pixels that stay
    constant in the camera while the robot moves: per camera, low temporal std over the mission)
  - score = LPIPS (alex) per camera; frame score = median over the cameras with enough mask

Plus, from the dataset: the chase target's alpha (holes) for that frame.

Writes outputs/splat_quality/<mission>.jsonl (one line per sampled frame) and <mission>_sheet.jpg
(best / median / worst frames: chase target | real | splat for the 2 worst cameras).

Usage:
    RRV_MISSION=<mission> python scripts/splat_quality.py --every 5
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from collections import defaultdict

import cv2
import lpips
import numpy as np
import torch

from realityview.grandtour import camera_info, timestamps
from realityview.images import ImageReader
from realityview.paths import MISSION, WORK_DIR, extracted_dir, raw_mission_dir
from realityview.render import SplatRenderer
from realityview.splats import slice_dirs

CAMS = ("hdr_front", "hdr_left", "hdr_right", "alphasense_front_center", "alphasense_front_left",
        "alphasense_front_right", "alphasense_left", "alphasense_right")
RES = 256
K_PIN = np.array([[RES / 2, 0, RES / 2], [0, RES / 2, RES / 2], [0, 0, 1.0]])   # 90 deg FoV


def ensure_extracted(cam: str) -> None:
    dst = extracted_dir() / "data"
    if not (dst / cam).exists():
        with tarfile.open(raw_mission_dir() / "data" / f"{cam}.tar") as t:
            t.extractall(dst)
    if not (dst / ".zgroup").exists():
        shutil.copy(raw_mission_dir() / "data" / ".zgroup", dst / ".zgroup")


def undistort_maps(cam: str):
    ci = camera_info(cam)
    if ci.model == "equidistant":
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(ci.K, ci.D[:4], np.eye(3), K_PIN, (RES, RES), cv2.CV_32FC1)
    else:
        m1, m2 = cv2.initUndistortRectifyMap(ci.K, ci.D, None, K_PIN, (RES, RES), cv2.CV_32FC1)
    valid = (m1 > 1) & (m1 < ci.width - 2) & (m2 > 1) & (m2 < ci.height - 2)
    return m1, m2, valid, ci.T_base_cam


def norm_colors(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    v = x[m]
    return np.clip((x - v.mean(0)) / (v.std(0) + 1e-3) * 0.2 + 0.5, 0, 1)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=5, help="use every N-th dataset frame (10 fps -> 2 Hz)")
    ap.add_argument("--min-mask", type=float, default=0.25, help="min fraction of compared pixels per camera")
    args = ap.parse_args()
    root = WORK_DIR / "datasets" / "chase_v0" / MISSION
    meta = [json.loads(l) for l in open(root / "meta.jsonl")][::args.every]
    cams = [c for c in CAMS if (raw_mission_dir() / "images" / f"{c}.tar").exists()
            and (raw_mission_dir() / "data" / f"{c}.tar").exists()]
    print("cameras:", cams, flush=True)
    for c in cams:
        ensure_extracted(c)
    ts = {c: timestamps(c) for c in cams}
    rd = {c: ImageReader(c) for c in cams}
    und = {c: undistort_maps(c) for c in cams}
    lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()

    def photo(c, t):
        j = int(np.argmin(np.abs(ts[c] - t)))
        if abs(ts[c][j] - t) > 0.05:
            return None
        m1, m2, _, _ = und[c]
        return cv2.remap(rd[c].read(j), m1, m2, cv2.INTER_AREA).astype(np.float32) / 255

    # robot body: pixels that barely change over the mission in a camera (the robot moves, the world does not)
    body = {}
    probe = meta[:: max(1, len(meta) // 60)]
    for c in cams:
        st = [p for p in (photo(c, r["t"]) for r in probe) if p is not None]
        g = np.stack([cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in st])
        body[c] = cv2.dilate((g.std(0) < 0.04).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    by_slice = defaultdict(list)
    for r in meta:
        by_slice[r["slice"]].append(r)
    out, keep_imgs = [], {}
    for name, rows in by_slice.items():
        rend = SplatRenderer(next(d for d in slice_dirs() if d.name == name))
        for r in rows:
            Tb = np.array(r["T_splat_base"])
            per, ims = {}, {}
            for c in cams:
                real = photo(c, r["t"])
                if real is None:
                    continue
                rgb, _, alpha = rend.render(Tb @ und[c][3], K_PIN, RES, RES, with_depth=True)
                m = (alpha > 0.5) & und[c][2] & ~body[c]
                if m.mean() < args.min_mask:
                    continue
                a, b = norm_colors(real, m), norm_colors(rgb, m)
                b = np.where(m[..., None], b, a)                 # masked pixels do not count
                ta = torch.from_numpy(a).permute(2, 0, 1)[None].cuda() * 2 - 1
                tb = torch.from_numpy(b).permute(2, 0, 1)[None].cuda() * 2 - 1
                per[c] = round(float(lp(ta, tb)), 4)
                ims[c] = (real, rgb)
            score = float(np.median(list(per.values()))) if per else None
            out.append(dict(idx=r["idx"], t_rel=r["t_rel"], slice=name, chase_alpha=r["alpha_mean"],
                            slice_dist_m=r["slice_dist_m"], score=score, n_cams=len(per), per_cam=per))
            if score is not None:
                worst = sorted(per, key=per.get, reverse=True)[:2]
                keep_imgs[r["idx"]] = [ims[c] for c in worst]
        del rend
        torch.cuda.empty_cache()

    od = WORK_DIR / "outputs" / "splat_quality"
    od.mkdir(parents=True, exist_ok=True)
    with open(od / f"{MISSION}.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    scored = sorted([o for o in out if o["score"] is not None], key=lambda o: o["score"])
    s = np.array([o["score"] for o in scored])
    print(f"{MISSION}: {len(scored)}/{len(out)} frames scored, LPIPS median {np.median(s):.3f} "
          f"q10 {np.quantile(s, .1):.3f} q90 {np.quantile(s, .9):.3f}")
    n = len(scored)
    pick = scored[:4] + scored[n // 2 - 2:n // 2 + 2] + scored[-4:]
    rows = []
    for o in pick:
        tg = cv2.cvtColor(cv2.imread(str(root / "target/rgb" / f"{o['idx']:06d}.png")), cv2.COLOR_BGR2RGB)
        tiles = [tg] + [(x * 255).astype(np.uint8) for pair in keep_imgs[o["idx"]] for x in pair]
        while len(tiles) < 5:
            tiles.append(np.zeros_like(tg))
        row = np.concatenate(tiles, 1)
        cv2.putText(row, f"{o['score']:.3f}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        rows.append(row)
    cv2.imwrite(str(od / f"{MISSION}_sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
