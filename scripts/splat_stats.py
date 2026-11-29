"""Report stats for every splat slice of the mission.

Per slice: Gaussian count, bounding box (1-99 % quantiles), opacity stats,
training cameras used, time range covered, and which coordinate frame the
splat is stored in (world vs. nerfstudio-normalized), by comparing the splat
extent to the training camera positions.

Usage:
    python scripts/splat_stats.py              # all slices
    python scripts/splat_stats.py --slice 895d56fe
    (writes outputs/splat_slices.json by default)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from realityview.paths import outputs_dir
from realityview.splats import frame_time, load_gaussians, load_transforms, slice_dirs, to_world


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", help="only this slice id")
    ap.add_argument("--json", default=str(outputs_dir() / "splat_slices.json"), help="summary json path")
    args = ap.parse_args()

    out = []
    for d in slice_dirs():
        if args.slice and d.name != args.slice:
            continue
        tr = load_transforms(d)
        frames = tr["frames"]
        cams = Counter(f["file_path"].split("/")[-1].rsplit("_", 1)[0] for f in frames)
        t = np.array([frame_time(f) for f in frames])
        cpos = np.array([np.array(f["transform_matrix"])[:3, 3] for f in frames])
        g = to_world(load_gaussians(d / "splatfacto" / "splat.ply"), d)
        lo, hi = np.quantile(g.means, [0.01, 0.99], axis=0)
        op = sigmoid(g.opacities)
        scale = np.exp(g.scales).max(1)
        # sanity check that the world transform is right: Gaussians should sit around the cameras
        inside = np.all((g.means >= cpos.min(0) - 20) & (g.means <= cpos.max(0) + 20), axis=1).mean()
        rec = dict(
            slice=d.name,
            n_gaussians=len(g),
            sh_rest_coeffs=g.sh_rest.shape[1],
            bbox_world_q01=lo.round(2).tolist(),
            bbox_world_q99=hi.round(2).tolist(),
            extent_m=(hi - lo).round(1).tolist(),
            opacity_mean=float(op.mean()),
            frac_opacity_gt_0p5=float((op > 0.5).mean()),
            scale_median_m=float(np.median(scale)),
            n_train_frames=len(frames),
            cameras=dict(cams),
            t_start=float(t.min()),
            t_end=float(t.max()),
            duration_s=float(t.max() - t.min()),
            cam_pos_min=cpos.min(0).round(2).tolist(),
            cam_pos_max=cpos.max(0).round(2).tolist(),
            frac_gaussians_near_cameras=float(inside),
            intrinsics_sample={k: frames[0][k] for k in ("fl_x", "fl_y", "cx", "cy", "w", "h")},
        )
        out.append(rec)
        print(json.dumps(rec))

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
