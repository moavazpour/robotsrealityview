"""Top-down plots of the robot trajectory.

Left:  DLIO LiDAR-inertial odometry (dlio_map frame), coloured by time.
Right: the splat world frame: Gaussian centres of every slice (grey, subsampled)
       with each slice's training-camera path in its own colour. This is the
       area a splat-based teacher could render chase-camera targets for.

Usage:
    python scripts/plot_trajectory.py            # -> outputs/trajectory.png
    python scripts/plot_trajectory.py --no-splats  # skip loading the splats (fast)
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from realityview.grandtour import timestamps, trajectory
from realityview.paths import outputs_dir
from realityview.splats import frame_time, load_gaussians, load_transforms, slice_dirs, to_world


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-splats", action="store_true")
    ap.add_argument("--out", default=str(outputs_dir() / "trajectory.png"))
    args = ap.parse_args()

    traj = trajectory("dlio_map_odometry")
    t_cam = timestamps("hdr_front")
    t0 = t_cam[0]
    ncols = 1 if args.no_splats else 2
    fig, axes = plt.subplots(1, ncols, figsize=(8 * ncols, 7), squeeze=False)

    ax = axes[0, 0]
    sc = ax.scatter(traj.pos[:, 0], traj.pos[:, 1], c=traj.t - t0, s=2, cmap="viridis")
    ax.plot(*traj.pos[0, :2], "go", ms=8, label="start")
    ax.plot(*traj.pos[-1, :2], "rs", ms=8, label="end")
    dist = np.linalg.norm(np.diff(traj.pos, axis=0), axis=1).sum()
    ax.set_title(f"DLIO trajectory (frame '{traj.frame}')\n{dist:.0f} m in {traj.t[-1] - traj.t[0]:.0f} s")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend()
    fig.colorbar(sc, ax=ax, label="time since first HDR frame [s]")

    if not args.no_splats:
        ax = axes[0, 1]
        cmap = plt.get_cmap("tab20")
        rng = np.random.default_rng(0)
        all_p = []
        for k, d in enumerate(slice_dirs()):
            g = to_world(load_gaussians(d / "splatfacto" / "splat.ply"), d)
            sub = g.means[rng.choice(len(g), min(len(g), 40000), replace=False)]
            ax.scatter(sub[:, 0], sub[:, 1], s=0.2, c="0.6", alpha=0.3, linewidths=0)
            fr = sorted((f for f in load_transforms(d)["frames"] if "hdr_front" in f["file_path"]), key=frame_time)
            p = np.array([f["transform_matrix"] for f in fr])[:, :3, 3]
            ax.plot(p[:, 0], p[:, 1], ".", ms=2, color=cmap(k % 20), label=f"{d.name} ({len(fr)})")
            all_p.append(p)
        all_p = np.concatenate(all_p)
        lo, hi = all_p.min(0) - 25, all_p.max(0) + 25
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_title("Splat world frame: Gaussians (grey) + training camera path per slice")
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(fontsize=7, markerscale=4, loc="best")

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
