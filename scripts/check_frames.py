"""Figure out which world frame the splat `transforms.json` camera poses live in,
and which body frame each odometry topic's pose refers to.

For each candidate trajectory topic and candidate body frame B, predicts the
hdr_front camera pose at each splat training-frame timestamp as
    T_world_cam = T_world_B(t) @ T_B_base @ T_base_cam @ OPENCV_TO_OPENGL
and compares it to transform_matrix (after one best-fit rigid alignment per slice).
A near-zero residual means the hypothesis is right.

Usage:
    python scripts/check_frames.py
"""

from __future__ import annotations

import numpy as np

from realityview.grandtour import static_tf, trajectory, timestamps
from realityview.splats import frame_time, load_transforms, slice_dirs

CV2GL = np.diag([1.0, -1.0, -1.0, 1.0])


def umeyama_rigid(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimizing |R a + t - b|."""
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    return R, mb - R @ ma


def main() -> None:
    T_base_cam = static_tf("hdr_front")
    bodies = {"base": np.eye(4), "hesai_lidar": static_tf("hesai_lidar"), "cpt7_imu": static_tf("cpt7_imu")}

    # sync check of the three HDR cameras
    tf, tl, tr = (timestamps(c) for c in ("hdr_front", "hdr_left", "hdr_right"))
    print(f"HDR sync: n={len(tf)},{len(tl)},{len(tr)}  max|front-left|={np.abs(tf - tl).max()*1e3:.2f} ms"
          f"  max|front-right|={np.abs(tf - tr).max()*1e3:.2f} ms")

    for topic in ("dlio_map_odometry", "anymal_state_odometry", "cpt7_ie_tc_odometry"):
        traj = trajectory(topic)
        for bname, T_base_B in bodies.items():
            T_B_base = np.linalg.inv(T_base_B)
            res_abs, res_aligned = [], []
            for d in slice_dirs():
                fr = [f for f in load_transforms(d)["frames"] if "hdr_front" in f["file_path"]]
                t = np.array([frame_time(f) for f in fr])
                gt = np.array([f["transform_matrix"] for f in fr])[:, :3, 3]
                pred = (traj.at(t) @ T_B_base @ T_base_cam @ CV2GL)[:, :3, 3]
                res_abs.append(np.linalg.norm(pred - gt, axis=1).mean())
                R, tt = umeyama_rigid(pred, gt)
                res_aligned.append(np.linalg.norm(pred @ R.T + tt - gt, axis=1).mean())
            print(f"{topic:24s} body={bname:12s} mean pos err: raw={np.mean(res_abs):8.3f} m"
                  f"  after per-slice rigid align={np.mean(res_aligned):.3f} m")


if __name__ == "__main__":
    main()
