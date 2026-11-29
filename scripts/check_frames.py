"""Check camera sync and figure out which world frame the splat `transforms.json`
camera poses live in, and which body frame each odometry topic's pose refers to.

For each odometry topic and candidate body frame B, predicts the hdr_front
camera pose at every splat training-frame timestamp as
    T_world_cam = T_world_B(t) @ T_B_cam        (T_B_cam from tf.yaml)
fits one rigid transform per slice (world offset), and reports the remaining
position and rotation error. Small errors in BOTH mean the hypothesis is right.

Result on 2024-11-04-10-57-34: dlio_map_odometry is the pose of `hesai_lidar`
and reproduces the splat cameras EXACTLY (0.000 m / 0.00 deg) with
T_splatworld_dliomap = diag(1, -1, -1) (180 deg about x, no translation).
cpt7_ie_tc_odometry is the pose of `box_base` (~2.4 cm / 1.4 deg),
anymal_state_odometry the pose of `base`. tf.yaml entries are T_child_parent.

Usage:
    python scripts/check_frames.py
"""

from __future__ import annotations

import numpy as np

from realityview.grandtour import static_tf, timestamps, trajectory
from realityview.splats import frame_time, load_transforms, slice_dirs

GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])  # transforms.json is nerfstudio/OpenGL


def umeyama_rigid(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimizing |R a + t - b|."""
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    return R, mb - R @ ma


def main() -> None:
    tf, tl, tr = (timestamps(c) for c in ("hdr_front", "hdr_left", "hdr_right"))
    print(f"HDR sync: n={len(tf)},{len(tl)},{len(tr)}  max|front-left|={np.abs(tf - tl).max()*1e3:.2f} ms"
          f"  max|front-right|={np.abs(tf - tr).max()*1e3:.2f} ms")

    T_base_cam = static_tf("hdr_front")
    print("hdr_front in base: forward(z) =", T_base_cam[:3, 2].round(3), " down(y) =", T_base_cam[:3, 1].round(3),
          " pos =", T_base_cam[:3, 3].round(3))
    for c in ("hdr_left", "hdr_right"):
        print(f"{c} in base: forward(z) =", static_tf(c)[:3, 2].round(3))

    data = []
    for d in slice_dirs():
        fr = [f for f in load_transforms(d)["frames"] if "hdr_front" in f["file_path"]]
        data.append((np.array([frame_time(f) for f in fr]), np.array([f["transform_matrix"] for f in fr]) @ GL2CV))

    bodies = ("base", "box_base", "hesai_lidar")
    for topic in ("cpt7_ie_tc_odometry", "dlio_map_odometry", "anymal_state_odometry"):
        traj = trajectory(topic)
        for b in bodies:
            T_b_cam = np.linalg.inv(static_tf(b)) @ T_base_cam
            ep, er = [], []
            for t, gt in data:
                pred = traj.at(t) @ T_b_cam
                R, tt = umeyama_rigid(pred[:, :3, 3], gt[:, :3, 3])
                ep.append(np.linalg.norm(pred[:, :3, 3] @ R.T + tt - gt[:, :3, 3], axis=1).mean())
                Rp = np.einsum("ij,njk->nik", R, pred[:, :3, :3])
                cos = (np.einsum("nij,nij->n", Rp, gt[:, :3, :3]) - 1) / 2
                er.append(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())
            print(f"{topic:24s} body={b:12s} after per-slice rigid align: pos={np.mean(ep):.3f} m  rot={np.mean(er):6.2f} deg")


if __name__ == "__main__":
    main()
