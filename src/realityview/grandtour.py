"""Loaders for the ROS-free (Hugging Face) GrandTour mission format.

Layout of one mission (see docs/00-data-exploration.md):
    data/<topic>.tar        zarr v2 group per topic (timestamps, poses, IMU, ...)
    images/<camera>.tar     the actual image files for that camera
    metadata/<topic>.yaml   frame id, static extrinsic (tf) and camera_info
    splats/<slice>/         nerfstudio splatfacto Gaussian splat + mesh per slice

All timestamps are UNIX seconds (float64).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
import zarr
from scipy.spatial.transform import Rotation, Slerp

from .paths import extracted_dir, raw_mission_dir

HDR_CAMERAS = ("hdr_front", "hdr_left", "hdr_right")


# ---------------------------------------------------------------- zarr topics
@lru_cache(maxsize=None)
def _root(mission_extracted: str) -> zarr.Group:
    return zarr.open_group(str(Path(mission_extracted) / "data"), mode="r")


def topic(name: str) -> zarr.Group:
    """Open one zarr topic group, e.g. topic('dlio_map_odometry')."""
    return _root(str(extracted_dir()))[name]


def timestamps(name: str) -> np.ndarray:
    return topic(name)["timestamp"][:]


# ---------------------------------------------------------------- metadata
def metadata(name: str) -> dict:
    with open(raw_mission_dir() / "metadata" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def _tf_to_mat(tf: dict) -> np.ndarray:
    q, t = tf["rotation"], tf["translation"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return T


def static_tf(child: str, root: str = "base") -> np.ndarray:
    """4x4 transform T_root_child (maps child coords -> `root` coords), chaining via tf.yaml.

    IMPORTANT: verified against the splat camera poses (scripts/check_frames.py),
    each tf.yaml entry (base_frame_id=P, child_frame_id=C) is T_C_P, i.e.
    p_child = T @ p_parent -- the INVERSE of the usual ROS reading. With this,
    hdr_front looks along base +x with image-down = base -z, as expected.
    """
    tfs = metadata("tf")
    T = np.eye(4)
    frame = child
    while frame != root:
        entry = tfs[frame]
        T = np.linalg.inv(_tf_to_mat(entry)) @ T
        frame = entry["base_frame_id"]
    return T


@dataclass
class CameraInfo:
    name: str
    width: int
    height: int
    K: np.ndarray          # 3x3
    D: np.ndarray          # distortion coefficients
    model: str             # e.g. 'equidistant' (fisheye) or 'radtan'
    T_base_cam: np.ndarray  # 4x4, camera (ROS optical: x right, y down, z fwd) -> base


def camera_info(cam: str) -> CameraInfo:
    ci = metadata(f"{cam}_caminfo")["camera_info"]
    return CameraInfo(
        name=cam,
        width=ci["width"],
        height=ci["height"],
        K=np.array(ci["K"]).reshape(3, 3),
        D=np.array(ci["D"]),
        model=ci["distortion_model"],
        T_base_cam=static_tf(cam),
    )


# ---------------------------------------------------------------- poses
@dataclass
class Trajectory:
    """Time series of robot poses T_world_base (world = topic frame, e.g. dlio_map)."""

    t: np.ndarray       # (N,)
    pos: np.ndarray     # (N, 3)
    quat: np.ndarray    # (N, 4) xyzw
    frame: str

    def at(self, tq: np.ndarray | float) -> np.ndarray:
        """Interpolated 4x4 pose(s) at query time(s). Clamped to the valid range."""
        tq = np.clip(np.atleast_1d(tq), self.t[0], self.t[-1])
        pos = np.stack([np.interp(tq, self.t, self.pos[:, i]) for i in range(3)], -1)
        rot = Slerp(self.t, Rotation.from_quat(self.quat))(tq)
        T = np.tile(np.eye(4), (len(tq), 1, 1))
        T[:, :3, :3] = rot.as_matrix()
        T[:, :3, 3] = pos
        return T


# Body frame each odometry topic's pose refers to (verified by scripts/check_frames.py).
POSE_BODY = {
    "dlio_map_odometry": "hesai_lidar",
    "cpt7_ie_tc_odometry": "box_base",
    "anymal_state_odometry": "base",
}

# The splat world frame (splats/*/transforms.json) is the dlio_map frame rotated
# 180 deg about x (z down). Exact for this mission, identical for all slices.
T_SPLAT_DLIO = np.diag([1.0, -1.0, -1.0, 1.0])


def trajectory(name: str = "dlio_map_odometry") -> Trajectory:
    """Pose over time of the body frame POSE_BODY[name], in the topic's world frame.

    Topics with `pose_pos`/`pose_orien`: dlio_map_odometry (10 Hz, LiDAR-inertial,
    frame dlio_map), anymal_state_odometry (20 Hz leg odometry, frame odom),
    cpt7_ie_tc_odometry (200 Hz GNSS/INS, frame enu_origin), zed2i_vio_map.
    """
    g = topic(name)
    return Trajectory(
        t=g["timestamp"][:],
        pos=g["pose_pos"][:],
        quat=g["pose_orien"][:],
        frame=g.attrs.get("frame_id", ""),
    )
