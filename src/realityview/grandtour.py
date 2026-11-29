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


def static_tf(child: str) -> np.ndarray:
    """4x4 transform T_base_child (child -> robot `base` frame), chaining via tf.yaml.

    tf.yaml stores, for each child frame, its pose in `base_frame_id`
    (either `base` or `box_base`), i.e. p_parent = T @ p_child.
    """
    tfs = metadata("tf")
    T = np.eye(4)
    frame = child
    while frame != "base":
        entry = tfs[frame]
        T = _tf_to_mat(entry) @ T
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


def trajectory(name: str = "dlio_map_odometry") -> Trajectory:
    """Robot base pose over time.

    Topics with `pose_pos`/`pose_orien`: dlio_map_odometry (10 Hz, LiDAR-inertial,
    frame dlio_map), anymal_state_odometry (20 Hz leg odometry, frame odom),
    cpt7_ie_tc_odometry (200 Hz GNSS/INS, frame enu_origin), zed2i_vio_map.
    NOTE: check per topic which body frame the pose refers to (see docs).
    """
    g = topic(name)
    return Trajectory(
        t=g["timestamp"][:],
        pos=g["pose_pos"][:],
        quat=g["pose_orien"][:],
        frame=g.attrs.get("frame_id", ""),
    )
