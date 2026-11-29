"""Load the GrandTour pre-built Gaussian splats (nerfstudio `splatfacto` exports).

Each mission has several spatial/temporal *slices* under splats/<id>/:
    transforms.json                 nerfstudio dataset file: training cameras (OpenGL convention)
    splatfacto/splat.ply            3D Gaussians (INRIA 3DGS PLY layout, SH degree 3)
    splatfacto/dataparser_transforms.json  world -> normalized-training-space transform
    splatfacto/config.yml           nerfstudio training config
    mesh.ply, mesh_filled_decimated.ply    vertex-coloured triangle meshes (Open3D)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData

from .paths import raw_mission_dir

SH_C0 = 0.28209479177387814


def slice_dirs() -> list[Path]:
    return sorted(p for p in (raw_mission_dir() / "splats").iterdir() if (p / "transforms.json").exists())


@dataclass
class Gaussians:
    means: np.ndarray      # (N, 3)
    scales: np.ndarray     # (N, 3) log-scales as stored
    quats: np.ndarray      # (N, 4) wxyz as stored (unnormalized)
    opacities: np.ndarray  # (N,) logits as stored
    sh_dc: np.ndarray      # (N, 3)
    sh_rest: np.ndarray    # (N, K, 3) K = 15 for degree 3

    def __len__(self) -> int:
        return len(self.means)

    @property
    def rgb(self) -> np.ndarray:
        """View-independent colour from the DC term, in [0, 1]."""
        return np.clip(self.sh_dc * SH_C0 + 0.5, 0, 1)


def load_gaussians(ply_path: str | Path) -> Gaussians:
    v = PlyData.read(str(ply_path))["vertex"].data
    names = v.dtype.names

    def cols(prefix: str) -> np.ndarray:
        keys = sorted((n for n in names if n.startswith(prefix)), key=lambda s: int(s.rsplit("_", 1)[1]))
        return np.stack([v[k] for k in keys], -1).astype(np.float32)

    rest = cols("f_rest_")  # stored channel-major: (N, 3*K)
    k = rest.shape[1] // 3
    return Gaussians(
        means=np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32),
        scales=cols("scale_"),
        quats=cols("rot_"),
        opacities=np.asarray(v["opacity"], np.float32),
        sh_dc=cols("f_dc_"),
        sh_rest=rest.reshape(-1, 3, k).transpose(0, 2, 1),
    )


def load_transforms(slice_dir: Path) -> dict:
    with open(slice_dir / "transforms.json") as f:
        return json.load(f)


def frame_time(frame: dict) -> float:
    """transforms.json timestamps are 'sec_nsec' strings."""
    s, ns = frame["timestamp"].split("_")
    return int(s) + int(ns) * 1e-9


def dataparser_transform(slice_dir: Path) -> tuple[np.ndarray, float]:
    """nerfstudio maps world -> training space as p_ns = scale * (T @ p_world)."""
    with open(slice_dir / "splatfacto" / "dataparser_transforms.json") as f:
        d = json.load(f)
    T = np.eye(4)
    T[:3] = np.array(d["transform"])
    return T, float(d["scale"])


def to_world(g: Gaussians, slice_dir: Path) -> Gaussians:
    """Map Gaussians from the normalized splatfacto space back to the metric
    world frame used by transforms.json camera poses."""
    from scipy.spatial.transform import Rotation

    T, s = dataparser_transform(slice_dir)
    Tinv = np.linalg.inv(T)
    R = Tinv[:3, :3]
    means = (g.means / s) @ R.T + Tinv[:3, 3]
    # rotate each Gaussian's orientation (wxyz) by R; scales grow by 1/s
    q = g.quats / np.linalg.norm(g.quats, axis=1, keepdims=True)
    rot = Rotation.from_matrix(R) * Rotation.from_quat(q[:, [1, 2, 3, 0]])
    qw = rot.as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
    # SH view-dependent terms are left as-is (rotation of SH bands ignored; small effect)
    return Gaussians(
        means=means.astype(np.float32),
        scales=(g.scales - np.log(s)).astype(np.float32),
        quats=qw,
        opacities=g.opacities,
        sh_dc=g.sh_dc,
        sh_rest=g.sh_rest,
    )
