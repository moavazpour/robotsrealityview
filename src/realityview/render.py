"""Render GrandTour splat slices with gsplat (CUDA), and chase-camera geometry.

The splat is kept in nerfstudio's normalized space; the camera is moved into
that space instead (rigid transform + uniform scaling of camera coordinates,
which leaves the projection unchanged), so SH view-dependence stays exact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization

from .splats import dataparser_transform, load_gaussians


class SplatRenderer:
    def __init__(self, slice_dir: Path, device: str = "cuda"):
        g = load_gaussians(slice_dir / "splatfacto" / "splat.ply")
        T, s = dataparser_transform(slice_dir)
        assert np.linalg.det(T[:3, :3]) > 0, "dataparser transform is not a proper rotation"
        self.T_ns_world, self.s = T, s  # p_ns = s * (T @ p_world)

        def f(a):
            return torch.from_numpy(np.ascontiguousarray(a)).float().to(device)

        self.means = f(g.means)
        self.quats = f(g.quats / np.linalg.norm(g.quats, axis=1, keepdims=True))
        self.scales = torch.exp(f(g.scales))
        self.opac = torch.sigmoid(f(g.opacities))
        self.sh = torch.cat([f(g.sh_dc)[:, None], f(g.sh_rest)], 1)  # (N, 16, 3)
        self.device = device

    def _viewmat_ns(self, T_world_cam_cv: np.ndarray) -> np.ndarray:
        V = np.linalg.inv(T_world_cam_cv)  # world -> cam
        R_inv = self.T_ns_world[:3, :3].T
        b = -R_inv @ self.T_ns_world[:3, 3]  # p_world = R_inv p_ns / s + b
        Vns = np.eye(4)
        Vns[:3, :3] = V[:3, :3] @ R_inv
        Vns[:3, 3] = self.s * (V[:3, :3] @ b + V[:3, 3])  # cam coords scaled by s
        return Vns

    @torch.no_grad()
    def render(self, T_world_cam_cv: np.ndarray, K: np.ndarray, w: int, h: int,
               with_depth: bool = False):
        """Render from an OpenCV-convention camera-to-world pose (world = splat world, metres).

        Returns rgb (h, w, 3) float in [0, 1] (black background); with_depth=True
        also returns depth in metres (h, w) and alpha (h, w).
        """
        def t(a):
            return torch.tensor(a, dtype=torch.float32, device=self.device)[None]

        img, alpha, _ = rasterization(
            self.means, self.quats, self.scales, self.opac, self.sh,
            viewmats=t(self._viewmat_ns(T_world_cam_cv)), Ks=t(K), width=w, height=h,
            sh_degree=3, near_plane=0.01, far_plane=1e3,
            render_mode="RGB+ED" if with_depth else "RGB",
        )
        rgb = img[0, ..., :3].clamp(0, 1).cpu().numpy()
        if not with_depth:
            return rgb
        depth = (img[0, ..., 3] / self.s).cpu().numpy()  # back to metres
        return rgb, depth, alpha[0, ..., 0].cpu().numpy()


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV-convention camera-to-world pose (x right, y down, z forward)."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


def pinhole_K(width: int, height: int, hfov_deg: float) -> np.ndarray:
    f = width / 2 / np.tan(np.deg2rad(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


# Rough ANYmal-D + payload bounding box in the `base` frame (metres), used for a
# robot placeholder / loss mask until the URDF is rendered.
ROBOT_BOX = np.array([[x, y, z] for x in (-0.55, 0.55) for y in (-0.3, 0.3) for z in (-0.55, 0.3)])


def project_points(T_world_cam_cv: np.ndarray, K: np.ndarray, pw: np.ndarray):
    """Project world points; returns (uv (N, 2), depth (N,))."""
    V = np.linalg.inv(T_world_cam_cv)
    pc = pw @ V[:3, :3].T + V[:3, 3]
    uv = pc @ K.T
    return uv[:, :2] / np.maximum(uv[:, 2:], 1e-6), pc[:, 2]
