"""Geometric prior: warp the three fisheye camera images into the virtual chase camera.

For every chase-camera pixel, cast its ray (robot `base` frame) and pick a 3D point:
  - below the horizon: intersection with the ground plane GROUND_H metres below the base,
    gravity-aligned (measured from the splat depth on 4 missions: 0.49-0.57 m, median ~0.54);
  - otherwise (or farther than MAX_GROUND_M): a point FAR_M metres along the ray.
That point is projected into every HDR camera with its fisheye (equidistant) model and the
colour is taken from the camera that sees it closest to its optical axis.

The result is a rough but colour-correct preview of the chase view built only from the
on-board cameras + calibration + robot attitude, i.e. it is available live on the robot.
The DiT gets its latent as extra input channels and only has to fix what the flat-world
assumption gets wrong (anything standing above the ground, occlusions, unseen areas).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

GROUND_H = 0.55
FAR_M = 20.0
MAX_GROUND_M = 30.0


class GroundWarp:
    def __init__(self, K: np.ndarray, D: np.ndarray, T_base_cam: np.ndarray, img_hw: tuple[int, int],
                 K_chase: np.ndarray, res: int = 256, device="cuda"):
        """K (3,3,3) intrinsics at the resolution of the images passed in (img_hw), D (3,4) fisheye
        coefficients, T_base_cam (3,4,4); K_chase intrinsics of the res x res chase camera."""
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.K, self.D = f(K), f(D)
        T_cam_base = np.linalg.inv(np.asarray(T_base_cam))
        self.R_cb, self.t_cb = f(T_cam_base[:, :3, :3]), f(T_cam_base[:, :3, 3])
        self.h, self.w = img_hw
        self.res = res
        v, u = torch.meshgrid(torch.arange(res, device=device) + 0.5, torch.arange(res, device=device) + 0.5,
                              indexing="ij")
        pix = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3)
        d = pix @ torch.linalg.inv(f(K_chase)).T
        self.d_cam = d / d.norm(dim=1, keepdim=True)  # (P, 3) chase-camera rays

    def ground_points(self, T_base_chase: torch.Tensor, up_base: torch.Tensor) -> torch.Tensor:
        """3D point (base frame) for every chase pixel under the flat-ground / far-sphere model -> (B, P, 3)."""
        R, o = T_base_chase[:, :3, :3], T_base_chase[:, :3, 3]
        d = torch.einsum("bij,pj->bpi", R, self.d_cam)                     # (B, P, 3)
        ud = (d * up_base[:, None]).sum(-1)
        uo = (o * up_base).sum(-1, keepdim=True)
        s = (-GROUND_H - uo) / ud.clamp(max=-1e-4)
        s = torch.where((ud < -1e-3) & (s > 0) & (s < MAX_GROUND_M), s, torch.full_like(s, FAR_M))
        return o[:, None] + s[..., None] * d

    def depth_points(self, T_base_chase: torch.Tensor, depth: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        """3D points (base frame) from a chase-camera z-depth map (B, res, res) [m]; pixels with depth 0
        take `fallback` (B, P, 3)."""
        R, o = T_base_chase[:, :3, :3], T_base_chase[:, :3, 3]
        z = depth.reshape(depth.shape[0], -1)
        pc = self.d_cam[None] / self.d_cam[None, :, 2:3] * z[..., None]   # camera frame
        p = torch.einsum("bij,bpj->bpi", R, pc) + o[:, None]
        return torch.where((z > 0)[..., None], p, fallback)

    def sample(self, imgs: torch.Tensor, p: torch.Tensor):
        """Colour of base-frame points p (B, P, 3) from the 3 fisheye images (B, 3cams, 3, H, W);
        per point the camera seeing it closest to its optical axis. Returns colour (B, 3, P) and that
        angle (B, P) (1e9 where no camera sees the point)."""
        B = imgs.shape[0]
        best_theta = torch.full(p.shape[:2], 1e9, device=p.device)
        out = torch.zeros(B, 3, p.shape[1], device=p.device)
        for c in range(3):
            pc = p @ self.R_cb[c].T + self.t_cb[c]
            z = pc[..., 2]
            rn = pc[..., :2].norm(dim=-1) / z.clamp(min=1e-6)
            th = torch.atan(rn)
            k = self.D[c]
            thd = th * (1 + k[0] * th**2 + k[1] * th**4 + k[2] * th**6 + k[3] * th**8)
            sc = torch.where(rn > 1e-8, thd / rn.clamp(min=1e-8), torch.ones_like(rn)) / z.clamp(min=1e-6)
            u = self.K[c, 0, 0] * pc[..., 0] * sc + self.K[c, 0, 2]
            v = self.K[c, 1, 1] * pc[..., 1] * sc + self.K[c, 1, 2]
            ok = (z > 0.05) & (u > 1) & (u < self.w - 1) & (v > 1) & (v < self.h - 1) & (th < np.deg2rad(75))
            grid = torch.stack([u / self.w * 2 - 1, v / self.h * 2 - 1], -1)[:, :, None]   # (B, P, 1, 2)
            col = F.grid_sample(imgs[:, c], grid, align_corners=False)[..., 0]           # (B, 3, P)
            take = ok & (th < best_theta)
            out = torch.where(take[:, None], col, out)
            best_theta = torch.where(take, th, best_theta)
        return out, best_theta

    def __call__(self, imgs: torch.Tensor, T_base_chase: torch.Tensor, up_base: torch.Tensor):
        """imgs (B, 3cams, 3, H, W) in [0,1]; T_base_chase (B,4,4); up_base (B,3) unit gravity-up in base.
        Returns warp (B, 3, res, res) in [0,1] and valid (B, 1, res, res)."""
        B = imgs.shape[0]
        out, best_theta = self.sample(imgs, self.ground_points(T_base_chase, up_base))
        valid = (best_theta < 1e8).float()
        return out.view(B, 3, self.res, self.res), valid.view(B, 1, self.res, self.res)


def up_in_base(T_splat_base: np.ndarray, world_up: np.ndarray) -> np.ndarray:
    """Gravity-up direction in the robot base frame for each pose (N,4,4) -> (N,3)."""
    return np.einsum("nji,j->ni", np.asarray(T_splat_base)[:, :3, :3], np.asarray(world_up))
