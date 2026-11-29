"""Camera geometry as model conditioning: rays in the robot `base` frame.

Input cameras (calibration):  for each DINOv2 patch token, the unit direction of
    the viewing ray through the patch centre, from the camera's fisheye
    intrinsics (K, D) and extrinsics (T_base_cam). Fixed per mission/rig.
Chase camera (virtual pose):  for each DiT latent token, the Plücker coordinates
    (d, o x d) of the ray through the token centre, from the chase intrinsics K
    and the per-frame pose T_base_chase = inv(T_splat_base) @ T_splat_chase.
    Because the chase camera is gravity-aligned and yaw-smoothed, T_base_chase
    also encodes the robot's roll/pitch and its yaw deviation from the smoothed
    heading -- information the images alone don't give reliably.
Both are computed in `base`, so the model sees all cameras in one frame.
"""

from __future__ import annotations

import cv2
import numpy as np


def input_camera_rays(K: np.ndarray, D: np.ndarray, T_base_cam: np.ndarray, full_wh: tuple[int, int],
                      grid_wh: tuple[int, int]) -> np.ndarray:
    """Unit ray directions in `base` for a grid of patch centres.

    K, D: full-resolution equidistant (fisheye) calibration; full_wh: (W, H) of
    that calibration; grid_wh: (cols, rows) of the token grid covering the image.
    Returns (rows*cols, 3), row-major like the ViT token order.
    """
    W, H = full_wh
    cols, rows = grid_wh
    u = (np.arange(cols) + 0.5) * W / cols
    v = (np.arange(rows) + 0.5) * H / rows
    uu, vv = np.meshgrid(u, v)
    pts = np.stack([uu.ravel(), vv.ravel()], -1).astype(np.float64)[:, None]
    xy = cv2.fisheye.undistortPoints(pts, K, D)[:, 0]  # normalized pinhole coords
    d = np.concatenate([xy, np.ones((len(xy), 1))], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return (d @ T_base_cam[:3, :3].T).astype(np.float32)


def chase_plucker(K: np.ndarray, T_base_chase: np.ndarray, res: int, grid: int) -> np.ndarray:
    """Plücker rays (d, o x d) in `base` for a grid x grid token layout of a res x res image.

    T_base_chase: (..., 4, 4). Returns (..., grid*grid, 6).
    """
    c = (np.arange(grid) + 0.5) * res / grid
    uu, vv = np.meshgrid(c, c)
    pix = np.stack([uu.ravel(), vv.ravel(), np.ones(grid * grid)], -1)
    d_cam = pix @ np.linalg.inv(K).T
    d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
    R = T_base_chase[..., :3, :3]
    o = T_base_chase[..., :3, 3]
    d = np.einsum("...ij,nj->...ni", R, d_cam)
    m = np.cross(np.broadcast_to(o[..., None, :], d.shape), d)
    return np.concatenate([d, m], -1).astype(np.float32)
