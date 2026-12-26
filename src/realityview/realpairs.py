"""Real training pairs for the chase view, without splats or simulation.

A robot that drives forward has already been where the chase camera is now: the front image
taken `lag` frames ago is a real photo from 1.5-4 m behind the current robot. That photo is the
target. The input is a geometric preview of the same viewpoint built from the OTHER images.

No leakage: every source image whose camera centre is within MIN_SRC_DIST of the target camera
is excluded (all cameras, not only the front one), so the target photo and its neighbours never
reach the input.

Preview: LiDAR scans of the last seconds -> depth map of the target view -> every target pixel is
looked up in the source images (current frame first, then spatial memory) with an occlusion test.
Pixels without LiDAR depth (sky, far away) use a point FAR_M away.

Limits: the target camera is at robot height, not above it, and it shows the scene `lag` frames
ago, so objects that moved in between disagree with the current images.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

W, H = 832, 480
HFOV = 90.0
FAR_M = 80.0
MIN_SRC_DIST = 0.75
MAX_THETA = np.deg2rad(62)


def target_K(w: int = W, h: int = H, hfov: float = HFOV) -> np.ndarray:
    f = w / 2 / np.tan(np.deg2rad(hfov) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def project_fisheye(p: torch.Tensor, K: torch.Tensor, D: torch.Tensor):
    """Camera-frame points (N, 3) -> u, v, z, theta (equidistant model)."""
    z = p[:, 2]
    r = p[:, :2].norm(dim=1)
    th = torch.atan2(r, z)
    td = th * (1 + D[0] * th**2 + D[1] * th**4 + D[2] * th**6 + D[3] * th**8)
    s = td / r.clamp(min=1e-8)
    return K[0, 0] * p[:, 0] * s + K[0, 2], K[1, 1] * p[:, 1] * s + K[1, 2], z, th


def project_pinhole(p: torch.Tensor, K: torch.Tensor, D=None):
    z = p[:, 2]
    zc = z.clamp(min=1e-6)
    th = torch.atan2(p[:, :2].norm(dim=1), z)
    return K[0, 0] * p[:, 0] / zc + K[0, 2], K[1, 1] * p[:, 1] / zc + K[1, 2], z, th


def zbuffer(u, v, z, ok, w: int, h: int, levels: int = 5, win: int = 9) -> torch.Tensor:
    """Dense z-depth (h, w) from sparse points; 0 = no surface.
    1. nearest point per pixel; 2. drop background points that leak through a sparse foreground
    (clearly behind the nearest point in a win x win window); 3. fill gaps smoothly in inverse
    depth from ever coarser averages (at most 2**(levels-1) pixels wide)."""
    big = 1e6
    idx = v[ok].long().clamp(0, h - 1) * w + u[ok].long().clamp(0, w - 1)
    d = torch.full((w * h,), big, device=z.device).scatter_reduce_(0, idx, z[ok], "amin").view(1, 1, h, w)
    near = -F.max_pool2d(-d, win, 1, win // 2)
    keep = ((d < big) & (d < near * 1.15 + 0.15)).float()
    num, den = [keep / d], [keep]
    for _ in range(levels - 1):
        num.append(F.avg_pool2d(num[-1], 2, ceil_mode=True, count_include_pad=False))
        den.append(F.avg_pool2d(den[-1], 2, ceil_mode=True, count_include_pad=False))
    inv, has = None, None
    for n, c in zip(reversed(num), reversed(den)):
        cur, m = n / c.clamp(min=1e-6), (c > 0).float()
        if inv is not None:
            size = n.shape[-2:]
            wt = F.interpolate(has, size=size, mode="bilinear", align_corners=False)
            up = F.interpolate(inv * has, size=size, mode="bilinear", align_corners=False) / wt.clamp(min=1e-6)
            cur = torch.where(m > 0, cur, up)
            m = torch.maximum(m, (wt > 0.5).float())
        inv, has = cur, m
    return torch.where((has > 0) & (inv > 1e-6), 1 / inv.clamp(min=1e-6), torch.zeros_like(inv))[0, 0]


class Camera:
    """Fisheye camera with an image of any size; K is scaled to that size."""

    def __init__(self, info, wh, device):
        s = np.array([[wh[0] / info.width], [wh[1] / info.height], [1.0]])
        self.K = torch.as_tensor(info.K * s, dtype=torch.float32, device=device)
        self.D = torch.as_tensor(info.D, dtype=torch.float32, device=device)
        self.wh, self.device = wh, device


def rectify(img: torch.Tensor, cam: Camera, K_t: torch.Tensor, w: int = W, h: int = H) -> torch.Tensor:
    """Fisheye image (3, h0, w0) -> pinhole image (3, h, w) with the same optical centre."""
    p = pixel_rays(K_t, w, h)
    u, v, _, _ = project_fisheye(p, cam.K, cam.D)
    return _sample(img, u, v).view(3, h, w)


def pixel_rays(K: torch.Tensor, w: int, h: int) -> torch.Tensor:
    v, u = torch.meshgrid(torch.arange(h, device=K.device) + 0.5, torch.arange(w, device=K.device) + 0.5, indexing="ij")
    return torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1).view(-1, 3)


def _sample(img, u, v):
    h, w = img.shape[-2:]
    g = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1)[None, None]
    return F.grid_sample(img[None], g, mode="bilinear", align_corners=False)[0, :, 0]


def _tf(T: np.ndarray, p: torch.Tensor) -> torch.Tensor:
    T = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=p.device)
    return p @ T[:3, :3].T + T[:3, 3]


def warp_preview(points: torch.Tensor, T_local_tgt: np.ndarray, K_t: torch.Tensor, sources: list[dict],
                 w: int = W, h: int = H, occ_scale: int = 4):
    """points (N, 3) LiDAR points and all poses in one local frame.
    sources: dicts with img (3, h0, w0), cam (Camera), T (4x4, local <- camera), age (s).
    Returns rgb (3, h, w), valid (h, w) bool, depth (h, w; 0 = none), age (h, w; seconds)."""
    dev = points.device
    pt = _tf(np.linalg.inv(T_local_tgt), points)
    u, v, z, _ = project_pinhole(pt, K_t)
    ok = (z > 0.3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    depth = zbuffer(u / 2, v / 2, z, ok, w // 2, h // 2)
    depth = depth.repeat_interleave(2, 0).repeat_interleave(2, 1)
    rays = pixel_rays(K_t, w, h)
    far = depth.view(-1) == 0
    X = rays * torch.where(far, torch.full_like(rays[:, 0], FAR_M), depth.view(-1))[:, None]
    X = _tf(T_local_tgt, X)
    o = torch.as_tensor(T_local_tgt[:3, 3], dtype=torch.float32, device=dev)
    view = F.normalize(X - o, dim=1)

    best = torch.full((w * h,), 1e9, device=dev)
    rgb = torch.zeros(3, w * h, device=dev)
    age = torch.zeros(w * h, device=dev)
    for s in sources:
        if np.linalg.norm(s["T"][:3, 3] - T_local_tgt[:3, 3]) < MIN_SRC_DIST:
            raise ValueError("source camera too close to the target camera (leak)")
        inv, cam = np.linalg.inv(s["T"]), s["cam"]
        cw, ch = cam.wh
        us, vs, zs, th = project_fisheye(_tf(inv, X), cam.K, cam.D)
        vis = (zs > 0.1) & (th < MAX_THETA) & (us > 1) & (us < cw - 1) & (vs > 1) & (vs < ch - 1)
        if not vis.any():
            continue
        pu, pv, pz, pth = project_fisheye(_tf(inv, points), cam.K, cam.D)
        pok = (pz > 0.3) & (pth < MAX_THETA) & (pu >= 0) & (pu < cw) & (pv >= 0) & (pv < ch)
        ow, oh = cw // occ_scale, ch // occ_scale
        zb = zbuffer(pu / occ_scale, pv / occ_scale, pz, pok, ow, oh, levels=4)
        zq = zb[(vs / occ_scale).long().clamp(0, oh - 1), (us / occ_scale).long().clamp(0, ow - 1)]
        occluded = (zq > 0) & (zs > zq * 1.08 + 0.15)
        c = torch.as_tensor(s["T"][:3, 3], dtype=torch.float32, device=dev)
        dirs = X - c
        dist = dirs.norm(dim=1)
        # prefer a similar viewing direction, a close camera, and a recent image
        score = 1 - (dirs / dist[:, None] * view).sum(1) + 0.02 * dist / (X - o).norm(dim=1) + 0.004 * s["age"]
        take = vis & ~occluded & (score < best)
        rgb = torch.where(take[None], _sample(s["img"], us, vs), rgb)
        age = torch.where(take, torch.full_like(age, s["age"]), age)
        best = torch.where(take, score, best)
    valid = best < 1e8
    return rgb.view(3, h, w), valid.view(h, w), depth, age.view(h, w)


def chase_lags(T_cam: np.ndarray, clip: int, stride: int, dist=(1.5, 4.0), max_lat=1.0, max_ang=25.0,
               max_lag: int = 300) -> list[tuple[int, int]]:
    """Clips of `clip` consecutive frames: (first current frame, lag) for which the front camera
    `lag` frames earlier stays `dist` metres behind with a similar heading during the clip."""
    out = []
    want = np.mean(dist)
    for i in range(max_lag // 10, len(T_cam) - clip, stride):
        chk = np.array([0, clip // 2, clip - 1])
        best = None
        for lag in range(5, min(i, max_lag), 2):
            rel = np.linalg.inv(T_cam[i + chk]) @ T_cam[i + chk - lag]
            p = rel[:, :3, 3]
            ang = np.degrees(np.arccos(np.clip(rel[:, 2, 2], -1, 1)))
            if ((p[:, 2] < -dist[0]) & (p[:, 2] > -dist[1]) & (abs(p[:, 0]) < max_lat) & (ang < max_ang)).all():
                e = abs(-p[:, 2].mean() - want)
                if best is None or e < best[0]:
                    best = (e, lag)
        if best:
            out.append((i, best[1]))
    return out
