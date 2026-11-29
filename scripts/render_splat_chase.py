"""Render a GrandTour splat slice (a) at a real training camera, to validate the
pipeline against the real image, and (b) from a virtual chase camera behind and
above the robot, to judge whether splat renders are usable as training targets.

Steps per run:
  1. Load splat.ply (kept in nerfstudio's normalized space; we move the camera
     into that space instead, so SH view-dependence stays correct).
  2. Pick a hdr_front training frame of the slice. Its pose (transforms.json) gives
     T_world_cam; with the static extrinsic we get the robot base pose T_world_base.
  3. Validation: render at that exact camera with the training intrinsics
     (undistorted pinhole) and compare to the real fisheye image undistorted to
     the same intrinsics. Reports PSNR for both pose conventions (OpenGL/OpenCV).
  4. Chase camera: `--back` m behind and `--up` m above the base, looking at a
     point `--look-ahead` m in front of the robot, horizontal forward direction.
  5. Optional `--video`: chase-camera render for every hdr_front frame of the slice.

Requires torch + gsplat (CUDA).

Usage:
    python scripts/render_splat_chase.py --slice 895d56fe
    python scripts/render_splat_chase.py --slice 895d56fe --frame 40 --back 3 --up 1.5
    python scripts/render_splat_chase.py --slice 895d56fe --video
"""

from __future__ import annotations

import argparse

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from gsplat import rasterization
from tqdm import tqdm

from realityview.grandtour import camera_info, timestamps
from realityview.images import reader
from realityview.paths import outputs_dir, raw_mission_dir
from realityview.splats import dataparser_transform, frame_time, load_gaussians, load_transforms

GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL cam (x r, y up, z back) <-> OpenCV cam (x r, y down, z fwd)


class SplatRenderer:
    def __init__(self, slice_dir, device="cuda"):
        g = load_gaussians(slice_dir / "splatfacto" / "splat.ply")
        T, s = dataparser_transform(slice_dir)
        assert np.linalg.det(T[:3, :3]) > 0, "dataparser transform is not a proper rotation"
        self.T_ns_world, self.s = T, s  # p_ns = s * (T @ p_world)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(device)
        self.means = f(g.means)
        self.quats = f(g.quats / np.linalg.norm(g.quats, axis=1, keepdims=True))
        self.scales = torch.exp(f(g.scales))
        self.opac = torch.sigmoid(f(g.opacities))
        self.sh = torch.cat([f(g.sh_dc)[:, None], f(g.sh_rest)], 1)  # (N, 16, 3)
        self.device = device

    def render(self, T_world_cam_cv: np.ndarray, K: np.ndarray, w: int, h: int,
               bg=(0.0, 0.0, 0.0)) -> np.ndarray:
        """RGB float image in [0,1] from an OpenCV-convention camera-to-world pose."""
        V = np.linalg.inv(T_world_cam_cv)  # world -> cam
        R_inv = self.T_ns_world[:3, :3].T
        b = -R_inv @ self.T_ns_world[:3, 3]  # p_world = R_inv p_ns / s + b
        Vns = np.eye(4)
        Vns[:3, :3] = V[:3, :3] @ R_inv
        Vns[:3, 3] = self.s * (V[:3, :3] @ b + V[:3, 3])  # camera coords scaled by s (projection unchanged)
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)[None]
        img, _, _ = rasterization(
            self.means, self.quats, self.scales, self.opac, self.sh,
            viewmats=t(Vns), Ks=t(K), width=w, height=h, sh_degree=3,
            near_plane=0.01, far_plane=1e3, backgrounds=t(bg),
        )
        return img[0].clamp(0, 1).cpu().numpy()


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV-convention camera-to-world pose."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    mse = ((a - b) ** 2)[mask].mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-10)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", default="895d56fe")
    ap.add_argument("--frame", type=int, default=None, help="index into the slice's sorted hdr_front frames")
    ap.add_argument("--back", type=float, default=3.0)
    ap.add_argument("--up", type=float, default=1.5)
    ap.add_argument("--look-ahead", type=float, default=1.5)
    ap.add_argument("--fov", type=float, default=90.0, help="chase cam horizontal FoV [deg]")
    ap.add_argument("--res", type=int, default=512, help="chase cam resolution (square)")
    ap.add_argument("--convention", choices=["opengl", "opencv", "auto"], default="auto")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()

    sdir = raw_mission_dir() / "splats" / args.slice
    out = outputs_dir()
    rend = SplatRenderer(sdir)
    frames = sorted((f for f in load_transforms(sdir)["frames"] if "hdr_front" in f["file_path"]), key=frame_time)
    fi = len(frames) // 2 if args.frame is None else args.frame
    fr = frames[fi]
    T_wc_file = np.array(fr["transform_matrix"])

    # ---- 1) validation against the real image at the training pose
    ci = camera_info("hdr_front")
    scale = 0.25
    W, H = int(int(fr["w"]) * scale), int(int(fr["h"]) * scale)
    Kp = np.array([[float(fr["fl_x"]), 0, float(fr["cx"])], [0, float(fr["fl_y"]), float(fr["cy"])], [0, 0, 1]])
    Kp_s = Kp.copy()
    Kp_s[:2] *= scale
    ts = timestamps("hdr_front")
    img_idx = int(np.argmin(np.abs(ts - frame_time(fr))))
    raw = reader("hdr_front").read(img_idx)
    real = cv2.fisheye.undistortImage(raw, ci.K, ci.D, Knew=Kp, new_size=(ci.width, ci.height))
    real = cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    valid = real.sum(-1) > 0.01

    results = {}
    for conv in (["opengl", "opencv"] if args.convention == "auto" else [args.convention]):
        T_wc_cv = T_wc_file @ GL2CV if conv == "opengl" else T_wc_file
        r = rend.render(T_wc_cv, Kp_s, W, H)
        results[conv] = (psnr(r, real, valid), r, T_wc_cv)
        print(f"validation @ training pose, convention={conv}: PSNR={results[conv][0]:.2f} dB")
    conv = max(results, key=lambda c: results[c][0])
    _, r_val, T_wc_cv = results[conv]
    print(f"-> using convention '{conv}' (frame {fi}/{len(frames)}, image #{img_idx}, "
          f"dt={abs(ts[img_idx] - frame_time(fr)) * 1e3:.1f} ms)")
    val = np.concatenate([real, r_val, np.abs(real - r_val) * 2], 1)
    p = out / f"splat_{args.slice}_validation.jpg"
    imageio.imwrite(p, (np.clip(val, 0, 1) * 255).astype(np.uint8))
    print("wrote", p, "(real | splat render | 2x abs diff)")

    # ---- 2) chase camera
    T_base_cam = ci.T_base_cam
    cv_poses = [np.array(f["transform_matrix"]) @ (GL2CV if conv == "opengl" else np.eye(4)) for f in frames]
    bases = [Tc @ np.linalg.inv(T_base_cam) for Tc in cv_poses]
    up = np.mean([B[:3, 2] for B in bases], 0)  # robot z axis ~ world up on average
    up /= np.linalg.norm(up)

    def chase_pose(Tb: np.ndarray) -> np.ndarray:
        fwd = Tb[:3, 0] - up * (Tb[:3, 0] @ up)
        fwd /= np.linalg.norm(fwd)
        pos = Tb[:3, 3]
        return look_at(pos - args.back * fwd + args.up * up, pos + args.look_ahead * fwd, up)

    f_px = args.res / 2 / np.tan(np.deg2rad(args.fov) / 2)
    Kc = np.array([[f_px, 0, args.res / 2], [0, f_px, args.res / 2], [0, 0, 1]])

    def draw_robot(img: np.ndarray, Tb: np.ndarray, Tcam: np.ndarray) -> np.ndarray:
        """Project a 0.9 x 0.5 x 0.4 m box at the base pose as a robot placeholder."""
        V = np.linalg.inv(Tcam)
        c = np.array([[x, y, z] for x in (-0.45, 0.45) for y in (-0.25, 0.25) for z in (-0.35, 0.05)])
        pw = (Tb[:3, :3] @ c.T).T + Tb[:3, 3]
        pc = (V[:3, :3] @ pw.T).T + V[:3, 3]
        if (pc[:, 2] <= 0.05).any():
            return img
        uv = (Kc @ pc.T).T
        uv = (uv[:, :2] / uv[:, 2:]).astype(int)
        img = np.ascontiguousarray(img)
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    cv2.line(img, tuple(uv[i]), tuple(uv[j]), (255, 140, 0), 2, cv2.LINE_AA)
        return img

    Tb = bases[fi]
    Tch = chase_pose(Tb)
    chase = (rend.render(Tch, Kc, args.res, args.res) * 255).astype(np.uint8)
    chase = draw_robot(chase, Tb, Tch)
    front = cv2.resize((real * 255).astype(np.uint8), (int(args.res * W / H), args.res))
    p = out / f"splat_{args.slice}_chase.jpg"
    imageio.imwrite(p, np.concatenate([front, chase], 1))
    print("wrote", p, f"(front camera | chase camera {args.back} m back, {args.up} m up, box = robot placeholder)")

    if args.video:
        p = out / f"splat_{args.slice}_chase.mp4"
        wr = imageio.get_writer(p, fps=10, codec="libx264", quality=7, macro_block_size=8)
        for Tb in tqdm(bases):
            Tch = chase_pose(Tb)
            img = (rend.render(Tch, Kc, args.res, args.res) * 255).astype(np.uint8)
            wr.append_data(draw_robot(img, Tb, Tch))
        wr.close()
        print("wrote", p)


if __name__ == "__main__":
    main()
