"""Build the chase-camera training dataset for one mission (dataset version `chase_v0`).

For every synchronized HDR frame t of the mission:
  inputs  : the three on-board HDR images (left / front / right), raw fisheye,
            resized to 512x341 JPEG. (Only these are model inputs.)
  target  : a splat render (teacher) from a virtual chase camera behind and
            above the robot, 256x256 PNG, plus depth [m] and alpha as aux data
            and a mask of where the robot would be (the splats have no robot).
  meta    : timestamp, splat slice used, robot + chase poses (split: split.json).

Chase camera (gravity-aligned, smoothed so it doesn't shake with the gait):
  heading = robot yaw, Gaussian-smoothed over time (sigma --smooth-yaw s)
  eye     = smoothed robot position - back*heading + up*world_up
  look at = robot position + look_ahead*heading
Robot pose in splat world (see docs/00-data-exploration.md section 4):
  T_splat_base(t) = T_SPLAT_DLIO @ dlio(t) @ inv(T_base_hesai)

Output (git-ignored):
  datasets/chase_v0/<mission>/
     inputs/<cam>/NNNNNN.jpg     target/rgb/NNNNNN.png   target/aux/NNNNNN.npz
     meta.jsonl                  info.json               previews/

Usage:
    python scripts/build_chase_dataset.py --limit 20          # quick test on 20 frames
    python scripts/build_chase_dataset.py                     # whole mission
    python scripts/build_chase_dataset.py --back 4 --up 2     # other camera offset
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

from realityview.grandtour import (HDR_CAMERAS, camera_info, fit_splat_from_dlio, static_tf,
                                   timestamps, trajectory)
from realityview.images import reader
from realityview.paths import MISSION, WORK_DIR
from realityview.render import ROBOT_BOX, SplatRenderer, look_at, pinhole_K, project_points
from realityview.splats import load_transforms, slice_dirs

GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])
IN_W, IN_H = 512, 341                   # stored input size (1920x1280 / 3.75)


# ------------------------------------------------------------------ geometry
def robot_poses(t: np.ndarray, T_splat_dlio: np.ndarray) -> np.ndarray:
    """T_splat_base for each timestamp."""
    T_hesai_base = np.linalg.inv(static_tf("hesai_lidar"))
    return T_splat_dlio @ trajectory("dlio_map_odometry").at(t) @ T_hesai_base


def chase_poses(T_base: np.ndarray, world_up: np.ndarray, fps: float, back: float, up: float, ahead: float,
                smooth_yaw_s: float, smooth_pos_s: float) -> np.ndarray:
    # orthonormal basis (e1, e2) of the horizontal plane
    e1 = np.cross(world_up, [1.0, 0, 0] if abs(world_up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(world_up, e1)
    fwd = T_base[:, :3, 0]
    yaw = np.unwrap(np.arctan2(fwd @ e2, fwd @ e1))
    yaw = gaussian_filter1d(yaw, smooth_yaw_s * fps, mode="nearest")
    heading = np.cos(yaw)[:, None] * e1 + np.sin(yaw)[:, None] * e2
    pos = T_base[:, :3, 3]
    pos_s = gaussian_filter1d(pos, smooth_pos_s * fps, axis=0, mode="nearest")
    out = np.empty_like(T_base)
    for i in range(len(T_base)):
        eye = pos_s[i] - back * heading[i] + up * world_up
        out[i] = look_at(eye, pos_s[i] + ahead * heading[i], world_up)
    return out


def slice_cameras() -> dict[str, np.ndarray]:
    """Training-camera positions (all 3 HDR cams) per splat slice, splat world."""
    cams = {}
    for d in slice_dirs():
        fr = load_transforms(d)["frames"]
        cams[d.name] = np.array([f["transform_matrix"] for f in fr])[:, :3, 3]
    return cams


def assign_slices(points: np.ndarray, cams: dict[str, np.ndarray]):
    """Nearest slice (by nearest training camera) for each query point."""
    names = list(cams)
    dist = np.stack([np.linalg.norm(points[:, None] - cams[n][None], axis=2).min(1) for n in names], 1)
    best = dist.argmin(1)
    return [names[b] for b in best], dist[np.arange(len(points)), best]


# ------------------------------------------------------------------ inputs (CPU, parallel)
def match_cameras(max_dt: float = 0.005) -> dict[str, np.ndarray]:
    """For every hdr_front frame, the index of the same-time frame in each HDR camera
    (-1 if a camera has no image within max_dt seconds, e.g. a dropped last frame)."""
    tf = timestamps("hdr_front")
    out = {}
    for cam in HDR_CAMERAS:
        tc = timestamps(cam)
        j = np.clip(np.searchsorted(tc, tf), 1, len(tc) - 1)
        j = np.where(np.abs(tc[j - 1] - tf) < np.abs(tc[j] - tf), j - 1, j)
        out[cam] = np.where(np.abs(tc[j] - tf) <= max_dt, j, -1)
    return out


def _write_inputs(args):
    """Save the three camera images of one frame, named by the hdr_front index."""
    idx, cam_idx, out_root = args
    for cam, ci in zip(HDR_CAMERAS, cam_idx):
        p = Path(out_root) / "inputs" / cam / f"{idx:06d}.jpg"
        if p.exists():
            continue
        buf = np.frombuffer(reader(cam).read_bytes(int(ci)), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_2)  # fast 1/2 decode -> 960x640
        img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return idx


def git_rev() -> str:
    import os

    if os.environ.get("RRV_GIT_REV"):  # set when the code is a synced copy without .git
        return os.environ["RRV_GIT_REV"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(WORK_DIR / "datasets" / "chase_v0" / MISSION))
    ap.add_argument("--limit", type=int, default=0, help="only N frames spread over the mission (test)")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--back", type=float, default=3.0)
    ap.add_argument("--up", type=float, default=1.5)
    ap.add_argument("--look-ahead", type=float, default=1.5)
    ap.add_argument("--smooth-yaw", type=float, default=0.5, help="seconds")
    ap.add_argument("--smooth-pos", type=float, default=0.3, help="seconds")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    for sub in [f"inputs/{c}" for c in HDR_CAMERAS] + ["target/rgb", "target/aux", "previews"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    # -------- poses for ALL frames (smoothing needs the full sequence)
    ts = timestamps("hdr_front")
    fps = 1.0 / np.median(np.diff(ts))
    T_splat_dlio, fit = fit_splat_from_dlio()
    print("splat<-dlio fit:", fit)
    world_up = T_splat_dlio[:3, :3] @ np.array([0.0, 0.0, 1.0])  # dlio_map is gravity-aligned, z up
    T_base = robot_poses(ts, T_splat_dlio)
    T_chase = chase_poses(T_base, world_up, fps, args.back, args.up, args.look_ahead, args.smooth_yaw,
                          args.smooth_pos)
    K = pinhole_K(args.res, args.res, args.fov)
    cams = slice_cameras()
    slices, sdist = assign_slices(T_base[:, :3, 3], cams)

    cam_match = match_cameras()
    complete = np.all([cam_match[c] >= 0 for c in HDR_CAMERAS], axis=0)
    print(f"frames with all 3 cameras: {complete.sum()} / {len(ts)}")
    sel = np.where(complete)[0]
    if args.limit:
        sel = sel[np.linspace(0, len(sel) - 1, args.limit).round().astype(int)]

    # -------- inputs (CPU, parallel)
    jobs = [(int(i), [int(cam_match[c][i]) for c in HDR_CAMERAS], str(out)) for i in sel]
    with ProcessPoolExecutor(args.workers) as ex:
        list(tqdm(ex.map(_write_inputs, jobs, chunksize=16), total=len(sel), desc="inputs"))

    # -------- targets (GPU), one slice loaded at a time
    meta = {}
    for name in sorted(set(slices[i] for i in sel)):
        idxs = [int(i) for i in sel if slices[i] == name]
        rend = SplatRenderer(next(d for d in slice_dirs() if d.name == name))
        for i in tqdm(idxs, desc=f"slice {name}"):
            rgb, depth, alpha = rend.render(T_chase[i], K, args.res, args.res, with_depth=True)
            cv2.imwrite(str(out / "target/rgb" / f"{i:06d}.png"),
                        cv2.cvtColor((rgb * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            # robot mask: filled hull of the projected robot box
            pw = ROBOT_BOX @ T_base[i, :3, :3].T + T_base[i, :3, 3]
            uv, z = project_points(T_chase[i], K, pw)
            mask = np.zeros((args.res, args.res), np.uint8)
            if (z > 0.1).all():
                cv2.fillConvexPoly(mask, cv2.convexHull(uv.round().astype(np.int32)), 1)
            np.savez_compressed(out / "target/aux" / f"{i:06d}.npz",
                                depth=depth.astype(np.float16),
                                alpha=(alpha * 255 + 0.5).astype(np.uint8),
                                robot_mask=mask)
            meta[i] = dict(
                idx=i, mission=MISSION, cam_idx=[int(cam_match[c][i]) for c in HDR_CAMERAS],
                t=float(ts[i]), t_rel=float(ts[i] - ts[0]),
                slice=name, slice_dist_m=round(float(sdist[i]), 3),
                alpha_mean=round(float(alpha.mean()), 4),
                T_splat_base=T_base[i].round(6).tolist(), T_splat_chase=T_chase[i].round(6).tolist(),
            )
        del rend
        torch.cuda.empty_cache()

    with open(out / "meta.jsonl", "w") as f:
        for i in sorted(meta):
            f.write(json.dumps(meta[i]) + "\n")

    # -------- info.json: everything needed to interpret the files
    in_scale = IN_W / 1920
    info = dict(
        version="chase_v0", mission=MISSION, git=git_rev(), n_frames=len(meta),
        fps=float(fps),
        T_splat_dlio=T_splat_dlio.round(6).tolist(), pose_fit=fit, world_up=world_up.round(6).tolist(),
        target=dict(res=args.res, hfov_deg=args.fov, K=K.tolist(), back_m=args.back, up_m=args.up,
                    look_ahead_m=args.look_ahead, smooth_yaw_s=args.smooth_yaw, smooth_pos_s=args.smooth_pos,
                    world="splat world (= T_splat_dlio @ dlio_map), metres",
                    pose_convention="T_splat_chase: camera-to-world, OpenCV camera axes",
                    aux="depth float16 [m] (0 where empty), alpha uint8 0-255, robot_mask uint8 0/1"),
        inputs={c: dict(size=[IN_W, IN_H], model="equidistant fisheye (raw, not undistorted)",
                        K=(camera_info(c).K * np.array([[in_scale], [in_scale], [1]])).tolist(),
                        D=camera_info(c).D.tolist(), T_base_cam=camera_info(c).T_base_cam.round(6).tolist())
                for c in HDR_CAMERAS},
        split="see split.json (scripts/make_split.py) or whole held-out missions",
    )
    with open(out / "info.json", "w") as f:
        json.dump(info, f, indent=1)

    # -------- previews: a grid of samples + a side-by-side video of the whole sequence
    order = sorted(meta)
    pick = [order[k] for k in np.linspace(0, len(order) - 1, min(8, len(order))).round().astype(int)]
    rows = []
    for i in pick:
        ins = [cv2.resize(cv2.imread(str(out / "inputs" / c / f"{i:06d}.jpg")), (384, 256)) for c in
               ("hdr_left", "hdr_front", "hdr_right")]
        tgt = cv2.imread(str(out / "target/rgb" / f"{i:06d}.png"))
        m = np.load(out / "target/aux" / f"{i:06d}.npz")["robot_mask"]
        tgt[m > 0] = (0.5 * tgt[m > 0] + [0, 70, 127]).astype(np.uint8)
        row = np.concatenate(ins + [tgt], 1)
        cv2.putText(row, f"#{i} {meta[i]['slice']}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(out / "previews" / "samples.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])

    if not args.limit:
        import imageio.v2 as imageio
        w = imageio.get_writer(out / "previews" / "front_vs_chase.mp4", fps=round(fps), codec="libx264",
                               quality=7, macro_block_size=8)
        for i in tqdm(order, desc="video"):
            f = cv2.resize(cv2.imread(str(out / "inputs/hdr_front" / f"{i:06d}.jpg")), (384, 256))
            tgt = cv2.imread(str(out / "target/rgb" / f"{i:06d}.png"))
            m = np.load(out / "target/aux" / f"{i:06d}.npz")["robot_mask"]
            tgt[m > 0] = (0.5 * tgt[m > 0] + [0, 70, 127]).astype(np.uint8)
            frame = np.concatenate([f, tgt], 1)
            cv2.putText(frame, f"t={meta[i]['t_rel']:6.1f}s {meta[i]['slice']}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            w.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        w.close()
    print(json.dumps({k: info[k] for k in ("n_frames", "pose_fit")}), "->", out)


if __name__ == "__main__":
    main()
