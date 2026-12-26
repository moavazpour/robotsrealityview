"""Build real chase-view training clips from GrandTour missions (see realityview/realpairs.py).

One mission:   python scripts/build_real_pairs.py --mission 2024-11-04-10-57-34 --out datasets/real_v1
Many missions: python scripts/build_real_pairs.py --split train --jobs 4 --out datasets/real_v1 --delete-raw

Each clip is one npz: tgt / prev = T JPEGs (target photo, geometric preview), mask = packed bits
(1 = no source image sees this pixel), age = seconds since the source image was taken (low
resolution, NaN = hole), meta = json. The driver runs one process per mission.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from realityview.splits import SPLITS

REPO = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/main"
CAMS = ("hdr_front", "hdr_left", "hdr_right")


def fetch(mission: str, raw: Path) -> None:
    files = [f"images/{c}.tar" for c in CAMS] + [f"data/{t}.tar" for t in (*CAMS, "dlio_map_odometry",
             "livox_points_undistorted")] + ["metadata/tf.yaml"] + [f"metadata/{c}_caminfo.yaml" for c in CAMS]

    def get(f):
        dst = raw / mission / f
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        subprocess.run(["curl", "-sfL", "--retry", "5", "-C", "-", "-o", str(tmp), f"{HF}/{mission}/{f}"], check=True)
        tmp.rename(dst)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(get, files))


def extract(mission: str, raw: Path, work: Path) -> None:
    dst = work / "extracted" / mission / "data"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / ".zgroup").write_text('{"zarr_format": 2}')
    for t in (raw / mission / "data").glob("*.tar"):
        if not (dst / t.stem).exists():
            with tarfile.open(t) as tar:
                tar.extractall(dst)


def pack(folder: Path, ark: Path) -> None:
    """Copy a finished folder to permanent storage as one tar (complete or absent, never partial)."""
    ark.parent.mkdir(parents=True, exist_ok=True)
    tmp = ark.with_suffix(".part")
    with tarfile.open(tmp, "w") as tar:
        tar.add(folder, arcname=folder.name)
    tmp.rename(ark)


def build(args) -> None:
    import cv2
    import numpy as np
    import torch

    from realityview.grandtour import camera_info, static_tf, timestamps, topic, trajectory
    from realityview.images import reader
    from realityview.realpairs import (MIN_SRC_DIST, Camera, H, W, chase_lags, rectify, target_K, warp_preview)

    dev = args.device
    out = Path(args.out) / args.mission
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ts_c = {c: timestamps(c) for c in CAMS}
    ts = ts_c["hdr_front"]
    near = {c: np.abs(ts_c[c][:, None] - ts[None]).argmin(0) if len(ts_c[c]) != len(ts) else np.arange(len(ts)) for c in CAMS}
    synced = np.all([np.abs(ts_c[c][near[c]] - ts) < 0.005 for c in CAMS], 0)
    traj, lt = trajectory("dlio_map_odometry"), timestamps("livox_points_undistorted")
    inside = (ts >= traj.t[0]) & (ts <= traj.t[-1]) & synced
    L_h = np.linalg.inv(static_tf("hesai_lidar"))
    Tb = traj.at(ts)
    Tc = {c: Tb @ L_h @ static_tf(c) for c in CAMS}
    Tl = traj.at(lt) @ L_h @ static_tf("livox_lidar")
    wh = (960, 640)
    cams = {c: Camera(camera_info(c), wh, dev) for c in CAMS}
    K = torch.tensor(target_K(), dtype=torch.float32, device=dev)
    g = topic("livox_points_undistorted")
    nv = g["valid"][:, 0]
    front = Tc["hdr_front"]
    clips = [(i, lag) for i, lag in chase_lags(front, args.frames, args.stride)
             if inside[i - lag:i + args.frames].all()]
    if args.max_clips and len(clips) > args.max_clips:
        clips = [clips[k] for k in np.linspace(0, len(clips) - 1, args.max_clips).astype(int)]

    img_cache: dict = {}
    pts_cache: dict = {}

    def img(c, k):
        if (c, k) not in img_cache:
            a = cv2.resize(reader(c).read(int(near[c][k])), wh, interpolation=cv2.INTER_AREA)
            img_cache[c, k] = torch.from_numpy(a.copy()).to(dev).permute(2, 0, 1).float() / 255
        return img_cache[c, k]

    def scan(k):
        if k not in pts_cache:
            p = g["points"].oindex[k] if k not in blk else blk[k]
            p = p[:nv[k]].astype(np.float64)
            r = np.linalg.norm(p, axis=1)
            p = p[(r > 0.9) & (r < 60)]
            pts_cache[k] = p @ Tl[k][:3, :3].T + Tl[k][:3, 3]
        return pts_cache[k]

    n_done = 0
    for i0, lag in clips:
        path = out / f"{i0:06d}.npz"
        if path.exists():
            n_done += 1
            continue
        first = max(0, i0 - 120)
        for key in [k for k in img_cache if k[1] < first - 20]:
            del img_cache[key]
        a0 = max(0, int(np.searchsorted(lt, ts[i0])) - max(60, lag + 10))
        a1 = int(np.searchsorted(lt, ts[i0 + args.frames - 1])) + 1
        for key in [k for k in pts_cache if k < a0]:
            del pts_cache[key]
        miss = [k for k in range(a0, min(a1, len(lt))) if k not in pts_cache]
        blk = dict(zip(range(miss[0], miss[-1] + 1), g["points"][miss[0]:miss[-1] + 1])) if miss else {}
        try:
            rec = dict(tgt=[], prev=[], mask=[], age=[])
            for f in range(args.frames):
                i, b = i0 + f, i0 + f - lag
                Wi = np.linalg.inv(front[i])
                Tt = Wi @ front[b]
                src, last = [], None
                for k in [i] + list(range(i - 4, max(0, i - 120), -4)):
                    if not inside[k] or (last is not None and np.linalg.norm(front[k][:3, 3] - last) < 0.5):
                        continue
                    last = front[k][:3, 3]
                    for c in CAMS:
                        T = Wi @ Tc[c][k]
                        if np.linalg.norm(T[:3, 3] - Tt[:3, 3]) >= MIN_SRC_DIST:
                            src.append(dict(img=img(c, k), cam=cams[c], T=T, age=float(ts[i] - ts[k])))
                e = min(int(np.searchsorted(lt, ts[i])) + 1, len(lt))
                P = np.concatenate([scan(k) for k in range(max(a0, e - max(60, lag + 10)), e, 2)])
                P = torch.from_numpy((P @ Wi[:3, :3].T + Wi[:3, 3]).astype(np.float32)).to(dev)
                rgb, valid, _, age = warp_preview(P, Tt, K, src)
                gt = rectify(img("hdr_front", b), cams["hdr_front"], K)
                for name, x in (("tgt", gt), ("prev", rgb)):
                    a = (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
                    rec[name].append(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
                rec["mask"].append((~valid).cpu().numpy())
                rec["age"].append(torch.where(valid, age, torch.nan)[4::8, 4::8].cpu().numpy().astype(np.float16))
        except (KeyError, FileNotFoundError, tarfile.ReadError) as ex:
            print(f"skip clip {i0}: {type(ex).__name__} {ex}", flush=True)
            continue
        hole = float(np.mean(rec["mask"]))
        meta = dict(mission=args.mission, i=i0, lag=int(lag), t=float(ts[i0]), hole=hole,
                    behind_m=float(-(np.linalg.inv(front[i0]) @ front[i0 - lag])[2, 3]))
        obj = {k: np.array(v + [None], dtype=object)[:-1] for k, v in rec.items() if k in ("tgt", "prev")}
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, mask=np.packbits(np.stack(rec["mask"])), shape=np.array([args.frames, H, W]),
                 age=np.stack(rec["age"]), meta=json.dumps(meta), **obj)
        tmp.rename(path)
        n_done += 1
    print(f"{args.mission}: {n_done}/{len(clips)} clips in {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission")
    ap.add_argument("--split", choices=list(SPLITS))
    ap.add_argument("--out", default="datasets/real_v1")
    ap.add_argument("--frames", type=int, default=17, help="4k+1 for the video VAE")
    ap.add_argument("--stride", type=int, default=12)
    ap.add_argument("--max-clips", type=int, default=120, help="per mission, evenly spread")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--delete-raw", action="store_true", help="delete each mission's download after building it")
    ap.add_argument("--archive", type=Path, help="permanent folder: one tar per finished mission, restored from there")
    args = ap.parse_args()
    raw = Path(os.environ.get("RRV_DATASET_ROOT", "~/dataset/grand_tour")).expanduser()
    work = Path(os.environ.get("RRV_WORK_DIR", REPO)).expanduser()
    if args.mission:
        if os.environ.get("RRV_MISSION") != args.mission:  # paths.py reads it at import time
            os.execve(sys.executable, [sys.executable, *sys.argv], dict(os.environ, RRV_MISSION=args.mission))
        done = Path(args.out) / args.mission / "done"
        if done.exists():
            return
        ark = args.archive / f"{args.mission}.tar" if args.archive else None
        if ark and ark.exists():
            with tarfile.open(ark) as tar:
                tar.extractall(args.out)
            print(f"{args.mission}: restored from {ark}", flush=True)
            return
        fetch(args.mission, raw)
        extract(args.mission, raw, work)
        build(args)
        done.touch()
        if ark:
            pack(done.parent, ark)
        if args.delete_raw:
            shutil.rmtree(raw / args.mission)
            shutil.rmtree(work / "extracted" / args.mission)
        return

    def one(m):
        a = [sys.executable, __file__, "--mission", m, "--out", args.out, "--frames", str(args.frames), "--stride",
             str(args.stride), "--max-clips", str(args.max_clips), "--device", args.device]
        a += ["--delete-raw"] if args.delete_raw else []
        a += ["--archive", str(args.archive)] if args.archive else []
        r = subprocess.run(a)
        return m, r.returncode

    with ThreadPoolExecutor(args.jobs) as ex:
        bad = [m for m, rc in ex.map(one, SPLITS[args.split]) if rc]
    print("failed missions:", bad or "none")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
