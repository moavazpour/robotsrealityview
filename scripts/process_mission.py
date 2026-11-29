"""Process + test one downloaded mission end to end and write a QA report.

Steps:
  1. check the download (3 HDR image tars, timestamps, DLIO poses, metadata, splats)
  2. extract the small data/*.tar (zarr) into extracted/<mission>/data
  3. check images: per camera #JPEGs == #timestamps; the 3 HDR cameras share timestamps
  4. build_chase_dataset.py   (fits splat<-DLIO per mission; renders targets)
  5. precompute_features.py --skip-dino   (VAE latents, loss mask, rays)
     pack_inputs.py                         (inputs at DINOv2 resolution for online DINOv2)
  6. QA: pose-fit residual, splat coverage, render alpha, VAE ceiling, sizes, timings
     -> datasets/chase_v0/<mission>/qa.json (+ status PASS / WARN / FAIL with reasons)
     -> features/valid.npy: frames usable for training (inside splat coverage, rendered)

Usage:
    python scripts/process_mission.py 2024-10-01-11-47-44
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
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MAX_POS_ERR_M = 0.05      # mean residual of the splat<-DLIO fit
MAX_ROT_ERR_DEG = 1.0
MAX_SLICE_DIST_M = 1.5    # robot farther than this from any splat training camera -> outside coverage
MIN_ALPHA = 0.9           # mean render alpha below this -> mostly empty render


def run(cmd: list[str], env: dict, log: Path) -> None:
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=REPO)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mission")
    args = ap.parse_args()
    m = args.mission
    env = dict(os.environ, RRV_MISSION=m)
    os.environ["RRV_MISSION"] = m  # for the in-process imports below
    from realityview.paths import DATASET_ROOT, WORK_DIR, extracted_dir

    raw = DATASET_ROOT / m
    ds = WORK_DIR / "datasets" / "chase_v0" / m
    ds.mkdir(parents=True, exist_ok=True)
    log = ds / "process.log"
    t0 = time.time()
    qa = dict(mission=m, problems=[], warnings=[], timing_s={})

    # 1. download complete?
    need = [raw / "images" / f"hdr_{c}.tar" for c in ("front", "left", "right")] + \
           [raw / "data" / f"{t}.tar" for t in ("hdr_front", "hdr_left", "hdr_right", "dlio_map_odometry")] + \
           [raw / "metadata" / "tf.yaml"]
    missing = [str(p.relative_to(raw)) for p in need if not p.exists()]
    slices = [d for d in (raw / "splats").glob("*") if (d / "splatfacto" / "splat.ply").exists()]
    qa["n_splat_slices"] = len(slices)
    if missing or not slices:
        qa["problems"].append(f"missing files: {missing}, splat slices: {len(slices)}")
        qa["status"] = "FAIL"
        json.dump(qa, open(ds / "qa.json", "w"), indent=1)
        print(json.dumps(qa))
        return

    # 2. extract the zarr tars
    t = time.time()
    dst = extracted_dir(m) / "data"
    dst.mkdir(parents=True, exist_ok=True)
    if (raw / "data" / ".zgroup").exists():
        shutil.copy(raw / "data" / ".zgroup", dst / ".zgroup")
    else:
        (dst / ".zgroup").write_text('{\n    "zarr_format": 2\n}')
    for tf in (raw / "data").glob("*.tar"):
        if not (dst / tf.stem).exists():
            with tarfile.open(tf) as tar:
                tar.extractall(dst)
    qa["timing_s"]["extract"] = round(time.time() - t, 1)

    # 3. image counts and camera sync
    from realityview.grandtour import timestamps

    ts = {c: timestamps(c) for c in ("hdr_front", "hdr_left", "hdr_right")}
    counts = {}
    for c in ts:
        with tarfile.open(raw / "images" / f"{c}.tar") as tar:
            counts[c] = sum(1 for x in tar.getmembers() if x.isfile())
        if counts[c] != len(ts[c]):
            qa["problems"].append(f"{c}: {counts[c]} images vs {len(ts[c])} timestamps")
    qa["n_images"] = counts
    # match by timestamp (a camera can drop a frame); report how many front frames have all 3
    tf = ts["hdr_front"]
    worst, complete = 0.0, np.ones(len(tf), bool)
    for c in ("hdr_left", "hdr_right"):
        j = np.clip(np.searchsorted(ts[c], tf), 1, len(ts[c]) - 1)
        dt = np.minimum(np.abs(ts[c][j - 1] - tf), np.abs(ts[c][j] - tf))
        complete &= dt <= 0.005
        worst = max(worst, float(dt[dt <= 0.005].max()))
    qa["hdr_sync_max_ms"] = round(worst * 1e3, 3)
    qa["frames_with_all_cams"] = int(complete.sum())
    if complete.mean() < 0.99:
        qa["warnings"].append(f"{(~complete).sum()} front frames have no matching left/right image")
    if worst > 0.001:
        qa["warnings"].append(f"HDR cameras not hardware-synced: up to {qa['hdr_sync_max_ms']} ms")
    if qa["problems"]:
        qa["status"] = "FAIL"
        json.dump(qa, open(ds / "qa.json", "w"), indent=1)
        print(json.dumps(qa))
        return

    # 4-5. dataset + features
    py = sys.executable
    try:
        t = time.time()
        built = (ds / "info.json").exists() and (ds / "meta.jsonl").exists() and \
            sum(1 for _ in open(ds / "meta.jsonl")) == qa["frames_with_all_cams"]
        if built:  # retry after a later step failed: the dataset itself is complete
            qa["timing_s"]["build_dataset"] = "skipped (already built)"
        else:
            run([py, "scripts/build_chase_dataset.py", "--out", str(ds)], env, log)
            qa["timing_s"]["build_dataset"] = round(time.time() - t, 1)
        t = time.time()
        run([py, "scripts/precompute_features.py", "--dataset", str(ds), "--skip-dino"], env, log)
        qa["timing_s"]["features"] = round(time.time() - t, 1)
        t = time.time()
        run([py, "scripts/pack_inputs.py", "--dataset", str(ds)], env, log)
        qa["timing_s"]["pack_inputs"] = round(time.time() - t, 1)
        t = time.time()
        run([py, "scripts/precompute_warp.py", "--dataset", str(ds)], env, log)
        qa["timing_s"]["warp_prior"] = round(time.time() - t, 1)
        # the packed array now holds the inputs: drop the per-frame JPEGs (move, not copy)
        packed = np.load(ds / "features" / "inputs_u8.npy", mmap_mode="r")
        if packed.shape[0] == qa["frames_with_all_cams"] and packed[-1].any():
            shutil.rmtree(ds / "inputs", ignore_errors=True)
    except subprocess.CalledProcessError as ex:  # record and move on; see process.log
        qa["problems"].append(f"step failed: {' '.join(ex.cmd[1:3])} (see process.log)")
        qa["status"] = "FAIL"
        json.dump(qa, open(ds / "qa.json", "w"), indent=1)
        print(json.dumps(qa))
        return

    # 6. QA
    info = json.load(open(ds / "info.json"))
    meta = [json.loads(l) for l in open(ds / "meta.jsonl")]
    fidx = json.load(open(ds / "features" / "index.json"))
    fit = info["pose_fit"]
    qa["pose_fit"] = fit
    if fit["pos_err_mean_m"] > MAX_POS_ERR_M or fit["rot_err_mean_deg"] > MAX_ROT_ERR_DEG:
        qa["problems"].append(f"splat<-DLIO fit residual too large: {fit['pos_err_mean_m']:.3f} m, "
                              f"{fit['rot_err_mean_deg']:.2f} deg")
    sd = np.array([r["slice_dist_m"] for r in meta])
    al = np.array([r["alpha_mean"] for r in meta])
    pos = np.array([r["T_splat_base"] for r in meta])[:, :3, 3]
    valid = (sd <= MAX_SLICE_DIST_M) & (al >= MIN_ALPHA)
    np.save(ds / "features" / "valid.npy", valid)
    qa |= dict(
        n_frames=len(meta), duration_s=round(meta[-1]["t_rel"], 1),
        path_length_m=round(float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()), 1),
        n_valid_frames=int(valid.sum()), valid_frac=round(float(valid.mean()), 4),
        slice_dist_m=dict(q50=round(float(np.median(sd)), 3), q95=round(float(np.quantile(sd, .95)), 3),
                          max=round(float(sd.max()), 3)),
        render_alpha=dict(q05=round(float(np.quantile(al, .05)), 4), median=round(float(np.median(al)), 4)),
        loss_weight_mean=round(fidx["loss_weight_mean"], 4),
        vae_recon_psnr_db=fidx["vae_recon_psnr_db"],
        dataset_size_gb=round(sum(f.stat().st_size for f in ds.rglob("*") if f.is_file()) / 1e9, 2),
    )
    if qa["valid_frac"] < 0.9:
        qa["warnings"].append(f"only {qa['valid_frac']:.0%} of frames inside splat coverage")
    if qa["vae_recon_psnr_db"] < 22:
        qa["warnings"].append(f"low VAE ceiling {qa['vae_recon_psnr_db']} dB (dark / high-frequency scenes?)")
    qa["status"] = "FAIL" if qa["problems"] else ("WARN" if qa["warnings"] else "PASS")
    qa["timing_s"]["total"] = round(time.time() - t0, 1)
    json.dump(qa, open(ds / "qa.json", "w"), indent=1)
    print(json.dumps(qa))


if __name__ == "__main__":
    main()
