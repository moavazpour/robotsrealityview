# 04 – Multi-mission data, per-mission QA, and the colour bug

2026-11-29. All numbers are **measured** unless marked as an estimate.

## 1. Which missions and why

Of the 47 GrandTour missions with HDR images and splats, 12 were downloaded: ordered
**round-robin over the 11 recording days** (`scripts/download_missions.py --max 12`), so the set
covers every day, and with it as many different places, lighting conditions and scene types as
possible for a fixed budget. Downloaded per mission: the three HDR image tars, timestamps, DLIO poses,
joint states, metadata and the splats (`splatfacto/` + `transforms.json`), not LiDAR scans,
other cameras or meshes. Total: **101 GB**.

Download speed was limited by the home connection, not by Hugging Face (measured: HF → a cloud
server 32–34 MB/s; that server → home 1–2 MB/s; GPU server over Wi-Fi 1.4–2.6 MB/s). After the
router was moved: **7–14 MB/s**, and the remaining ~65 GB took about 1.5 h. `scripts/download_status.py` shows
a live progress bar, speed, GB done / total and ETA.

## 2. Automatic processing and QA per mission

`scripts/watch_missions.sh` runs `scripts/process_mission.py` for every mission whose download is
complete: extract the zarr topics → check image counts and camera sync → build the chase dataset
(splat←DLIO transform **fitted per mission**) → VAE latents, loss masks and rays → pack the inputs at
DINOv2 resolution → `qa.json` with PASS / WARN / FAIL.

| mission | split | usable frames | duration [s] | path [m] | VAE ceiling [dB] | QA | GNSS centre [km E, km N] |
|---|---|---|---|---|---|---|---|
| 2024-10-01-11-47-44 | train | 4,134 | 422 | 206 | 30.0 | PASS | no GNSS (indoor) |
| 2024-10-01-12-00-49 | train | 4,685 | 469 | 209 | 25.3 | PASS | 26, 32 |
| 2024-11-02-17-10-25 | train | 3,787 | 379 | 143 | 28.8 | PASS | -17, -60 |
| 2024-11-03-07-52-45 | train | 1,774 | 177 | 34 | 24.6 | PASS | -17, -60 |
| **2024-11-04-10-57-34** | **val** | 4,596 | 460 | 263 | 25.4 | PASS | -13, -52 |
| 2024-11-11-12-07-40 | train | 9,406 | 950 | 448 | 27.6 | PASS | 3, -12 |
| 2024-11-14-11-17-02 | train | 5,167 | 517 | 287 | 21.4 | WARN | 22, 36 |
| 2024-11-15-10-16-35 | train | 4,674 | 468 | 262 | 20.9 | WARN | 21, 30 |
| 2024-11-18-12-05-01 | train | 4,359 | 436 | 240 | 27.4 | PASS | -40, 16 |
| **2024-11-25-14-57-08** | **val** | 3,152 | 315 | 149 | 26.2 | PASS | 107, 35 |
| 2024-12-03-13-15-38 | train | 5,072 | 507 | 304 | 23.6 | PASS | -81, -17 |
| 2024-12-09-09-34-43 | train | 3,903 | 390 | 260 | 30.9 | PASS | no GNSS |
| **total** | | **46,961 train / 7,748 val** | | | | 10 PASS, 2 WARN, 0 FAIL | |

- **Pose fit:** in every mission the splat cameras are reproduced from DLIO + extrinsics to
  ~1 µm / 0.003° with the same transform (`diag(1, −1, −1)`), so the frame conventions of doc 00 hold
  across the dataset.
- **WARN** = low VAE ceiling (scenes with a lot of fine texture); the data is fine and is used.
- "Usable" = inside splat coverage (robot ≤ 1.5 m from a splat training camera) and a mostly
  filled render (mean alpha ≥ 0.9): 97.8–100 % of frames per mission.

### Problems the QA caught

1. **A dropped camera frame** (2024-11-02-17-10-25: `hdr_left` has one image fewer than `hdr_front`)
   crashed the builder, which assumed equal frame indices. Fix: frames are matched across cameras
   **by timestamp** (≤ 5 ms); frames missing a camera are dropped.
2. **CUDA out of memory** while a training run held 10.4 GB (2024-11-11-12-07-40, VAE step). Fix:
   VAE in fp32 chunks of 4; a retry skips the already-built dataset.

## 3. Validation missions without place leakage

`scripts/mission_overlap.py` downloads each mission's GNSS/INS fix track (`navsatfix_cpt7_ie_tc`,
~13 MB) and measures what fraction of one mission's track lies within 30 m of another's.
**Result: no pair of missions overlaps** (10 missions with GNSS; the two missions without GNSS are
treated as unknown and kept in training). Mission centres span ~190 km.

Validation = two whole missions, recorded on days with no training mission, far from everything
in training: **2024-11-04-10-57-34** (village, the mission explored in docs 00–03) and
**2024-11-25-14-57-08** (~100 km from all other missions).

## 4. Disk

| | size |
|---|---|
| raw downloads (`~/dataset/grand_tour`, 12 missions) | 109 GB |
| datasets incl. packed inputs and features (`datasets/chase_v0`) | 44 GB |
| free on the server disk | 348 GB |

No duplicates are kept: once a mission's inputs are packed into `features/inputs_u8.npy`, the
per-frame input JPEGs are deleted (a move, not a copy), and the obsolete DINOv2 token file of the
first mission (3.3 GB) was removed.

## 5. The colour bug (found before the main run)

The first multi-mission model (**run A**: 3 train missions, step 7,000), evaluated on the whole
held-out mission 2024-11-04-10-57-34 with `scripts/evaluate.py`, produced grey, washed-out images:
LPIPS 0.613 (warm rollout) / 0.645 (cold), PSNR 14.1 dB; flicker 0.014 vs the target's 0.034.

Is the warm start drifting? A sweep on 300 frames says no; cold generation is just as grey:

| warm-start noise s | Euler steps | PSNR | SSIM | LPIPS ↓ |
|---|---|---|---|---|
| 0.5 | 3 | 14.07 | 0.360 | 0.597 |
| 0.5 | 6 | 14.04 | 0.355 | 0.596 |
| 0.7 | 3 | 14.04 | 0.379 | 0.614 |
| 0.7 | 6 | 14.03 | 0.369 | 0.604 |
| 0.9 | 3 | 13.89 | 0.397 | 0.672 |
| cold (20 steps) | | | | 0.630 |

Causes, both in the conditioning:
1. **Photometric augmentation on the inputs only** (brightness / contrast / saturation jitter with an
   unchanged target) teaches the model that input colours carry no information about output colours.
2. **DINOv2 is trained to be colour-invariant**, so its tokens hardly encode exact colours. On training
   scenes the model memorises colours; on a new place it falls back to the average.

Fix (in run C): augmentation off by default, and a **second colour path**: the mean RGB of the 2×2
sub-cells of each 14×14 patch (12 values) goes through `Linear(12→384)` and is added to every camera
token, next to the DINOv2 feature and the calibration ray. Run A and B of the planned data-scaling
study were dropped to save time; the main run C uses all 10 training missions.

## 6. Run C (main model)

`scripts/runs/multi_c_s.sh`: ChaseDiT-S/2, 10 train missions (46,961 frames), 2 val missions (7,748
frames), batch 64, 40,000 steps, lr 1e-4 cosine, EMA 0.9995, eval every 2,000 steps.
Measured: **1.77 steps/s**, data wait 0 %, start 20:21; estimated end ~03:00. Results:
[05-results.md](05-results.md).
