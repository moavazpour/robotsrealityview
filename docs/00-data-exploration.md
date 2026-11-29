# 00 – Data exploration (Phase 0)

Mission: **GrandTour `2024-11-04-10-57-34`** (Hugging Face, ROS-free version). Explored 2026-11-29.
Grindelwald village, sunny, 267 m walk in 7.7 min.

_Images in `docs/assets/` are derived from the GrandTour dataset (ETH Zurich, CC BY-SA 4.0)._

## TL;DR

- The mission as first downloaded had **no camera images**: `data/hdr_*.tar` only hold
  timestamps. The images live in a separate `images/` folder on Hugging Face. We downloaded
  `images/hdr_{front,left,right}.tar` (4.9 GB) and the LiDAR map `point_cloud_maps/` (356 MB).
- Data is clean: zarr v2 topics, YAML calibration, **hardware-synced HDR cameras** (identical
  timestamps), several pose sources.
- **Surprise:** the `tf.yaml` extrinsics must be read as `T_child_parent` (the inverse of the
  ROS reading). Verified: with that reading, DLIO poses reproduce the splat training cameras
  **exactly**.
- **The pre-built splats work as an offline teacher (option 1).** They're nerfstudio `splatfacto`
  splats in 12 spatial slices covering the whole path, trained on our three HDR cameras.
  Re-rendering a training view gives 19–24 dB PSNR, and a chase camera 3 m behind and 1.5 m
  above gives plausible images: good near the robot, weak in the sky, far away and behind the robot.
- **4,596 (input, target) pairs per mission** (every 10 Hz frame has a slice within 1.5 m), more
  with viewpoint augmentation. That's too few for a generative model from a single mission, so
  add more missions.
- The RTX 3080 Laptop (16 GB) is enough for a first DiT-S run on 256×256 with pre-computed
  VAE latents and DINOv2 tokens.

## 1. Server

| | |
|---|---|
| OS | Ubuntu 22.04.5 LTS, kernel 6.8 |
| CPU | Intel i9-11900H, 8 cores / 16 threads |
| RAM | 31 GiB (+2 GiB swap) |
| Disk | single 938 GB NVMe `/` (`~/dataset` is on it), ~540 GB free after this phase |
| GPU | **NVIDIA GeForce RTX 3080 Laptop GPU, 16 GB VRAM**, 90 W cap, driver 595.99.02, CUDA (driver) 13.2; no CUDA toolkit / nvcc |
| Python | system 3.10.12 with pip; **no `python3-venv`** (needs sudo); no conda on PATH (`~/miniconda3` is empty); no ffmpeg |
| Network | Wi-Fi, ~2–3 MB/s from Hugging Face |

Without sudo: `uv` installed from PyPI into `~/RobotsRealityView/tools/uv`, which provides a
**Python 3.10** venv at `~/RobotsRealityView/.venv` (3.10 because the prebuilt gsplat wheels
are cp310 only). Installed: torch 2.4.1+cu124 (CUDA OK), gsplat 1.5.3+pt24cu124, numpy, zarr 2,
opencv, plyfile, matplotlib, imageio-ffmpeg (provides ffmpeg). Recreate with
`bash ~/RobotsRealityView/logs/setup_env.sh`.

Server layout (everything we create lives in `~/RobotsRealityView`):

```
~/dataset/grand_tour/2024-11-04-10-57-34/   raw mission (read-only; we only ADDED images/ + point_cloud_maps/)
~/RobotsRealityView/                        code (synced copy of this repo)
    .venv/  tools/  .uv-cache/              environment
    extracted/2024-11-04-10-57-34/data/     all data/*.tar < 400 MB extracted (697 MB of zarr)
    extracted/2024-11-04-10-57-34/images/   472 JPEGs per HDR camera (first 300 + every 25th), 0.5 GB
    outputs/                                previews (§9)
    logs/                                   download_phase0.sh, setup_env.sh + logs
```

## 2. Mission folder structure

```
2024-11-04-10-57-34/                 16 GB as first downloaded, 21 GB now
├── data/          12 GB   49 × <topic>.tar  — each one zarr v2 group (+ .zgroup at the root)
├── metadata/     276 KB   67 × <topic>.yaml (+ <cam>_caminfo.yaml) — frame ids, static tf, intrinsics
├── splats/       3.5 GB   12 slices × {transforms.json, splatfacto/{splat.ply, config.yml,
│                          dataparser_transforms.json}, mesh.ply, mesh_filled_decimated.ply}
├── images/       (added)  hdr_front.tar 1.43 GB, hdr_left.tar 1.71 GB, hdr_right.tar 1.79 GB
└── point_cloud_maps/ (added) 2024-11-04-10-57-34_dlio.ply 356 MB
```

Still on HF, not downloaded: `images/` for the 5 Alphasense cameras (~4.9 GB), 6 RealSense depth
cameras (~3.9 GB) and the ZED2i (~17 GB, of which depth + confidence are 13 GB).

### `data/` – zarr topics

Each tar holds one zarr group `<topic>/`: arrays chunked and blosc-lz4 compressed, always
with `timestamp` (float64 UNIX s) and `sequence_id`, plus `.zattrs` (description, frame id,
calibration). Full table: `outputs/data_inventory.md` (`scripts/inventory_data.py`).

| group | content | rate | n |
|---|---|---|---|
| `hdr_front/left/right` | **timestamps only** (images in `images/`); camera_info + tf in `.zattrs` | 10 Hz | 4,596 |
| `alphasense_*` (5) | timestamps only (1440×1080; front_left/right mono, others colour) | 10 Hz | ~4,691 |
| `depth_camera_*` (6) | timestamps only (RealSense D435i 848×480 on the ANYmal body, incl. **rear**) | 15 Hz | ~7,080 |
| `zed2i_*` | timestamps only (stereo 1920×1080, depth, confidence; mounted upside down) | 15 Hz | 6,799 |
| `dlio_map_odometry` | `pose_pos`, `pose_orien` (xyzw), `twist_*`, covs: LiDAR-inertial odometry, **pose of `hesai_lidar` in `dlio_map`** | 10 Hz | 4,682 |
| `dlio_tf` | same as tf (`translation`, `rotation`) | 100 Hz | 51,714 |
| `anymal_state_odometry` | leg-inertial odometry, **pose of `base` in `odom`** | 20 Hz | 9,405 |
| `anymal_state_state_estimator` | robot state: pose, twist, 12× joint pos/vel/acc/effort, 4 feet contact + wrench | 400 Hz | 188,702 |
| `anymal_state_actuator` | 12 actuators × command/state | 400 Hz | 188,347 |
| `anymal_command_twist` | operator velocity command | 10 Hz | 3,375 |
| `cpt7_ie_tc_odometry` / `_tf` | Novatel GNSS/INS, tightly coupled, post-processed (best). **Pose of `box_base` in `enu_origin`** | 200 Hz | 94,001 |
| `cpt7_ie_rt_odometry` / `_tf` | same, real-time PPP (lower precision) | 200 Hz | 94,001 |
| `gnss_raw_cpt7_ie_*`, `navsatfix_cpt7_ie_tc` | ECEF / lat-lon-alt + std | 200 Hz | 94,001 |
| `prism_position` | Leica MS60 total-station prism position (ground truth, 372 s of the mission) | ~23 Hz | 4,359 |
| `*_imu` (adis, alphasense, anymal, ap20, cpt7, livox, stim320) | ang_vel, lin_acc, orien (+ covs) | 100–500 Hz | |
| `anymal_state_battery` | battery telemetry | 10 Hz | 4,618 |
| `zed2i_vio_map` | ZED VIO poses | 15 Hz | 6,797 |
| `hesai_points(_undistorted)`, `dlio_hesai_points_undistorted` | Hesai XT32 scans, 2.5 GB each | 10 Hz | not extracted |
| `livox_points(_undistorted)` | Livox Mid-360 scans, 741 MB each | | not extracted |
| `velodyne_points(_undistorted)` | Velodyne VLP-16 (on ANYmal), 1.1 GB each | | not extracted |
| `tf` | no arrays; static tf in `.zattrs` (= `metadata/tf.yaml`) | | |

### `images/`

`images/<cam>.tar` → `<cam>/NNNNNN.jpeg`, where **NNNNNN = row index into `data/<cam>/timestamp`**.
HDR: 4,596 JPEGs per camera (verified: tar sizes match HF, all 4,596 present), 1920×1280,
~310–390 KB each. Read directly from the tar (`realityview.images.ImageReader` indexes the members),
so a full extraction isn't needed (it would be ~5 GB).

Licence plates appear pixelated in the images (dataset-side anonymization).

### `metadata/`

- `<cam>_caminfo.yaml`: ROS `CameraInfo` (`K`, `D`, `P`, `R`, `distortion_model`, size).
- `<topic>.yaml`: `frame_id`, `topic`, and for sensors the static `transform`
  (`base_frame_id`, `child_frame_id`, translation, quaternion).
- `tf.yaml`: all static extrinsics. Parents are `base` (ANYmal body) or `box_base` (Boxi payload);
  `box_base` itself is given relative to `base`.

## 3. Cameras, calibration, sync

| camera | resolution | model | fx, fy | cx, cy | looks (in `base`) |
|---|---|---|---|---|---|
| hdr_front | 1920×1280 | **equidistant (fisheye)**, 4 coeffs | 984.4, 983.8 | 952.4, 638.6 | +x (forward) |
| hdr_left | 1920×1280 | equidistant | 989.5, 989.5 | 941.6, 638.6 | +y, 10° backwards |
| hdr_right | 1920×1280 | equidistant | 984.9, 984.5 | 946.7, 637.0 | −y, 10° backwards |

TierIV C1, 120 dB HDR, colour, 10 Hz, ~120° HFoV. Together they cover roughly 300° around the
robot; directly behind it is blind (only the low-res RealSense depth cameras look backwards).

- **Intrinsics:** `metadata/<cam>_caminfo.yaml` (also in `data/<cam>/.zattrs`). `equidistant` =
  OpenCV fisheye model → `cv2.fisheye.undistortImage`.
- **Extrinsics:** `metadata/tf.yaml`. ⚠️ Each entry with `base_frame_id: P`, `child_frame_id: C` is
  **`T_C_P` (maps parent coordinates into the child frame)**, the inverse of the usual ROS
  reading. Proof: only with this reading does hdr_front look along base +x with image-down = base
  −z, and DLIO + extrinsics reproduce the splat camera poses exactly (§4).
  `realityview.grandtour.static_tf(cam)` handles it and returns `T_base_cam`
  (camera = ROS optical frame: x right, y down, z forward).
  hdr_front sits at (0.45, 0.01, 0.18) m in `base`.
- **Sync:** HDR front/left/right are hardware-triggered: **identical timestamps for all 4,596
  frames**. HDR covers 459.5 s; the other sensors ~470 s (HDR stops ~10 s early).

## 4. Poses over time

`scripts/check_frames.py` predicts the hdr_front pose from each odometry topic + extrinsics and
compares it with the splat `transforms.json` cameras (after fitting one rigid transform per slice):

| topic | pose of body | world frame | match to splat cameras |
|---|---|---|---|
| `dlio_map_odometry` | `hesai_lidar` | `dlio_map` | **exact: 0.000 m, 0.00°** |
| `cpt7_ie_tc_odometry` | `box_base` | `enu_origin` | 2.4 cm, 1.4° |
| `anymal_state_odometry` | `base` | `odom` | 13 cm, 2.4° (leg odometry drift) |

**The splat world frame = `dlio_map` rotated 180° about x** (`diag(1,−1,−1)`, no translation): the
same for all 12 slices. So the splat world is **z-down**.

Recipe for the robot pose in splat coordinates at any time t:

```
T_splat_base(t) = T_SPLAT_DLIO @ dlio.at(t) @ inv(static_tf("hesai_lidar"))
```

Trajectory: **267 m in 468 s** (0.57 m/s mean): a loop, then two out-and-back branches, ending near
the start (`outputs/trajectory.png`).

![trajectory](assets/trajectory.png)

## 5. Splats

12 slices (`splats/<8-hex id>/`), 0.5–1.1 M Gaussians each, 120–260 MB per `splat.ply`.

| file | format |
|---|---|
| `splatfacto/splat.ply` | INRIA-3DGS PLY from nerfstudio 1.1.5 `splatfacto`: `x y z`, `nx ny nz`, `f_dc_0..2`, `f_rest_0..44` (**SH degree 3**), `opacity` (logit), `scale_0..2` (log), `rot_0..3` (wxyz) |
| `splatfacto/dataparser_transforms.json` | `transform` (3×4) + `scale`. **The PLY is in nerfstudio's normalized space:** `p_ns = scale · (T · p_world)`, scale ≈ 0.16 |
| `splatfacto/config.yml` | nerfstudio TrainerConfig (30k iterations, bilateral grid, camera optimization) |
| `transforms.json` | nerfstudio dataset: per frame `file_path` (`../../rgb/hdr_*_NNNNN.png`), `transform_matrix` (cam→world, **OpenGL** convention, splat world), **pinhole intrinsics fl≈555.8, cx 946.9, cy 638.6, 1920×1280, no distortion**, `timestamp` `"sec_nsec"`, `mask_path` |
| `mesh.ply` | Open3D triangle mesh with vertex colours (~1.7 M verts, 3.3 M faces) |
| `mesh_filled_decimated.ply` | hole-filled, decimated mesh (~1.5 MB) |

- Splats were trained on images **undistorted to a pinhole with f≈556 px** (native fisheye f≈984).
  The `rgb/`, `mask/` folders that `file_path` refers to are **not shipped**. The masks hide the
  robot's own body/legs, so the splats contain **no robot**.
- Every slice uses all three HDR cameras, about every 2nd–3rd frame of the passes through its area.
- Slices are **spatial**: each covers a 20–95 m region around its camera path. A slice can include
  several passes (e.g. `8b04c83f` spans 390 s because the robot comes back there).
- Median Gaussian size 1.6–3.3 cm; mean opacity 0.72–0.82.
- **Loading / rendering:** `realityview.splats.load_gaussians()` (+ `to_world()` for metric
  coordinates). `scripts/render_splat_chase.py` renders with gsplat by moving the *camera* into
  the normalized space (keeps SH view-dependence exact). The convention test confirms
  `transform_matrix` is OpenGL (19.2 dB vs 12.1 dB with OpenCV).

| slice | Gaussians | front frames | time span |
|---|---|---|---|
| 0076f2b9 | 776 k | 198 | 20 s |
| 108aaab1 | 816 k | 240 | 59 s |
| 1148c086 | 818 k | 209 | 23 s |
| 12cc14e8 | 746 k | 244 | 86 s |
| 4201855b | 656 k | 267 | 94 s |
| 47d68869 | 1,090 k | 111 | 11 s |
| 895d56fe | 845 k | 272 | 62 s |
| 8b04c83f | 739 k | 272 | 390 s |
| b664e18f | 863 k | 153 | 82 s |
| cca4b2ef | 609 k | 374 | 362 s |
| d990c74d | 1,023 k | 109 | 14 s |
| f1c49b5f | 511 k | 374 | 136 s |

### `point_cloud_maps/2024-11-04-10-57-34_dlio.ply`

PCL binary PLY, **22.3 M points, fields `x y z intensity` only: no colour.** Presumably in
`dlio_map` (by its name; not yet verified).

## 6. Broken, missing, surprising

1. **Images were missing** from the original download (HF splits each camera into
   `data/<cam>.tar` = timestamps and `images/<cam>.tar` = JPEGs). Fixed for the HDR cameras.
2. `point_cloud_maps/` was also missing. Fixed.
3. **`tf.yaml` extrinsics are `T_child_parent`**, the opposite of the ROS reading. Reading them
   the ROS way makes the front camera look sideways. This is the most likely bug for anyone using this data.
4. Each odometry topic refers to a **different body frame** (hesai_lidar / box_base / base) and
   the topic YAML doesn't say which; found empirically (§4).
5. Splat PLYs are in nerfstudio-**normalized** coordinates; the splat world is **z-down**
   (dlio_map rotated 180° about x).
6. Splat training intrinsics (pinhole f≈556) ≠ raw calibration (fisheye f≈984): undistort real
   images to that K before comparing with renders.
7. People moving through the scene (operator, total-station crew, pedestrians, a car) appear in
   the inputs, but only as smeared ghosts or not at all in the static splats.
8. Strong sun flare in some frames (contact sheet, rows 5–6).
9. HDR stops ~10 s before the other sensors.
10. Server: no `python3-venv`, ffmpeg, CUDA toolkit; worked around without sudo. Prebuilt gsplat
    wheels need Python 3.10 (the source package from PyPI needs nvcc).

## 7. Splat teacher render test

`scripts/render_splat_chase.py --slice <id> [--video]`:

**Validation at a real training camera** (real image undistorted to the training K | splat render | 2× abs diff):

![validation](assets/splat_895d56fe_validation.jpg)

PSNR (whole valid image, 480×320): 895d56fe **19.2 dB**, cca4b2ef **20.5 dB**, 12cc14e8 **20.6 dB**,
d990c74d **23.9 dB**. The geometry and appearance of buildings, road and vegetation match well. Most of
the error comes from (a) the robot's own shadow/legs region (masked during training → garbage
there), (b) a global exposure/colour offset (probably because training used a per-image bilateral grid
for colour correction (see `config.yml`), which isn't part of the exported PLY), and (c) thin high-frequency edges.

**Chase camera** (3 m behind, 1.5 m above, looking 1.5 m ahead, 90° FoV, 512²; orange box =
robot placeholder). Left: real front camera at the same time.

![chase 895d56fe](assets/splat_895d56fe_chase.jpg)
![chase cca4b2ef](assets/splat_cca4b2ef_chase.jpg)
![chase d990c74d](assets/splat_d990c74d_chase.jpg)

Assessment:

- ✅ Near field (road, kerbs, walls, hedges, the ground around the robot) is sharp and
  geometrically consistent. This is what matters most for teleoperation.
- ✅ Temporally stable: the scene is static, so consecutive targets are consistent
  (`outputs/splat_895d56fe_chase.mp4`).
- ⚠️ **Sky** is modelled with blobby floaters (blue smears); mountains and far buildings are blurry or stretched.
- ⚠️ Areas the cameras never saw (directly behind the robot, the ground under it, the backs of
  objects) show holes or smears. A chase camera *behind* the robot sees these first.
- ⚠️ No robot in the splats: draw it from the URDF + joint states (`anymal_state_state_estimator`
  has all 12 joint angles at 400 Hz).
- ⚠️ Dynamic objects are missing or ghosted: the input shows a person that the target doesn't.

Overall: **good enough as a first-generation teacher** for 256×256 targets, with sky and
low-confidence regions masked or down-weighted in the loss.

## 8. Training-target options

| option | feasible? | target quality | pairs / mission | effort |
|---|---|---|---|---|
| **1. Splat teacher** | ✅ yes, validated | good near field, weak sky/far/unseen; static scene, no robot | **4,596** frames (all frames have a slice within 1.5 m), × K chase viewpoints with augmentation | low: renderer works; a 272-frame chase video renders in well under a minute |
| 2. Coloured LiDAR map | possible | worse: 22 M points without colour → must be coloured by projecting HDR images; sparse far away, holes, no view-dependence; point-splat look | same 4,596 | medium |
| 3. Held-out real camera | ✅ trivially | **real** ground truth | 4,596 (× 3 if each camera is held out in turn) | lowest |

Recommendation: **use option 1 for the main model and option 3 as a sanity/pre-training task**
(same architecture, real targets, catches bugs in conditioning and the warm-start loop). Option 2 isn't
worth it while the splats are available.

Data volume: 4.6 k pairs from one 7.7-minute mission is far too few to train a generative
model without overfitting. GrandTour has many missions with the same splat format, so plan to add
**5–10 more missions** (≈ 5 GB HDR images + 3.5 GB splats + ~1 GB other data each).

## 9. Outputs (on the server)

All in `~/RobotsRealityView/outputs/` on `192.168.100.2`:

| file | what |
|---|---|
| `contact_sheet.jpg` | 6 timestamps × (left, front, right) |
| `hdr_preview.mp4` | first 30 s, three HDR cameras side by side, 10 fps |
| `trajectory.png` | DLIO top-down trajectory + splat coverage per slice |
| `splat_<id>_validation.jpg` | real vs splat render at a training camera |
| `splat_<id>_chase.jpg` | front camera vs chase-camera render (slices 895d56fe, cca4b2ef, 12cc14e8, d990c74d) |
| `splat_895d56fe_chase.mp4` | chase-camera render over all training frames of one slice (≈2.3× real time) |
| `splat_slices.json` | per-slice stats |
| `check_frames.txt` | camera sync + pose-source check |
| `data_inventory.md` | every zarr topic with fields and rates |

## 10. Next step towards the first training run

**Step 1: target dataset builder** (`scripts/build_targets.py`), per mission:

1. For every HDR frame t: robot pose `T_splat_base(t)` from DLIO (§4); pick the slice whose
   training cameras are nearest.
2. Inputs: the three HDR images, undistorted (fisheye → pinhole or cylindrical) or simply resized
   raw fisheye, at 224 px for DINOv2.
3. Target: gsplat chase render at 256×256 (fixed offset: 3 m back, 1.5 m up, gravity-aligned, 90°
   FoV), plus **alpha and depth** to build a validity/confidence mask (sky = far depth, holes = low
   alpha). Optionally K = 3–5 jittered viewpoints per frame for augmentation, with the offset as a
   conditioning input.
4. Robot overlay: later (URDF render); for the first run, mask a box around the robot in the loss.
5. Store as shards (e.g. webdataset or one `.npz` per chunk). Also **pre-compute** DINOv2 tokens
   and SD-VAE latents, so training never runs the frozen encoders.

**Step 2: sanity task:** the same pipeline with target = held-out `hdr_right` (option 3).

**Step 3: first model:**

| part | choice |
|---|---|
| libraries | PyTorch 2.4, `timm` (DINOv2 ViT-S/14 `vit_small_patch14_dinov2`), `diffusers` (`AutoencoderKL` `stabilityai/sd-vae-ft-mse`, DDPM/flow schedulers), `gsplat` (targets only), `webdataset`, `accelerate` (bf16) |
| encoder | DINOv2 ViT-S/14 frozen, 224×224 per camera → 3 × 256 tokens × 384 dims (+ camera-ID embedding) |
| latent | SD-VAE, 256×256 → 32×32×4 |
| generator | **DiT-S/2** (12 blocks, width 384, 6 heads, ~33 M params) with cross-attention to the 768 camera tokens; previous-frame latent concatenated as extra input channels (noise-augmented, Diffusion-Forcing style) |
| objective | v-prediction or rectified flow, masked loss (validity mask), CFG dropout of the camera tokens |
| inference | warm start from the previous output + partial noise, 2–4 denoising steps |

**Is the GPU enough?** Yes, for this size. Measured later with `scripts/bench_dit.py`
(see [01-chase-dataset-and-model.md](01-chase-dataset-and-model.md)): DiT-S/2 (40 M) at batch 64
in bf16 needs 6.9 GB and runs **3.1 steps/s (~200 images/s)**, so 100 k steps take ~9 h.
DiT-B/2 (151 M) fits at batch 64 (14.5 GB) at ~83 images/s. The bottleneck is **data**, not
compute: add missions before scaling up the model.
