# 02 – Training setup (single-mission sanity run)

Everything here is implemented and was run on 2026-11-29. Numbers are labelled **measured**
(run on the server) or **estimate**.

## 1. Data split: temporal separation

`scripts/make_split.py` → `datasets/chase_v0/<mission>/split.json`

- **Rule:** validation is **one contiguous time window** (20 % of the mission). Frames within
  **10 s** before or after that window are dropped from both sets. The window is chosen,
  among all candidates, to minimise spatial revisits.
- The old rule (every 5th 30-second block) is no longer used: neighbouring blocks touched, so
  frames 0.1 s apart could end up in train and val.
- **Measured checks** (2024-11-04-10-57-34):

| | |
|---|---|
| train / val / excluded | 3,478 / 919 / 199 frames |
| val window | 75.0 s – 166.8 s of the mission |
| min time between any val and any train frame | **10.0 s** (asserted in code) |
| val frames with a train frame < 2 m away and heading within ±45° | **0 %** |

- With more missions, validation will be **whole held-out missions** (stronger: new places,
  light, people).

## 2. How calibration and the virtual camera enter the model

All geometry is expressed in the robot **`base` frame**, as per-token **ray embeddings**
(`src/realityview/model/rays.py`):

| what | representation | where it enters |
|---|---|---|
| input camera intrinsics (fisheye K, D) + extrinsics (T_base_cam) | for each of the 22×15 DINOv2 patch tokens per camera: the unit direction of the viewing ray through the patch centre (`cv2.fisheye.undistortPoints`, rotated into `base`) | `Linear(3→384)` added to the token, plus a learned camera-ID embedding → keys/values of cross-attention |
| virtual chase camera intrinsics + pose (`T_base_chase`) | for each of the 16×16 DiT tokens: Plücker ray `(d, o × d)` of the ray through the token centre, in `base` | `Linear(6→384)` added to the DiT token embedding |

- `T_base_chase = inv(T_splat_base) @ T_splat_chase` changes every frame: the chase camera is
  gravity-aligned and yaw-smoothed, so it carries the robot's roll/pitch and its short-term yaw
  wobble. On the robot these come from the state estimator (IMU), so they are legitimate inputs.
- Because the model sees rays rather than a camera ID only, it can (a) handle small calibration
  differences between missions and (b) later be asked for other chase viewpoints.
- Unit-tested on real data: front centre ray ≈ +x, left ≈ +y, right ≈ −y, chase centre ray
  points forward and down (`tests/test_masked_loss.py`).

## 3. Loss mask in latent space

`latent_loss_weight` in `scripts/precompute_features.py`, applied in
`masked_flow_loss` (`src/realityview/model/diffusion.py`).

- One latent cell = 8×8 target pixels. A cell is **excluded** if
  - any pixel of it is inside the robot box after dilating the robot mask by 8 px (the VAE's
    receptive field mixes in neighbouring pixels), or
  - its mean splat alpha is < 0.5 (empty / unseen render).
- Measured: 5.5 % of latent cells excluded on average.
- Loss = Σ w·(v̂ − v)² / (Σ w · 4 channels). Masked cells contribute **exactly zero loss and
  zero gradient**.
- **Verified by tests** (all pass on the server): synthetic robot → all overlapping cells masked;
  gradient is exactly 0 inside the mask; changing the prediction inside the mask does not change
  the loss; on real data, no robot pixel lies inside an unmasked latent cell (every 97th frame
  checked).
- Evaluation uses the same mask: masked pixels are copied from the target into the prediction
  before PSNR/SSIM/LPIPS.

## 4. Diffusion objective, noise schedule, temporal conditioning, warm start

| | |
|---|---|
| latent | SD-VAE (`sd-vae-ft-mse`) posterior mean × 0.18215, then divided by its dataset std (0.748) → unit variance |
| objective | **rectified flow**: `z_t = (1−t)·z₀ + t·ε`, the model predicts the velocity `v = ε − z₀` |
| training t | **logit-normal(0, 1)** (more weight on mid noise levels, as in SD3) |
| sampler | Euler integration of dz/dt = v from `t_start` to 0 in equal steps |
| temporal input | previous-frame latent concatenated to `z_t` as 4 extra input channels |
| temporal noise augmentation (Diffusion-Forcing style) | previous latent corrupted to `(1−τ)·z_prev + τ·ε'`, **τ ~ U(0, 0.6)** in training; τ is given to the model (sinusoidal embedding → adaLN, like t) |
| previous-frame stride | k ∈ {1, 2, 3} frames back, random per step (robust to dropped frames) |
| no-history case | with p = 0.15, or at a sequence start, τ = 1 (pure noise = no information) |
| **cold start** (first frame) | `t_start = 1`, z = ε, 20 Euler steps, τ = 1 |
| **warm start** (every next frame) | `t_start = 0.5`, `z = 0.5·z_prev_out + 0.5·ε` (the model's own previous output, not ground truth), **3 Euler steps**, previous-frame input = prev output noised to τ = 0.1 |

Why the noise augmentation: at inference the previous frame is the model's own (imperfect)
output; training on noised ground truth teaches the model not to trust the history blindly, so
errors don't accumulate frame by frame.

## 5. Model and optimisation

| | |
|---|---|
| model | ChaseDiT-S/2: 12 blocks, width 384, 6 heads, **39.9 M params** (measured); self-attention over 256 latent tokens, cross-attention to 3 × 330 camera tokens, adaLN-Zero |
| frozen | DINOv2 ViT-S/14 (308×210 per camera), SD-VAE |
| optimiser | AdamW, lr 1e-4, betas (0.9, 0.99), wd 0.01, 500 warm-up steps, cosine to 10 %, grad-clip 1.0 |
| batch / precision | 64, bf16 autocast, TF32 |
| EMA | 0.999, used for all evaluation and checkpoints |
| data loading | all features resident on the GPU (3.4 GB) |
| sanity run | 15,000 steps ≈ 276 epochs over 3,478 frames |

## 6. Logging, evaluation, checkpoints

`runs/<name>/`: `metrics.jsonl` + TensorBoard (`tb/`), `samples/`, `checkpoints/`.

- every 50 steps: train loss, grad norm, lr, steps/s, GPU memory
- every 1,000 steps (EMA weights):
  - **eval loss** on 512 train and 512 val frames, fixed noise and t ∈ {0.1, 0.3, 0.5, 0.7, 0.9},
    with and without the previous frame (train vs val gap = overfitting)
  - **cold**: 48 val frames, 20 steps from noise → PSNR / SSIM / LPIPS (AlexNet)
  - **warm**: sequential rollout over an 8 s contiguous val clip, each frame warm-started from
    the model's previous output → PSNR / SSIM / LPIPS, plus **flicker** (mean abs change between
    consecutive frames, compared with the target's own flicker)
  - image grids `samples/step_*_{cold,warm}.jpg`
  - checkpoints `last.pt`, `best.pt` (by warm LPIPS), and `step_*.pt` every 5,000 steps
- at the end: `samples/val_rollout.mp4` (30 s val clip, target | prediction)
- **reference rows (measured once):**

| reference | PSNR | SSIM | LPIPS ↓ |
|---|---|---|---|
| VAE reconstruction of the target (ceiling for any latent model) | 25.8 dB | 0.701 | 0.080 |
| mean training image (floor) | 15.7 dB | 0.449 | 0.783 |

## 7. Measured speed (RTX 3080 Laptop, 16 GB, 90 W)

Training (`train_dit.py`): **2.74 steps/s** at batch 64 (175 images/s), 11.6 GB GPU memory incl.
all data, GPU at 100 % utilisation and its 90 W power cap. Evaluation pass: ~28 s.

End-to-end inference, batch 1, from 3 raw 1920×1280 frames to a 256×256 image
(`scripts/bench_latency.py`, median of 200, measured):

| variant | total | upload | resize + DINOv2 + ctx | DiT | VAE decode |
|---|---|---|---|---|---|
| warm, 1 step | 58.2 ms (17 fps) | 3.1 | 6.8 | 8.0 | 40.1 |
| warm, 2 steps | 65.5 ms (15 fps) | 3.1 | 6.8 | 15.9 | 39.6 |
| **warm, 3 steps** | **73.2 ms (14 fps)** | 3.1 | 6.8 | 23.9 | 39.1 |
| warm, 4 steps | 80.9 ms (12 fps) | 3.1 | 6.9 | 31.9 | 38.8 |
| cold, 20 steps | 207.4 ms (5 fps) | 3.1 | 6.9 | 158.9 | 38.4 |

- The cameras run at 10 Hz (100 ms), so warm start with ≤ 4 steps is real-time on this laptop GPU.
- The **SD-VAE decoder is the bottleneck** (~39 ms). A tiny distilled decoder (e.g. TAESD) is the
  obvious next optimisation (estimate: a few ms).
- Not yet tried: CUDA graphs / `torch.compile`, which would cut the per-step overhead of the DiT.
- JPEG decoding is excluded (a live camera delivers raw frames).
