# 01 – Chase-camera dataset (`chase_v0`) and model plan

Built 2026-11-29 from mission `2024-11-04-10-57-34` with `scripts/build_chase_dataset.py`
(≈2 min on the server).

## 1. What one sample is

| | content | used by the model at inference? |
|---|---|---|
| **input** | 3 real HDR images (left / front / right) at time t, raw fisheye, 512×341 JPEG | ✅ yes, the only input |
| **target** | splat render from a virtual chase camera 3 m behind, 1.5 m above the robot, looking 1.5 m ahead, 90° FoV, 256×256 PNG | ❌ only the training signal |
| aux | depth [m] (float16), alpha (uint8), robot mask (uint8) | ❌ for loss masking / analysis |
| meta | timestamp, split, splat slice, distance to the slice's cameras, robot pose, chase-camera pose | ❌ |

The chase camera is **gravity-aligned and smoothed** (yaw smoothed over σ = 0.5 s, position over
σ = 0.3 s), so it doesn't shake with the gait. This is the stable view we want the model to learn.

![samples](assets/chase_v0_samples.jpg)

_Rows: left | front | right inputs | chase target (orange = where the robot is; the splats
contain no robot). Images derived from GrandTour (CC BY-SA 4.0)._

## 2. Numbers

| | |
|---|---|
| frames | **4,596** (all HDR frames of the mission) |
| split | **3,696 train / 900 val**: 30 s time blocks, every 5th block = val. Places the robot revisits appear in both, so val is optimistic |
| size | 1.9 GB |
| distance robot → nearest splat training camera | median 0.18 m, max 0.73 m: every target is inside well-observed splat coverage |
| render coverage (alpha) | ≥ 0.987 for 95 % of frames: almost no empty pixels |

## 3. Layout

```
datasets/chase_v0/<mission>/
  inputs/{hdr_left,hdr_front,hdr_right}/NNNNNN.jpg   512×341 raw fisheye
  target/rgb/NNNNNN.png                              256×256
  target/aux/NNNNNN.npz                              depth (f16, m), alpha (u8), robot_mask (u8)
  meta.jsonl                                         one line per frame
  info.json                                          intrinsics (scaled K, D) + extrinsics of inputs,
                                                     chase K, offsets, smoothing, split rule, code version
  previews/samples.jpg, previews/front_vs_chase.mp4
```

`NNNNNN` = HDR frame index (row in `data/hdr_front/timestamp`). Poses are in the splat world
(z down, metres), camera-to-world with OpenCV camera axes.

## 4. Known limitations of the targets

- Static scene: people and cars moving through the inputs are missing or ghosted in the targets.
- Sky and far-away mountains are blobby; areas never seen by the cameras (behind and under the
  robot) are smeared → down-weight with depth/alpha masks.
- No robot → mask its region in the loss for now (`robot_mask`), draw the URDF model later.
- Colour/exposure of the splat differs slightly from the real cameras.
- Only one 7.7-minute mission: too small for a generative model. More missions are needed.

## 5. Model

```
3 HDR images ──► DINOv2 ViT-S/14 (frozen) ──► 3 × 256 tokens × 384  ─┐ cross-attention
                                                                     ▼
previous output latent (+noise) ──┐                         ┌──────────────┐
noisy target latent  z_t ─────────┴─► concat ──► patchify ─►│ DiT-S/2      │─► velocity ─► z_0
timestep t ──────────────────────────────────────────────►  │ 12 blocks    │
                                                            └──────────────┘
z_0 (4×32×32) ──► SD-VAE decoder (frozen) ──► 256×256 chase image
```

| part | choice | trained? |
|---|---|---|
| image encoder | DINOv2 ViT-S/14 (`timm`: `vit_small_patch14_dinov2`), 224×224 per camera | frozen |
| latent space | Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`), 256×256 ↔ 4×32×32 | frozen |
| generator | `ChaseDiT` (`src/realityview/model/dit.py`): DiT-S/2, 12 blocks, width 384, 6 heads, adaLN-Zero for time, cross-attention to camera tokens, previous latent concatenated → **40 M params** | ✅ only this |
| objective | rectified flow (predict noise − data), loss masked by robot mask / low-alpha / sky | |
| temporal | training: previous-frame latent with random noise level (Diffusion-Forcing style) and random dropout; inference: start from previous output + partial noise, 2–4 steps | |

Because the encoder and the VAE are frozen, their outputs are **pre-computed once** per frame;
training then only reads small tensors (≈ 0.6 MB of DINOv2 tokens + 16 KB latent per frame).

## 6. Measured speed (RTX 3080 Laptop, 16 GB, bf16, `scripts/bench_dit.py`)

| model | params | batch | steps/s | images/s | peak memory |
|---|---|---|---|---|---|
| DiT-S/2 | 40 M | 32 | 5.9 | 190 | 3.9 GB |
| **DiT-S/2** | 40 M | **64** | **3.1** | **201** | **6.9 GB** |
| DiT-S/2 | 40 M | 128 | 1.6 | 206 | 13.1 GB |
| DiT-B/2 | 151 M | 32 | 2.5 | 79 | 8.7 GB |
| DiT-B/2 | 151 M | 64 | 1.3 | 83 | 14.5 GB |
| DiT-B/2 | 151 M | 128 | out of memory | | |

One denoising step at batch 1 takes **~6 ms** (S or B; launch-bound).

## 7. Time budget

| step | estimate |
|---|---|
| pre-compute DINOv2 tokens + VAE latents (one mission) | a few minutes (not measured yet) |
| **first run, one mission**, DiT-S, batch 64, ~15 k steps (≈ 260 epochs) | **~1.5 h**, an overfitting/sanity check |
| sanity task (predict held-out right camera), same setup | ~1.5 h |
| real run on ~10 missions (~45 k frames), DiT-S, 100 k steps | **~9 h** (overnight) |
| same with DiT-B | ~22 h |
| inference per frame: 3× DINOv2 + 3 DiT steps + VAE decode | estimated ~30–50 ms → real time at the 10 Hz camera rate |

Training time is not the bottleneck on this GPU; **data is**. With one mission the model will
memorize the route. The next step is to download more GrandTour missions (each ≈ 5 GB images +
3.5 GB splats + ~1 GB poses) and build the same dataset for each.
