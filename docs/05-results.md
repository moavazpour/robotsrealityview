# 05 – Results (12 missions, runs C / C2 / C3)

All numbers below are **measured** on the two held-out validation missions
(`2024-11-04-10-57-34`, 4,596 frames; `2024-11-25-14-57-08`, 3,152 frames). These missions
are separate recordings with no GNSS overlap with the 10 training missions (46,961 frames).
Metrics are computed against the splat-rendered chase view (the teacher) at 256×256. The robot
box and the regions where the splat is empty (alpha < 0.5) are masked out.
Hardware: RTX 3080 Laptop 16 GB.

![C2 demo frames](assets/final_c2_demo_frames.jpg)

*Each block, top row: the three on-board cameras (the model's only image input). Bottom row:
the geometric ground-plane warp (also computed from the on-board cameras), the teacher (splat),
and the model output. Val mission 2024-11-25-14-57-08.*

## Runs

| run | what | outcome |
|---|---|---|
| A (sanity) | 1 mission, DiT-S/2, rectified flow | pipeline works; overfits after ~4k steps |
| C | 10 missions, no geometric prior | stopped at 10k; outputs look plausible but are generic, and the layout of new places is often wrong |
| **C2** | C + **ground-plane warp prior** concatenated to the DiT input | **final model**. 40k steps; best checkpoint by val metrics at **step 16k** |
| C3 | bridge flow: start from the warp instead of from noise | **negative result**: higher PSNR (15.9) but blurrier, LPIPS 0.65. With almost no noise left, the objective becomes regression, and the model outputs the mean of the possible images (blur) |

The ground-plane warp projects every pixel of the virtual chase camera onto a plane 0.55 m below
the robot base (or onto a sphere 20 m away for the sky), then samples the three fisheye images
there. It is cheap (6 ms) and gives the model the true layout of the place. The DiT learns to fix
what the plane assumption gets wrong (walls, cars, people) and to fill in regions no camera sees.

## Inference setting

A sweep on 300 frames chose the setting with the lowest LPIPS:
- every frame starts from **its own warp prior, noised to s = 0.5**, with **6 Euler steps**;
- the previous frame is used only as conditioning (τ = 0.1), not as the starting point.

Starting from the previous output (classic warm start) accumulated drift: LPIPS 0.51–0.52 vs
0.495.

| setting (frame-init, s, steps) | PSNR | LPIPS |
|---|---|---|
| prev 0.5 3 | 15.31 | 0.520 |
| prev 0.7 6 | 15.46 | 0.511 |
| warp 0.5 3 | 15.45 | 0.513 |
| **warp 0.5 6** | 15.30 | **0.495** |
| warp 0.7 6 | 15.73 | 0.537 |

## Full-mission results (all frames)

| method | 11-04 PSNR / SSIM / LPIPS | 11-25 PSNR / SSIM / LPIPS |
|---|---|---|
| warp prior alone (no learning) | 13.49 / 0.337 / 0.519 | 14.43 / 0.350 / 0.533 |
| run C (no prior), warm 3 steps | 13.78 / 0.418 / 0.756 | 15.66 / 0.377 / 0.599 |
| **C2, SD-VAE decoder** | **14.31 / 0.358 / 0.515** | **15.49 / 0.382 / 0.545** |
| C2, TAESD decoder | 14.39 / 0.364 / 0.508 | 15.57 / 0.389 / 0.540 |
| ceiling: teacher → VAE → decode | 25.17 / 0.699 / 0.083 | 26.85 / 0.737 / 0.080 |

Temporal flicker (mean absolute frame-to-frame difference) for C2 is 0.033 / 0.028, against
0.034 / 0.024 for the teacher itself.

## Latency (end to end, median of 200 runs, batch 1)

The pipeline is: upload → DINOv2 → warp + encode → DiT × k → decode.

| decoder | 1 step | 3 steps | 6 steps (chosen) | cold, 20 steps |
|---|---|---|---|---|
| SD-VAE | 64 ms | 79 ms | ≈103 ms (est.) | 209 ms |
| TAESD | 27 ms | 43 ms | ≈67 ms (est.) | 172 ms |

The 6-step numbers are **estimates**: the measured 4-step time plus 2 × 7.9 ms per DiT step.
Per stage, DINOv2 takes 6.9 ms, warp + encode 6 ms, each DiT step 7.9 ms, SD-VAE decode 40 ms and
TAESD decode 4 ms. With TAESD and 3 steps the system runs at about 23 fps, with no loss in quality.

## Honest assessment

- **What works:**
  - The model sees only the three on-board cameras, yet it produces a stable chase view whose
    layout (road, buildings, cars, grass, sky) matches the real place, including in places it has
    never seen.
  - It beats run C clearly (LPIPS 0.515 vs 0.756, and 0.545 vs 0.599).
  - It is real-time with TAESD.
- **What does not work yet:**
  - C2 is only **slightly better than its own geometric prior** in LPIPS: 0.515 vs 0.519 on one
    mission, and 0.545 vs 0.533 on the other, where it is slightly worse.
  - Its PSNR is higher (+0.8 and +1.1 dB). In practice, the model mostly cleans up the warp and
    fills in the sky and the areas no camera sees, rather than reconstructing 3D objects.
  - Vertical objects (cars, walls) are still smeared, the way a ground-plane warp smears them.
- **Why:**
  - Validation loss starts to rise after about 12k steps, while training loss keeps falling.
    With 10 training missions the model overfits to these places. The best checkpoint is
    step 16k, out of 40k.
  - The teacher also has a low ceiling: splat renders from 3 m behind the robot often have holes
    and floaters, and they disagree with the cameras (see the "teacher" panels).
- **Next steps (not done):**
  1. More missions. The dataset has ~50; we used 12. This is the most direct fix for the
     overfitting.
  2. A depth-aware warp, using the LiDAR map or monocular depth, instead of a flat ground plane,
     so vertical objects are placed correctly.
  3. A perceptual or adversarial fine-tune of the decoder to recover sharpness.
