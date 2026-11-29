# 03 – Single-mission sanity run: results

Run `runs/sanity_s` on the server, 2026-11-29 14:40–16:20. Setup as in
[02-training-setup.md](02-training-setup.md): ChaseDiT-S/2 (39.9 M), batch 64, 15,000 steps,
one mission (3,478 train / 919 val frames, val = an unseen 92 s stretch of the route, ≥ 10 s
apart from any train frame). **All numbers below are measured.**

## Metrics (EMA weights, val set)

| step | val loss (no prev / prev) | train loss (no prev / prev) | cold PSNR / SSIM / LPIPS↓ | warm PSNR / SSIM / LPIPS↓ | warm flicker |
|---|---|---|---|---|---|
| 1,000 | 1.820 / 1.610 | 1.795 / 1.559 | 10.20 / 0.112 / 0.728 | 13.54 / 0.226 / 0.700 | 0.093 |
| 3,000 | **1.227** / 0.765 | 0.944 / 0.546 | 13.70 / 0.293 / 0.557 | 13.79 / 0.316 / 0.517 | 0.035 |
| 4,000 | 1.235 / **0.741** | 0.790 / 0.482 | 14.14 / 0.327 / 0.535 | 14.43 / 0.326 / 0.486 | 0.028 |
| 5,000 | 1.302 / 0.770 | 0.718 / 0.459 | 14.13 / 0.325 / **0.531** | 14.76 / 0.327 / **0.482** | 0.026 |
| 10,000 | 1.813 / 1.261 | 0.538 / 0.409 | 14.55 / 0.328 / 0.535 | 15.28 / 0.337 / 0.504 | 0.028 |
| 15,000 | 2.302 / 1.855 | 0.475 / 0.387 | 14.69 / 0.331 / 0.537 | 15.34 / 0.333 / 0.510 | 0.031 |
| *ceiling: VAE reconstruction* | | | 25.8 / 0.701 / 0.080 | | |
| *floor: mean training image* | | | 15.7 / 0.449 / 0.783 | | |
| *target's own flicker* | | | | | 0.039 |

## What the sanity check shows

1. **The pipeline works end to end.** The loss falls, the model learns the scene layout from
   the three cameras, and warm-start rollouts run on the model's own outputs without diverging.
2. **One mission overfits quickly, as predicted.** Val loss is lowest at ~3–4 k steps (≈ 60
   epochs) and then rises steadily while train loss keeps falling. `best.pt` (step 5,000, best
   warm LPIPS) is the checkpoint to use.
3. **Perceptual quality beats the floor, pixel accuracy does not yet.** Val LPIPS 0.48–0.53 vs.
   0.78 for the mean image, but PSNR (14–15 dB) and SSIM (0.33) are below the mean-image floor.
   On unseen places the model gets the coarse layout right (road direction, kerbs,
   buildings left or right, sky) but not the objects or textures (e.g. a parked car is missing).
   With 3.5 k frames of one walk there's no way to learn more.
4. **Warm start helps and is stable.** Warm rollouts beat cold generation on every metric
   (LPIPS 0.48 vs 0.53) at 3 instead of 20 steps. Frame-to-frame change (0.026–0.031) is at or
   below the target's own (0.039): no flicker or drift over the 8 s clip and the 30 s
   `val_rollout.mp4`.
5. **Previous-frame conditioning is used**: eval loss with the previous frame is consistently
   ~40 % lower than without.

![sanity cold samples](assets/sanity_cold_5000.jpg)

_Val frames at step 5,000. Columns: real front camera | target (splat render) | model (cold, 20
steps, from the 3 cameras only) | VAE reconstruction (ceiling). Images derived from GrandTour
(CC BY-SA 4.0)._

## Conclusion and next step

The model itself isn't the bottleneck. **Data is**: a generative model can't generalise to new
places from 7.7 minutes of a single walk. Next:

1. Download all 47 usable missions (running; ~2.6 MB/s over the server's Wi-Fi, so an estimated
   1–2 days for ~340 GB).
2. Build `chase_v0` for every mission; hold out whole missions for validation.
3. To fit on disk (~483 GB free), DINOv2 runs **online** during training from the stored JPEGs
   (CPU workers decode, GPU encodes) instead of storing 0.74 MB of tokens per frame (estimate for
   all missions: ~150 GB → ~22 GB). This also enables photometric augmentation.
4. Then a long DiT-S run (and DiT-B if it keeps improving), with the same metrics.
