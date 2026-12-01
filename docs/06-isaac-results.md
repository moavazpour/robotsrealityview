# 06 – Isaac Sim results (run isaac_c5)

All numbers are **measured** on held-out test episodes. Hardware: one RTX 3080 Laptop (16 GB).
Full tables: `outputs/deep_eval/isaac_c5/summary.md` (made by `scripts/isaac_deep_eval.py` and
`scripts/deep_eval_report.py`).

![demo frames](assets/isaac_demo_frames.jpg)

*Each block: top row, the 4 on-board cameras (the model's only image input). Bottom row:
geometry + memory (no learning), the model in its three inference modes, and the true chase view.
The robot itself is drawn from its 3D model (like the car in Tesla's view) and is not scored.*

## Setup in one paragraph

A synthetic dataset from Isaac Sim (`isaac/rv_gen.py`): 325 episodes of 30 s at 10 fps, 14 robots
(wheeled, quadruped, humanoid), 6 environments, walking people, moving forklifts, random clutter
and lighting. Each frame has 4 on-board RGB-D cameras (360°) and the **true** chase-camera view
behind and above the robot. The model (`ChaseDiT-S`, about 40 M parameters) is a diffusion
transformer in the SD-VAE latent space. It gets DINOv2 tokens of the 4 cameras, the previous output
frame and a **geometric prior**: the camera pixels of the current frame and the last 2 s,
back-projected with their depth and z-buffered into the chase view. Trained for 50k steps
(about 8 h).

## Test set

| split | episodes | environments | meaning |
|---|---|---|---|
| val_seen | 23 | 5 warehouse / hospital scenes | the same buildings as in training, new trajectories, people, clutter and lighting |
| val_unseen | 23 | office | a building the model has **never** seen |

The 8 episodes used to choose the checkpoint are excluded. Frames that are pitch black are not
scored. The checkpoint sweep (10k to 50k) chose step 50k for every mode.

## Main results

LPIPS: lower is better. PSNR in dB. *PSNR holes* = pixels that no camera saw (the geometry has no
colour there).

| method | seen PSNR | seen LPIPS | seen PSNR holes | unseen PSNR | unseen LPIPS | unseen PSNR holes |
|---|---|---|---|---|---|---|
| geometry, current frame only | 16.0 | 0.379 | 10.0 | 11.5 | 0.455 | 5.9 |
| geometry + 2 s spatial memory | 18.2 | 0.317 | 10.0 | 14.3 | 0.360 | 5.9 |
| model, cold (20 steps from noise) | **24.4** | **0.127** | 23.2 | **16.6** | 0.376 | 17.2 |
| model, warm from previous output (3 steps) | 23.6 | 0.158 | 23.1 | 15.9 | 0.432 | 17.5 |
| model, warm from geometry (4 steps) | 19.9 | 0.190 | 13.4 | 14.9 | **0.335** | 7.5 |
| warm from previous + restart every 3 s | 23.8 | 0.148 | 23.1 | 16.2 | 0.413 | 17.6 |
| *ceiling: true view through the VAE* | 34.7 | 0.018 | – | 33.8 | 0.017 | – |

What this shows:

1. **Spatial memory helps the geometry:** 2 s of past frames raise coverage from 69 % to 86 % of
   the view and halve the depth error (AbsRel 0.060 → 0.037 seen, 0.172 → 0.080 unseen).
2. **In known buildings the model clearly beats geometry:** +6.2 dB PSNR, LPIPS 0.317 → 0.127,
   better in 23 of 23 episodes. It fills the regions no camera sees (+13 dB in holes) and removes
   the warping artefacts.
3. **In the unseen building the gain mostly disappears.** Cold and warm-from-previous fill the holes
   (+11 dB there) but **invent structure** where the cameras did see the scene: −5.3 dB on covered
   pixels, worse edges in 23 of 23 episodes. Only the warm-from-geometry mode is better than geometry
   in every unseen episode, but only by a small margin (LPIPS −0.025).

## Temporal behaviour

| | seen tLPIPS | seen flicker ratio | unseen tLPIPS | unseen flicker ratio |
|---|---|---|---|---|
| model cold | 0.075 | 2.30 | 0.213 | 2.47 |
| model warm (previous) | **0.012** | 0.95 | **0.028** | 0.64 |
| model warm (geometry) | 0.025 | 1.43 | 0.040 | 1.17 |

*tLPIPS* = how much the frame-to-frame change differs from that of the true video. *Flicker ratio*
= frame-to-frame change of the output divided by that of the true video (1 = as calm as the real
view). Cold sampling flickers (each frame is a new random sample). Warm sampling is stable.

**Drift:** none measured. Over 30 s the LPIPS of every warm mode stays flat or even improves (slope
≤ 0 per 10 s, figure below). Errors do not pile up, because every frame still sees the cameras and
the geometry. A restart every 3 s gives a small gain on seen scenes (0.158 → 0.148).

![drift](assets/isaac_drift.png)

## Latency (RTX 3080 Laptop, batch 1, median of 60 frames)

| stage | ms |
|---|---|
| geometry prior (6 past frames, z-buffer) | 3.6 |
| TAESD encode of the prior | 4.5 |
| DINOv2 + context | 5.7 |
| DiT, 4 warm steps | 30.8 |
| DiT, 20 cold steps | 153.2 |
| decode: SD-VAE / TAESD | 53.3 / 4.7 |

| pipeline | ms / frame | fps |
|---|---|---|
| warm 4 steps + TAESD decoder | **49.7** | **20.1** |
| warm 4 steps + SD-VAE decoder | 98.2 | 10.2 |
| cold 20 steps + SD-VAE decoder | 220.6 | 4.5 |
| geometry only | 3.9 | 257 |

The warm mode with the fast TAESD decoder runs in real time (20 fps) on a laptop GPU.

## Inference-only fix: hybrid warm start (no new training)

The two warm modes fail in opposite ways:

- **from geometry:** faithful where the cameras see, but the holes stay black, because 4 steps from
  s = 0.5 cannot fill them;
- **from the previous output:** fills the holes, but in a new building it drifts away from the
  geometry.

The **hybrid start** takes the geometry latent where the prior fully covers a latent cell, and the
previous output everywhere else. It then runs the same 4 steps from s = 0.5
(`scripts/hybrid_init_test.py`). The cost is the same as the warm mode (20 fps).

Test: 6 seen + 6 unseen episodes (spread over robot classes), first 15 s each. The geometry
baseline is on the same frames.

| method | seen PSNR | seen LPIPS | unseen PSNR | unseen LPIPS | unseen PSNR covered | unseen PSNR holes |
|---|---|---|---|---|---|---|
| geometry + memory | 19.6 | 0.291 | 13.4 | 0.392 | **21.5** | 6.1 |
| warm from geometry | 21.6 | 0.165 | 14.0 | 0.369 | 19.7 | 7.8 |
| warm from previous + restart 3 s | **23.7** | 0.142 | 15.7 | 0.455 | 15.7 | 17.4 |
| **hybrid warm start** | 23.2 | **0.136** | **19.7** | **0.302** | 20.4 | **18.3** |

The hybrid start is better than geometry in **12 of 12** episodes, in both PSNR and LPIPS. In the
new building it gains **+6.3 dB** over geometry, where the earlier best mode gained +0.6 dB. On
covered pixels it is still 1.1 dB below plain geometry, so the model still changes correct pixels
a little. Temporal stability is like the other warm modes (tLPIPS 0.021 seen / 0.046 unseen).
It is now the default mode for the demo videos.

*Caveat:* 12 episodes and 15 s each. The full 46-episode table above does not include this mode
yet.

## Main bottleneck

**Generalisation to new buildings, because there are too few training environments (5).** The
evidence:

- In known buildings the model fills unseen regions with +13 dB. That is only possible if it
  remembers what those buildings look like.
- In the new office it does the same filling, but where the cameras **did** see the scene it is
  worse than plain geometry (−5 dB). It trusts its memory of the training buildings more than the
  geometry it is given.
- The hybrid start reduces this from the outside (it pins covered pixels to the geometry), but the
  model itself still reduces the quality of covered pixels in the new building (−1.1 dB).

What is **not** the bottleneck:

- temporal drift (none measured);
- latency (20 fps);
- geometric accuracy (depth error 4 % seen, 8 % unseen; coverage over 80 %);
- training length (the checkpoint curve has flattened: 40k → 50k gives only −0.002 LPIPS).

## Limitations (honest list)

- Synthetic data only. Robots move kinematically: legs keep a static pose and people walk on
  scripted paths. 15 planned episodes failed in the generator and were skipped.
- The unseen split is a **single** environment (office). One building is not a strong test of
  generalisation.
- The chase view is 256×256.
- Seen-environment numbers mean "known building, new situation", not a new place.

## If there were more time and compute

1. **More environments** (20 or more, procedurally varied) instead of more steps. This is the
   bottleneck above.
2. **Train the model to copy where the geometry is valid:** a loss weight or dropout on the
   generative path in covered pixels, so it only invents where no camera sees.
3. **Real data:** fine-tune on a real robot (earlier phase: GrandTour, see
   [05-results.md](05-results.md)).
4. Higher resolution, and moving legs / walking people in the generator.
