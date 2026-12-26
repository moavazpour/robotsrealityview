# 07 – Real photos as targets, and a large pretrained generator

Status: data builder, training and evaluation code are written and tested on a small sample.
**The large model has not been trained yet, so there are no model results here.**

## Idea

A robot that drives forward has already been where the chase camera is now. The front image from a
few seconds ago is a **real photo** from behind the current robot. It replaces the splat renders of
phase 1, which had holes and floaters.

- Measured on mission 2024-11-04-10-57-34: 64 % of the frames have such a photo 1.5-4 m behind
  the robot, within 1 m sideways and 25° of the heading.
- 48 GrandTour missions have all the files this needs. Phase 1 used 12.
- Input: a geometric preview of the same viewpoint, from the three cameras, LiDAR depth and
  spatial memory. Images taken within 0.75 m of the target camera are never used (no leakage).

First numbers for the preview alone, 832x480, 10 clips from the first 26 s of one mission (too few
for conclusions): PSNR 15.6 dB with memory (93 % of the image covered), 14.4 dB with the current
images only. Not comparable with the tables in 05 and 06: other targets, other resolution.

## Model

Wan2.1-VACE-14B with a rank-64 LoRA. VACE is pretrained to complete masked video, which is this
task: preview = control video, holes = mask. `--model 1.3B` trains the small version, the
candidate for real time. The 14B model is **not** real time.

## Known limits

1. **Moving objects.** The photo is a few seconds older than the inputs, so a walking person is in
   a different place. People are excluded from the training loss. The people score in the
   evaluation is affected by the same problem.
2. **Camera height.** The photos are taken at robot height. The view from above is extrapolation
   and is not measured by this test.
3. Both need a camera that really follows. **Nymeria** has one: an observer walks along with the
   recorded person, with synchronised, metric poses. The recorded person has the height and the
   gait of a humanoid. Licence CC BY-NC 4.0 (non-commercial), access after registration.

## Evaluation

`scripts/eval_real.py`: two test missions from days without training missions. Quality (PSNR, SSIM,
LPIPS, covered pixels and holes separately), objects missed and invented, and whether the model
knows where it is wrong (spread over seeds against error, and a trust map with a promised 90 %
accuracy that is chosen on other missions and checked on the test missions).

## Run

```bash
bash scripts/runs/colab_vace.sh smoke          # short check of every stage
HOURS=8 bash scripts/runs/colab_vace.sh full   # resumes after a disconnect
```
