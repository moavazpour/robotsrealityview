# Robots Reality View

A live, stable **third-person view** of a robot and its surroundings, seen from a virtual camera
above and behind the robot, and generated **only from the robot's own on-board cameras**. It is my
take on the "Reality View" idea from Tesla FSD, applied to mobile robots (wheeled, legged,
humanoid).

> **Status: proof of concept, done.** A 40 M-parameter diffusion transformer trained on one
> laptop GPU. It generates the chase view at **20 fps** and beats a pure geometry baseline by
> **+3.6 dB PSNR in known buildings and +6.3 dB in a building it has never seen**, with a hybrid warm start
> (no extra training). The main remaining limit is measured: too few training environments.
> Full results: [docs/06-isaac-results.md](docs/06-isaac-results.md).

![demo frames](docs/assets/isaac_demo_frames.jpg)

*Top: the 4 on-board cameras (the only image input). Bottom: geometry + memory (no learning), the
model in three inference modes, and the true chase view.*

## Why

When teleoperating a robot today, the operator:

- sees only the shaky forward camera,
- has to switch between several cameras by hand, and
- can't see the robot itself or what is right around it.

A virtual **chase camera** solves all three: one stable view that shows the robot in its
environment, like a third-person video game camera.

## How it works

```
4 on-board RGB-D cameras ──► DINOv2 tokens ────────────────────────────┐
        │                                                               ▼
        └─► back-project with depth, current frame + last 2 s ──► geometric prior ──► Diffusion Transformer ──► chase view
                                                                        ▲            (SD-VAE latent space)        │
                                       previous output frame ───────────┴──────────────────────────────────────────┘
```

- **Geometry first:** pixels the cameras saw are re-projected into the chase view, using their
  depth and the poses of the last 2 s (spatial memory). This is accurate (depth error 4 %) but
  leaves holes, for example under and behind the robot.
- **Generative model:** a small diffusion transformer (rectified flow) gets the camera tokens, the
  geometric prior and the previous frame. It repairs the warping artefacts and fills the holes.
- **Temporal warm start:** each frame starts from the previous output or from the geometry, partly
  noised, and needs only 3–4 denoising steps. Fast and without flicker.
- **The robot itself** is drawn from its 3D model (as Tesla draws the car), so the model never has
  to generate it.

## Project path

| phase | data | result |
|---|---|---|
| 1 | **GrandTour** (ETH Zurich): real ANYmal-D recordings. Chase targets rendered from Gaussian splats | pipeline works. Weak targets (splat artefacts), only 3 cameras without depth. [05-results.md](docs/05-results.md) |
| 2 | **Isaac Sim**, my own generator: 325 episodes, 14 robots, 6 buildings, people, clutter, lighting. The **true** chase view, plus 4 RGB-D cameras | the model in this README. [06-isaac-results.md](docs/06-isaac-results.md) |

Notes per step: [00 data](docs/00-data-exploration.md), [01 dataset + model](docs/01-chase-dataset-and-model.md),
[02 training](docs/02-training-setup.md), [03 sanity run](docs/03-sanity-run-results.md),
[04 multi-mission data](docs/04-multi-mission-data.md), [05 GrandTour results](docs/05-results.md),
[06 Isaac results](docs/06-isaac-results.md).

## Key results (Isaac Sim, held-out episodes)

Real-time mode (hybrid warm start, 4 steps, TAESD decoder). 6 + 6 episodes, PSNR / LPIPS:

| | known buildings | new building |
|---|---|---|
| geometry + memory (no learning) | 19.6 / 0.291 | 13.4 / 0.392 |
| **model, hybrid warm start** | **23.2 / 0.136** | **19.7 / 0.302** |
| episodes where the model is better | 6 / 6 | 6 / 6 |
| speed (RTX 3080 Laptop) | 20 fps | 20 fps |

On the full test set (23 + 23 episodes, 30 s each), slow cold sampling reaches 24.4 / 0.127 in
known buildings. No drift was measured over 30 s in any mode.

**What I learned:** the generative model is very good at filling what the cameras can't see, but
in a new building it partly "remembers" the training buildings and paints over correct geometry.
Anchoring the start of every frame to the geometry, and using the previous frame only in the holes,
fixed most of this without retraining. The next real step would be more environments, not more
training steps (evidence in [06](docs/06-isaac-results.md)).

## Repository layout

```
isaac/             Isaac Sim dataset generator (runs in the Isaac Sim container)
src/realityview/   model (ChaseDiT, rectified flow), loaders, pretrained wrappers
scripts/           data prep, training, evaluation, reports (single-command tools)
docs/              findings, design notes and results per phase
```

## Main scripts

```bash
python scripts/isaac_prep.py                    # Isaac episodes -> features + geometric prior
python scripts/train_multi.py --name isaac_c5   # train ChaseDiT
python scripts/isaac_deep_eval.py --sweep       # pick the best checkpoint
python scripts/isaac_deep_eval.py --n-unseen 23 --videos 3 --latency   # full evaluation + videos
python scripts/deep_eval_report.py              # tables, drift plot
```

GrandTour-phase tools (data inventory, splat rendering, chase dataset) are described in
[01](docs/01-chase-dataset-and-model.md) and [04](docs/04-multi-mission-data.md).

## Setup

Python 3.10 with [uv](https://github.com/astral-sh/uv):

```bash
uv venv -p 3.10 .venv
uv pip install -e . setuptools
uv pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
```

Paths are set by environment variables: `RRV_DATASET_ROOT`, `RRV_WORK_DIR` (the repo root by
default). No dataset files are stored in this repository.

## Data credits

Phase 1 uses the **GrandTour** dataset (ETH Zurich, Robotic Systems Lab;
<https://grand-tour.leggedrobotics.com/>, data CC BY-SA 4.0):

> Frey, Tuna, et al. *GrandTour dataset paper*, arXiv:2602.18164, 2026.

Phase 2 uses NVIDIA Isaac Sim and its sample assets to generate synthetic data.

## Licence

Code: MIT.
