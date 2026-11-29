# Robots Reality View

A live, stable **third-person view** of a legged robot and its surroundings, rendered from a
virtual camera above and behind the robot and generated **only from the robot's own on-board
cameras**. It is a personal take on the "Reality View" idea from Tesla FSD, applied to a quadruped.

> **Status: Phase 2 – single-mission sanity training done; downloading all missions.**
> See [docs/00-data-exploration.md](docs/00-data-exploration.md) and
> [docs/01-chase-dataset-and-model.md](docs/01-chase-dataset-and-model.md),
> [docs/02-training-setup.md](docs/02-training-setup.md),
> [docs/03-sanity-run-results.md](docs/03-sanity-run-results.md).

## Why

When teleoperating a quadruped today, the operator:

- sees only the shaky forward camera,
- has to switch between several cameras by hand, and
- can't see the robot itself or what is right around it.

A virtual **chase camera** solves all three: one stable view that shows the robot in its
environment, like a third-person video game camera.

## Approach (planned)

A generative transformer model:

- **Input:** the three on-board HDR images (front, left, right) at time *t*
- **Encoder:** frozen pretrained ViT (DINOv2) → feature tokens per camera
- **Generator:** a small Diffusion Transformer (DiT) in the latent space of a pretrained image VAE,
  conditioned on the camera tokens via cross-attention
- **Temporal warm start:** each frame starts from the previous output plus partial noise and runs
  only a few denoising steps; trained with noise augmentation on the previous frame
  (Diffusion-Forcing style)
- **Output:** a chase-camera image (256×256 to start)

There is no real camera behind the robot, so training targets are rendered offline from the
dataset's pre-built Gaussian splats (a *teacher* used only to make training data; at inference
the model sees only the on-board cameras).

## Dataset

This project uses the **GrandTour** dataset (ETH Zurich, Robotic Systems Lab): an ANYmal-D
quadruped carrying the Boxi sensor payload (HDR + Alphasense + ZED2i cameras, three LiDARs,
RTK-GNSS/INS, several IMUs, a total station).

- Website: <https://grand-tour.leggedrobotics.com/>
- Hugging Face: <https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset>
- Licence: data **CC BY-SA 4.0**, software **MIT**

If you use this work, please cite the dataset:

> Frey, Tuna, et al. *GrandTour dataset paper*, arXiv:2602.18164, 2026.
> <https://arxiv.org/abs/2602.18164>

<!-- TODO: replace with the official BibTeX from the arXiv page / dataset website. -->

```bibtex
@article{frey2026grandtour,
  author  = {Frey, Jonas and Tuna, Turcan and others},
  journal = {arXiv preprint arXiv:2602.18164},
  year    = {2026}
}
```

No dataset files are stored in this repository.

## Repository layout

```
src/realityview/   loaders: zarr topics, calibration, poses, images, splats
scripts/           small single-command tools (see below)
docs/              findings and design notes
notebooks/         exploration notebooks
outputs/           generated previews (git-ignored)
extracted/         extracted data samples (git-ignored)
```

## Setup

Python ≥ 3.10. Using [uv](https://github.com/astral-sh/uv):

```bash
uv venv -p 3.10 .venv          # 3.10: prebuilt gsplat wheels are cp310 only
uv pip install -e . setuptools
# for rendering splat targets and training (CUDA 12.x, no CUDA toolkit needed):
uv pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install "gsplat==1.5.3+pt24cu124" --extra-index-url https://docs.gsplat.studio/whl/pt24cu124
```

Paths are set by environment variables (defaults in brackets):
`RRV_DATASET_ROOT` [`~/dataset/grand_tour`], `RRV_MISSION` [`2024-11-04-10-57-34`],
`RRV_WORK_DIR` [repo root; `extracted/` and `outputs/` go here].

The mission's `data/*.tar` (zarr topics) must be extracted once into
`extracted/<mission>/data/`. Image tars are read in place, or from a sample made with
`extract_images.py`.

## Scripts

```bash
python scripts/inventory_data.py --md outputs/data_inventory.md  # every zarr topic: fields, rates
python scripts/check_frames.py                 # camera sync + pose sources vs. splat world frame
python scripts/extract_images.py               # sample frames from the HDR tars (asks first)
python scripts/contact_sheet.py                # left|front|right grid at several timestamps
python scripts/preview_video.py --seconds 30   # side-by-side MP4 of the three HDR cameras
python scripts/plot_trajectory.py              # top-down trajectory + splat coverage
python scripts/splat_stats.py                  # Gaussian count, bbox, coverage per splat slice
python scripts/render_splat_chase.py --slice 895d56fe --video   # validate splat + chase-cam render
python scripts/build_chase_dataset.py          # training dataset: 3 HDR inputs + chase target per frame
python scripts/bench_dit.py                    # DiT training/inference speed on this GPU
```

Dataset format and model plan: [docs/01-chase-dataset-and-model.md](docs/01-chase-dataset-and-model.md).

## Licence

Code: MIT. Dataset: CC BY-SA 4.0 (ETH Zurich, see above).
