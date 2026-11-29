"""Checks for the latent loss mask and the camera-ray conditioning.

Run: python -m pytest tests -q        (synthetic tests run anywhere with torch;
                                       `test_real_*` need the precomputed dataset)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from precompute_features import latent_loss_weight  # noqa: E402

from realityview.model.diffusion import masked_flow_loss  # noqa: E402
from realityview.paths import MISSION, WORK_DIR  # noqa: E402

DS = WORK_DIR / "datasets" / "chase_v0" / MISSION


def test_mask_covers_robot_cells_with_margin():
    robot = torch.zeros(1, 256, 256)
    robot[0, 100:140, 120:136] = 1  # robot occupies pixels 100..139 x 120..135
    alpha = torch.ones(1, 256, 256)
    w = latent_loss_weight(robot, alpha)[0]
    # every latent cell touching the robot (+8 px dilation) must be 0
    assert w[(100 - 8) // 8:(140 + 8 + 7) // 8, (120 - 8) // 8:(136 + 8 + 7) // 8].sum() == 0
    assert w[0, 0] == 1 and w[31, 31] == 1


def test_low_alpha_cells_masked():
    alpha = torch.ones(1, 256, 256)
    alpha[0, :8, :8] = 0.2
    w = latent_loss_weight(torch.zeros(1, 256, 256), alpha)[0]
    assert w[0, 0] == 0 and w[0, 1] == 1


def test_masked_cells_have_zero_loss_and_gradient():
    torch.manual_seed(0)
    v_true = torch.randn(2, 4, 32, 32)
    v_pred = torch.randn(2, 4, 32, 32, requires_grad=True)
    w = torch.ones(2, 32, 32)
    w[:, 10:20, 5:15] = 0
    loss = masked_flow_loss(v_pred, v_true, w)
    loss.backward()
    g = v_pred.grad
    assert torch.all(g[:, :, 10:20, 5:15] == 0)
    assert torch.all(g[:, :, :10] != 0)
    # changing the prediction inside the mask does not change the loss
    v2 = v_pred.detach().clone()
    v2[:, :, 10:20, 5:15] += 100
    assert torch.isclose(masked_flow_loss(v2, v_true, w), loss.detach())


@pytest.mark.skipif(not (DS / "features" / "loss_weight.npy").exists(), reason="dataset not built")
def test_real_no_robot_pixel_in_unmasked_cell():
    w = np.load(DS / "features" / "loss_weight.npy", mmap_mode="r")
    idx = json.load(open(DS / "features" / "index.json"))["idx"]
    for k in range(0, len(idx), 97):
        rm = np.load(DS / "target/aux" / f"{idx[k]:06d}.npz")["robot_mask"]
        up = np.kron(w[k], np.ones((8, 8), np.uint8))
        assert (rm.astype(bool) & up.astype(bool)).sum() == 0, idx[k]


@pytest.mark.skipif(not (DS / "features" / "cam_rays.npy").exists(), reason="dataset not built")
def test_real_camera_rays_point_the_right_way():
    r = np.load(DS / "features" / "cam_rays.npy")  # (3 cams: left, front, right, 330, 3)
    centre = r[:, 15 // 2 * 22 + 22 // 2]
    assert centre[1, 0] > 0.95          # front camera looks along base +x
    assert centre[0, 1] > 0.9           # left camera looks along +y
    assert centre[2, 1] < -0.9          # right camera looks along -y
    cr = np.load(DS / "features" / "chase_rays.npy", mmap_mode="r")
    d = cr[:, 8 * 16 + 8, :3]           # chase camera centre ray
    assert (d[:, 0] > 0.7).mean() > 0.95  # mostly forward
    assert (d[:, 2] < 0).mean() > 0.95    # and looking down at the robot
