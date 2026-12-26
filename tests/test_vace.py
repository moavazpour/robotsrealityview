import types

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
from diffusers import AutoencoderKLWan, WanVACEPipeline, WanVACETransformer3DModel  # noqa: E402

from realityview import realpairs as R  # noqa: E402
from realityview import vace as V  # noqa: E402


def tiny_dit():
    torch.manual_seed(0)
    return WanVACETransformer3DModel(num_attention_heads=2, attention_head_dim=12, text_dim=16, freq_dim=32, ffn_dim=32,
                                     num_layers=2, vace_layers=[0, 1], qk_norm="rms_norm_across_heads")


def tiny_vae():
    torch.manual_seed(0)
    return AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).eval()


def test_control_matches_official_pipeline():
    vae, dit = tiny_vae(), tiny_dit()
    prev = torch.rand(1, 3, 5, 32, 48)
    hole = (torch.rand(1, 1, 5, 32, 48) > 0.7).float()
    me = types.SimpleNamespace(vae=vae, transformer=dit, transformer_2=None, _execution_device="cpu",
                               vae_scale_factor_temporal=4, vae_scale_factor_spatial=8)
    filled = torch.where(hole > 0.5, 0.5, prev) * 2 - 1
    m3 = hole.expand(-1, 3, -1, -1, -1)
    with torch.no_grad():
        ref = torch.cat([WanVACEPipeline.prepare_video_latents(me, filled, m3, [[]], None, "cpu"),
                         WanVACEPipeline.prepare_masks(me, m3, [[]])], 1)
    got = V.control(vae, prev, hole)
    assert got.shape == ref.shape and torch.allclose(got, ref, atol=1e-4)


def test_lora_learns_and_round_trips():
    dit = tiny_dit()
    params = V.add_lora(dit, 8)
    z0, ctrl, ctx = torch.randn(1, 16, 2, 4, 6), torch.randn(1, 96, 2, 4, 6), torch.randn(1, 8, 16)
    eps, s = torch.randn_like(z0), torch.tensor(0.6)
    opt = torch.optim.AdamW(params, lr=1e-2)
    first = V.flow_loss(dit, z0, ctrl, ctx, s, eps).item()
    for _ in range(40):
        opt.zero_grad()
        V.flow_loss(dit, z0, ctrl, ctx, s, eps).backward()
        opt.step()
    last = V.flow_loss(dit, z0, ctrl, ctx, s, eps).item()
    assert last < first
    other = tiny_dit()
    V.add_lora(other, 8)
    V.load_lora(other, V.lora_state(dit))
    assert abs(V.flow_loss(other, z0, ctrl, ctx, s, eps).item() - last) < 1e-5


def test_sampler_recovers_data_with_true_velocity(monkeypatch):
    z0 = torch.randn(1, 16, 2, 4, 6)
    monkeypatch.setattr(V, "velocity", lambda d, z, s, c, k: (z - z0) / s)
    assert torch.allclose(V.sample(None, torch.zeros(1, 96, 2, 4, 6), None, 8, 0), z0, atol=1e-4)


def test_source_next_to_target_is_refused():
    src = [dict(T=np.eye(4), img=None, cam=None, age=0.0)]
    with pytest.raises(ValueError):
        R.warp_preview(torch.rand(10, 3), np.eye(4), torch.tensor(R.target_K(), dtype=torch.float32), src)


def test_person_cells_get_no_gradient():
    det = lambda xs: [dict(boxes=torch.tensor([[40.0, 40.0, 60.0, 90.0]]), labels=torch.tensor([1]), scores=torch.tensor([0.9]))] * len(xs)
    w = V.static_weight(det, [torch.zeros(3, 5, 128, 160)], pad=0)
    assert w.shape == (1, 2, 16, 20) and w[0, 0, 8, 6] == 0 and w[0, 0, 0, 0] == 1
    v = torch.randn(1, 16, 2, 16, 20, requires_grad=True)
    orig, V.velocity = V.velocity, lambda *a: v
    try:
        V.flow_loss(None, torch.zeros_like(v), None, None, torch.tensor(0.5), torch.zeros_like(v), w[None]).backward()
    finally:
        V.velocity = orig
    assert (v.grad[0, :, w[0] == 0] == 0).all() and (v.grad[0, :, w[0] == 1] != 0).any()
