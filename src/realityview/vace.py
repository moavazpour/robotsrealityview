"""Wan2.1-VACE as the generator of the chase view: conditioning, LoRA, loss and sampler.

The geometric preview goes in as the control video and its holes as the inpainting mask, which is
the task VACE was pretrained for. A LoRA teaches it what this preview gets wrong (warp artefacts,
colour differences between cameras, stale moving objects) and what the unseen parts look like.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MODELS = {"14B": "Wan-AI/Wan2.1-VACE-14B-diffusers", "1.3B": "Wan-AI/Wan2.1-VACE-1.3B-diffusers"}
PROMPT = "A photo-realistic video from a camera that follows a robot from behind. Sharp, natural colours, static exposure."
NEGATIVE = "blurry, distorted, warped, ghosting, artefacts, holes, black areas, text, watermark"
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2"]
SHIFT = 3.0


# ------------------------------------------------------------------ clips
def load_clip(path) -> dict:
    """-> tgt, prev (3, T, H, W) in [0, 1]; hole (1, T, H, W) in {0, 1}; age (T, h, w); meta."""
    d = np.load(path, allow_pickle=True)  # files written by build_real_pairs.py
    dec = lambda arr: torch.from_numpy(np.stack([cv2.imdecode(np.asarray(a), 1)[..., ::-1] for a in arr]).copy())
    t, h, w = d["shape"]
    hole = torch.from_numpy(np.unpackbits(d["mask"])[: t * h * w].reshape(1, t, h, w).copy()).float()
    vid = lambda k: dec(d[k]).permute(3, 0, 1, 2).float() / 255
    return dict(tgt=vid("tgt"), prev=vid("prev"), hole=hole, age=torch.from_numpy(d["age"].astype(np.float32)),
                meta=json.loads(str(d["meta"])))


# ------------------------------------------------------------------ latents
def _stats(vae, device):
    c = vae.config
    v = lambda x: torch.tensor(x, device=device).view(1, -1, 1, 1, 1)
    return v(c.latents_mean), v(c.latents_std)


@torch.no_grad()
def encode(vae, x01: torch.Tensor) -> torch.Tensor:
    """(B, 3, T, H, W) in [0, 1] -> normalised latents (B, 16, (T-1)/4+1, H/8, W/8)."""
    m, s = _stats(vae, x01.device)
    return (vae.encode((x01 * 2 - 1).to(vae.dtype)).latent_dist.mode().float() - m) / s


@torch.no_grad()
def decode(vae, z: torch.Tensor) -> torch.Tensor:
    m, s = _stats(vae, z.device)
    return (vae.decode((z * s + m).to(vae.dtype)).sample.float() / 2 + 0.5).clamp(0, 1)


_GREY: dict = {}


def _grey_latent(vae, shape: tuple, device) -> torch.Tensor:
    """Latent of a plain grey video; the same for every clip, so it is encoded once."""
    key = (id(vae), shape)
    if key not in _GREY:
        _GREY.clear()
        _GREY[key] = encode(vae, torch.full(shape, 0.5, device=device))
    return _GREY[key]


@torch.no_grad()
def control(vae, prev01: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """96-channel VACE control: kept part (16) + part to generate (16) + mask (64).
    Same maths as WanVACEPipeline.prepare_video_latents / prepare_masks. VACE multiplies the
    [-1, 1] video, so masked pixels are mid-grey (0.5 here)."""
    B, _, T, H, W = prev01.shape
    keep = encode(vae, torch.where(hole > 0.5, 0.5, prev01))
    gen = _grey_latent(vae, (1, *prev01.shape[1:]), prev01.device).expand(B, -1, -1, -1, -1)  # nothing is known in the holes
    m = hole[:, 0].reshape(B, T, H // 8, 8, W // 8, 8).permute(0, 3, 5, 1, 2, 4).reshape(B, 64, T, H // 8, W // 8)
    m = F.interpolate(m, size=keep.shape[2:], mode="nearest-exact")
    return torch.cat([keep, gen, m], 1)


def person_detector(device="cuda"):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as Wt, fasterrcnn_resnet50_fpn_v2

    return fasterrcnn_resnet50_fpn_v2(weights=Wt.DEFAULT).to(device).eval()


@torch.no_grad()
def static_weight(det, videos: list[torch.Tensor], thr: float = 0.3, pad: int = 24) -> torch.Tensor:
    """(1, t, h, w) loss weight at latent size: 0 where any of the videos (3, T, H, W) shows a person.
    The target photo is some seconds older than the inputs, so a walking person is in a different
    place in the two. Learning from those cells would teach the model to erase or move people."""
    T, H, W = videos[0].shape[1:]
    w = torch.ones(1, (T - 1) // 4 + 1, H // 8, W // 8)
    for x in videos:
        frames = list(range(0, T, 4))
        for k, r in enumerate(det([x[:, f] for f in frames])):
            for b in r["boxes"][(r["labels"] == 1) & (r["scores"] > thr)].tolist():
                x0, y0, x1, y1 = (b[0] - pad) / 8, (b[1] - pad) / 8, (b[2] + pad) / 8, (b[3] + pad) / 8
                # neighbours in time too: one latent frame covers four video frames
                w[0, max(0, k - 1):k + 2, max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1] = 0
    return w


@torch.no_grad()
def text_embedding(repo: str, prompts: list[str], device="cuda") -> torch.Tensor:
    from transformers import AutoTokenizer, UMT5EncoderModel

    enc = UMT5EncoderModel.from_pretrained(repo, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device)
    tok = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
    out = []
    for p in prompts:
        ids = tok(p, padding="max_length", max_length=512, truncation=True, return_tensors="pt").to(device)
        e = enc(ids.input_ids, ids.attention_mask).last_hidden_state
        out.append(torch.where(ids.attention_mask[..., None].bool(), e, torch.zeros_like(e)))
    del enc
    return torch.cat(out).cpu()


# ------------------------------------------------------------------ model
def load_dit(repo: str, device: str, quant: int = 0):
    """The VACE transformer; quant=8 or 4 stores the frozen weights in fewer bits (14B on a 40 GB card)."""
    from diffusers import WanVACETransformer3DModel

    kw = dict(subfolder="transformer", torch_dtype=torch.bfloat16)
    if not quant:
        return WanVACETransformer3DModel.from_pretrained(repo, **kw).to(device)
    from diffusers import BitsAndBytesConfig

    keep = ["proj_out", "condition_embedder", "patch_embedding", "vace_patch_embedding"]
    cfg = (BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=keep) if quant == 8 else
           BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                              llm_int8_skip_modules=keep))
    return WanVACETransformer3DModel.from_pretrained(repo, quantization_config=cfg, device_map={"": device}, **kw)


def add_lora(dit, rank: int):
    from peft import LoraConfig

    dit.requires_grad_(False)
    dit.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    params = [p for p in dit.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    return params


def lora_state(dit) -> dict:
    return {n: p.detach().cpu() for n, p in dit.named_parameters() if "lora_" in n}


def load_lora(dit, sd: dict) -> None:
    own = dict(dit.named_parameters())
    assert set(sd) == {n for n in own if "lora_" in n}, "LoRA layout differs from the checkpoint"
    for n, p in sd.items():
        own[n].data.copy_(p)


def shift_sigma(u: torch.Tensor, shift: float = SHIFT) -> torch.Tensor:
    return shift * u / (1 + (shift - 1) * u)


def velocity(dit, z, sigma, ctx, ctrl):
    t = (sigma * 1000).to(z.device).expand(z.shape[0])
    with torch.autocast(z.device.type, dtype=torch.bfloat16):
        return dit(hidden_states=z, timestep=t, encoder_hidden_states=ctx, control_hidden_states=ctrl,
                   return_dict=False)[0].float()


def flow_loss(dit, z0, ctrl, ctx, sigma, eps, weight=None):
    """weight (B, 1, t, h, w) in {0, 1}: cells with 0 give no loss and no gradient."""
    zt = (1 - sigma) * z0 + sigma * eps
    se = (velocity(dit, zt, sigma, ctx, ctrl) - (eps - z0)) ** 2
    if weight is None:
        return se.mean()
    return (se * weight).sum() / (weight.sum() * se.shape[1]).clamp_min(1)


@torch.no_grad()
def sample(dit, ctrl, ctx, steps: int, seed: int, neg=None, cfg: float = 1.0) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(seed)
    z = torch.randn((ctrl.shape[0], 16, *ctrl.shape[2:]), generator=g).to(ctrl.device)
    s = shift_sigma(torch.linspace(1, 0, steps + 1))
    for a, b in zip(s[:-1], s[1:]):
        v = velocity(dit, z, a, ctx, ctrl)
        if cfg != 1:
            vn = velocity(dit, z, a, neg, ctrl)
            v = vn + cfg * (v - vn)
        z = z + (b - a) * v
    return z
