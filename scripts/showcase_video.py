"""Showcase video (e.g. for LinkedIn): 4 on-board cameras + the generated third-person view, with the
model's live frame rate.

The model runs here exactly as it would on the robot, frame by frame: upload the 4 RGB-D frames,
geometric preview (current + last 2 s), TAESD encode, DINOv2 + context, hybrid warm start with 4 DiT
steps, TAESD decode, download. The FPS shown is 1000 / (measured wall-clock time of that whole loop,
smoothed over 10 frames). The first frame is a cold 20-step start; the video begins after --skip frames.

Usage (server):
    python scripts/showcase_video.py --ds datasets/isaac_sweep45_v1 --ep ep0097_warehouse_shelves_jackal \
        --frames 600 --out outputs/showcase/reality_view.mp4 --name "Mo Avazpour"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaac_deep_eval import Episode, WORK_DIR, decode, euler_sample, load_model, noisy, tokens, train_multi  # noqa: E402
from realityview.pretrained import load_dino, load_taesd  # noqa: E402

BG, CARD, EDGE = (17, 22, 34), (38, 46, 62), (62, 72, 92)
WHITE, GREY, GREEN = (240, 242, 246), (150, 160, 178), (120, 224, 170)
FONTS = "/usr/share/fonts/truetype/"


def font(name, size):
    for f in (f"ubuntu/Ubuntu-{name}.ttf", f"dejavu/DejaVuSans{'-Bold' if name == 'B' else ''}.ttf"):
        try:
            return ImageFont.truetype(FONTS + f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rounded(img: Image.Image, r: int) -> Image.Image:
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, img.size[0] - 1, img.size[1] - 1], r, fill=255)
    out = Image.new("RGBA", img.size)
    out.paste(img, (0, 0), m)
    return out


def label(d: ImageDraw.ImageDraw, xy, text, f, fill=WHITE, anchor="mm"):
    d.text((xy[0] + 2, xy[1] + 2), text, font=f, fill=(0, 0, 0), anchor=anchor)
    d.text(xy, text, font=f, fill=fill, anchor=anchor)


class Layout:
    W, H = 1504, 1024
    M, GAP = 64, 40
    TOP = 190                      # content starts below the title block
    BIG = 720                      # generated view (square)
    TILE = 300                     # camera tiles, 2 x 2
    TG = 16

    def __init__(self, name):
        self.f_title, self.f_sub = font("B", 54), font("L", 27)
        self.f_tile, self.f_big = font("M", 22), font("R", 30)
        self.f_box1, self.f_box2 = font("L", 28), font("M", 34)
        self.f_foot, self.f_fps = font("M", 34), font("B", 36)
        self.name = name
        base = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(base)
        label(d, (self.W // 2, 84), "ROBOTS REALITY VIEW", self.f_title)
        d.text((self.W // 2, 140), "Real-time novel-view synthesis for robot teleoperation", font=self.f_sub,
               fill=GREY, anchor="mm")
        # model box under the camera tiles
        x0, y0 = self.M, self.TOP + 2 * self.TILE + self.TG + self.TG
        x1, y1 = self.M + 2 * self.TILE + self.TG, self.TOP + self.BIG
        d.rounded_rectangle([x0, y0, x1, y1], 12, fill=CARD)
        d.text(((x0 + x1) // 2, y0 + (y1 - y0) * 0.32), "Diffusion Transformer", font=self.f_box1, fill=GREY, anchor="mm")
        d.text(((x0 + x1) // 2, y0 + (y1 - y0) * 0.70), "40M Parameters", font=self.f_box2, fill=WHITE, anchor="mm")
        # frame around the generated view
        bx = self.W - self.M - self.BIG
        d.rounded_rectangle([bx - 3, self.TOP - 3, bx + self.BIG + 2, self.TOP + self.BIG + 2], 14, outline=EDGE, width=3)
        self.base, self.bx = base, bx

    def frame(self, cams, view, fps):
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        for k, (name, c) in enumerate(zip(("FRONT", "LEFT", "RIGHT", "REAR"), cams)):
            x = self.M + (k % 2) * (self.TILE + self.TG)
            y = self.TOP + (k // 2) * (self.TILE + self.TG)
            t = Image.fromarray(c).resize((self.TILE, self.TILE), Image.LANCZOS)
            im.paste(rounded(t, 12), (x, y), rounded(t, 12))
            label(d, (x + self.TILE // 2, y + 24), name, self.f_tile)
        v = Image.fromarray(view).resize((self.BIG, self.BIG), Image.LANCZOS)
        im.paste(rounded(v, 12), (self.bx, self.TOP), rounded(v, 12))
        label(d, (self.bx + self.BIG // 2, self.TOP + 34), "GENERATED THIRD-PERSON VIEW", self.f_big)
        yb = self.TOP + self.BIG + (self.H - self.TOP - self.BIG) // 2
        d.text((self.M, yb), self.name, font=self.f_foot, fill=WHITE, anchor="lm")
        cx = self.W // 2
        d.ellipse([cx - 112, yb - 7, cx - 98, yb + 7], fill=GREEN)
        d.text((cx - 86, yb), f"{fps:4.1f} FPS", font=self.f_fps, fill=GREEN, anchor="lm")
        d.text((self.W - self.M, yb), "RTX 3080", font=self.f_foot, fill=WHITE, anchor="rm")
        return np.asarray(im)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="isaac_c5")
    ap.add_argument("--ds", default="datasets/isaac_sweep45_v1")
    ap.add_argument("--ep", default="ep0097_warehouse_shelves_jackal")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--skip", type=int, default=30, help="frames not shown at the start (cold start + FPS warm-up)")
    ap.add_argument("--name", default="Mo Avazpour")
    ap.add_argument("--out", default="outputs/showcase/reality_view.mp4")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    ds = WORK_DIR / a.ds
    train_multi.DS_ROOT = ds
    cfg = json.load(open(WORK_DIR / "runs" / a.run / "config.json"))
    sw = json.load(open(WORK_DIR / "outputs/deep_eval" / a.run / "sweep.json"))
    model = load_model(WORK_DIR / sw["best_warm"])[0]
    dino, taesd = load_dino(), load_taesd()
    E = Episode(ds, a.ep, cfg["lat_std"], a.frames)
    ls = E.d.lat_std
    imgs_cpu = torch.from_numpy(E.d.images(E.g)).pin_memory()
    rgb_cpu, dep_cpu = E.rgb.cpu().pin_memory(), E.dep.cpu().pin_memory()
    gen = torch.Generator(device="cuda").manual_seed(7)
    lay = Layout(a.name)
    out = WORK_DIR / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(out, fps=10, codec="libx264", quality=9, macro_block_size=16)
    prev, ms_hist, times = None, [], []
    for j in range(E.n):
        i, q = int(E.d.idx[E.g[j]]), E.gt[j:j + 1]
        eps = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
        en = torch.randn((1, 4, 32, 32), generator=gen, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # ---- the real-time pipeline for one frame
        im = imgs_cpu[j:j + 1].cuda(non_blocking=True)
        E.rgb[i].copy_(rgb_cpu[i], non_blocking=True)
        E.dep[i].copy_(dep_cpu[i], non_blocking=True)
        wi, cov, _ = E.prior(i)
        zw = taesd.encode(wi[None] * 2 - 1).latents / ls
        tok = tokens(dino, im)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.encode_context(tok, E.d.rays[E.d.mis[q]])
        if prev is None:
            z = euler_sample(model, ctx, E.d.chase[q], en, torch.ones(1, device="cuda"), 20, eps, 1.0, z_warp=zw)
        else:
            tau = torch.full((1,), 0.1, device="cuda")
            c = (F.avg_pool2d(cov[None, None], 8) > 0.9).float()
            z = euler_sample(model, ctx, E.d.chase[q], noisy(prev, en, tau), tau, 4,
                             noisy(c * zw + (1 - c) * prev, eps, torch.tensor([0.5], device="cuda")), 0.5, z_warp=zw)
        x = (decode(taesd, z, ls).clamp(0, 1)[0].permute(1, 2, 0) * 255).byte().cpu().numpy()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        # ----
        prev = z
        if j > 0:
            ms_hist.append(ms)
            times.append(ms)
        if j < a.skip:
            continue
        fps = 1000 / np.mean(ms_hist[-10:])
        x = x.copy()
        rm = E.robot[j]                                     # robot body drawn from its 3D model
        x[rm] = (E.tgt[j].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[rm]
        cams = [E.d.inputs[0][E.d.local[E.g[j]], c] for c in (0, 1, 3, 2)]   # front, left, right, rear
        w.append_data(lay.frame(cams, x, fps))
    w.close()
    t = np.array(times)
    print(json.dumps(dict(out=str(out), frames=E.n - a.skip, ms_median=float(np.median(t)), ms_p95=float(np.percentile(t, 95)),
                          fps_median=float(1000 / np.median(t)), gpu=torch.cuda.get_device_name())))


if __name__ == "__main__":
    main()
