"""Fine-tune Wan2.1-VACE (14B by default) with LoRA on real chase-view clips.

    python scripts/train_vace.py --data datasets/real_v1 --out runs/vace14b --hours 8

Stages: text embedding (once) -> latents of all clips (cached) -> training. The run resumes from
<out>/last.pt, stops cleanly after --hours, and keeps the LoRA with the lowest validation loss
(held-out recording days, fixed noise) in <out>/best.safetensors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tarfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from realityview import vace as V
from realityview.splits import SPLITS


def clip_paths(data: Path, split: str) -> list[Path]:
    return sorted(p for m in SPLITS[split] for p in (data / m).glob("*.npz") if ".tmp" not in p.name)


def cache_latents(paths, data: Path, cache: Path, vae, det, max_hole: float) -> None:
    for n, p in enumerate(paths):
        dst = cache / p.relative_to(data).with_suffix(".pt")
        if not dst.exists():
            c = V.load_clip(p)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(f".tmp{os.getpid()}")
            if c["meta"]["hole"] > max_hole:
                torch.save(None, tmp)
            else:
                x = {k: c[k][None].to(vae.device) for k in ("tgt", "prev", "hole")}
                torch.save(dict(w=V.static_weight(det, [x["tgt"][0], x["prev"][0]]).half(),
                                z0=V.encode(vae, x["tgt"])[0].half().cpu(),
                                ctrl=V.control(vae, x["prev"], x["hole"])[0].half().cpu()), tmp)
            tmp.rename(dst)
            if n % 50 == 0:
                print(f"latents {n}/{len(paths)}", flush=True)


def encode_missions(args, repo: str, cache: Path, dev: str) -> None:
    """Latents of every mission with clips; with --follow, of each mission as soon as it is built."""
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.bfloat16).to(dev)
    det = V.person_detector(dev)
    todo = [*SPLITS["val"], *SPLITS["train"]]
    t_new = time.time()
    while todo:
        for m in list(todo):
            if (cache / m / ".done").exists():
                todo.remove(m)
            elif not args.follow or (args.data / m / "done").exists():
                paths = sorted(p for p in (args.data / m).glob("*.npz") if ".tmp" not in p.name)
                if paths:
                    cache_latents(paths, args.data, cache, vae, det, args.max_hole)
                    (cache / m / ".done").touch()
                    if args.latent_archive:
                        archive_latents(cache / m, args.latent_archive)
                    print(f"latents of {m} ready, {len(todo) - 1} missions left", flush=True)
                todo.remove(m)
                t_new = time.time()
        if todo and (not args.follow or time.time() - t_new > 3600):  # a mission that failed never arrives
            print("no latents for", todo)
            break
        if todo:
            time.sleep(10 if args.follow else 0)


def restore_latents(cache: Path, archive: Path) -> None:
    """The latent cache also lives in permanent storage, one tar per mission. The 1.3B and the 14B
    model share the VAE, so a second machine needs only these tars, not the raw data."""
    for a in sorted(archive.glob("*.tar")):
        if not (cache / a.stem).exists():
            cache.mkdir(parents=True, exist_ok=True)
            with tarfile.open(a) as tar:
                tar.extractall(cache)


def archive_latents(folder: Path, archive: Path) -> None:
    a = archive / f"{folder.name}.tar"
    if folder.exists() and not a.exists():
        archive.mkdir(parents=True, exist_ok=True)
        with tarfile.open(a.with_suffix(f".part{os.getpid()}"), "w") as tar:
            tar.add(folder, arcname=folder.name)
        a.with_suffix(f".part{os.getpid()}").rename(a)


def usable(cache: Path, split: str) -> list[Path]:
    return sorted(p for m in SPLITS[split] for p in (cache / m).glob("*.pt") if p.stat().st_size > 10_000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", type=int, default=0, choices=(0, 4, 8), help="bits of the frozen weights, 0 = bf16")
    ap.add_argument("--data", type=Path, default=Path("datasets/real_v1"))
    ap.add_argument("--cache", type=Path, default=None, help="latent cache, default <data>_latents")
    ap.add_argument("--latent-archive", type=Path, help="permanent copy of the latent cache")
    ap.add_argument("--latents-only", action="store_true", help="stop after caching latents")
    ap.add_argument("--follow", action="store_true", help="only encode latents, mission by mission while they are built")
    ap.add_argument("--grow", action="store_true", help="train on the latents that exist and pick up new ones on the way")
    ap.add_argument("--min-clips", type=int, default=150, help="with --grow: start when this many training clips exist")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", choices=list(V.MODELS), default="14B")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4000, help="optimizer steps (cosine schedule)")
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--sample-every", type=int, default=400, help="0 = never")
    ap.add_argument("--n-sample", type=int, default=6)
    ap.add_argument("--max-oom", type=int, default=50, help="stop after this many steps without enough memory")
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--max-hole", type=float, default=0.6)
    args = ap.parse_args()
    from diffusers import AutoencoderKLWan

    t_start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    repo, dev = V.MODELS[args.model], "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    emb = args.out / "text.pt"
    if not emb.exists():
        torch.save(V.text_embedding(repo, [V.PROMPT, V.NEGATIVE]), emb)
        torch.cuda.empty_cache()
    ctx = torch.load(emb)[:1].to(dev, torch.bfloat16)

    cache = args.cache or args.data.with_name(args.data.name + "_latents")
    if args.latent_archive:
        restore_latents(cache, args.latent_archive)
    if args.grow:  # another process (--follow) writes the latents while this one trains
        ready = lambda: all((cache / m / ".done").exists() for m in SPLITS["val"]) and len(usable(cache, "train")) >= args.min_clips
        while not ready():
            time.sleep(10)
        t_start = time.time()
    elif any(clip_paths(args.data, sp) for sp in ("train", "val")):  # absent on a machine that has only latents
        encode_missions(args, repo, cache, dev)
    if args.latents_only or args.follow:
        return
    train, val = usable(cache, "train"), usable(cache, "val")
    val = val[:: max(1, len(val) // args.n_val)][: args.n_val]
    assert train and val, "no clips"
    torch.cuda.empty_cache()
    print(f"{len(train)} training clips, {len(val)} validation clips", flush=True)

    dit = V.load_dit(repo, dev, args.quant)
    params = V.add_lora(dit, args.rank)
    dit.enable_gradient_checkpointing()
    dit.train()
    print(f"base {sum(p.numel() for p in dit.parameters()) / 1e9:.1f} B, LoRA {sum(p.numel() for p in params) / 1e6:.0f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2, fused=True)
    lr_at = lambda s: min(1, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    step, best, last = 0, float("inf"), args.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu")
        V.load_lora(dit, ck["lora"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print("resumed at step", step, flush=True)

    load = lambda p: {k: v[None].to(dev).float() for k, v in torch.load(p).items()}
    log = open(args.out / "log.jsonl", "a")

    @torch.no_grad()
    def validate() -> float:
        dit.eval()
        tot, n = 0.0, 0
        for j, p in enumerate(val):
            b = load(p)
            for s in (0.3, 0.6, 0.9):
                eps = torch.randn(b["z0"].shape, generator=torch.Generator().manual_seed(j)).to(dev)
                tot += V.flow_loss(dit, b["z0"], b["ctrl"], ctx, torch.tensor(s), eps, b["w"]).item()
                n += 1
        dit.train()
        return tot / n

    def sample_quality() -> dict | None:
        """LPIPS / PSNR of real samples on validation clips. The flow loss alone can improve while the
        images get blurrier; step 0 is the pretrained model, the score to beat."""
        import lpips

        clips = [args.data / p.relative_to(cache).with_suffix(".npz") for p in val]
        pairs = [(p, c) for p, c in zip(val, clips) if c.exists()]
        pairs = pairs[:: max(1, len(pairs) // args.n_sample)][: args.n_sample]
        if not pairs:
            return None
        dit.eval()
        vae = lp = None
        try:
            with torch.no_grad():
                zs = [V.sample(dit, load(p)["ctrl"], ctx, 20, 0) for p, _ in pairs]
                torch.cuda.empty_cache()
                vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.bfloat16).to(dev)
                lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
                L, P = [], []
                for z, (_, c) in zip(zs, pairs):
                    o, g = V.decode(vae, z)[0].transpose(0, 1), V.load_clip(c)["tgt"].to(dev).transpose(0, 1)
                    L.append(lp(o * 2 - 1, g * 2 - 1).mean().item())
                    P.append(-10 * math.log10(((o - g) ** 2).mean().item()))
            return dict(step=step, sample_lpips=sum(L) / len(L), sample_psnr=sum(P) / len(P), clips=len(L))
        except torch.cuda.OutOfMemoryError:
            print("sample check skipped: out of memory", flush=True)
            return None
        finally:
            del vae, lp
            torch.cuda.empty_cache()
            dit.train()

    def report_samples() -> None:
        q = sample_quality() if args.sample_every else None
        if q:
            print({k: round(x, 4) for k, x in q.items()}, flush=True)
            log.write(json.dumps(q) + "\n")
            log.flush()

    def save(v: float) -> None:
        nonlocal best
        info = dict(step=str(step), rank=str(args.rank), model=args.model)
        if step % 400 == 0:  # the flow loss can prefer a blurry model, so eval_real.py also compares these by LPIPS
            save_file({k: x.half() for k, x in V.lora_state(dit).items()}, args.out / f"step_{step:05d}.safetensors", metadata=info)
        if v < best:
            best = v
            save_file(V.lora_state(dit), args.out / "best.safetensors", metadata=info)
        tmp = last.with_suffix(".tmp")
        torch.save(dict(lora=V.lora_state(dit), opt=opt.state_dict(), step=step, best=best), tmp)
        tmp.rename(last)

    if step == 0:
        v = validate()
        print(f"step 0 (VACE without LoRA) val {v:.4f}", flush=True)
        log.write(json.dumps(dict(step=0, val=v)) + "\n")
        report_samples()
    run, t0, ooms = [], time.time(), 0
    while step < args.steps and time.time() - t_start < args.hours * 3600:
        g = torch.Generator().manual_seed(step)
        for grp in opt.param_groups:
            grp["lr"] = args.lr * lr_at(step)
        if args.grow and step % 25 == 0 and len(now := usable(cache, "train")) != len(train):
            train = now
            print(f"step {step}: {len(train)} training clips", flush=True)
        try:
            for k in torch.randint(len(train), (args.accum,), generator=g).tolist():
                b = load(train[k])
                sigma = V.shift_sigma(torch.rand((), generator=g))
                loss = V.flow_loss(dit, b["z0"], b["ctrl"], ctx, sigma, torch.randn_like(b["z0"]), b["w"])
                (loss / args.accum).backward()
                run.append(loss.item())
        except torch.cuda.OutOfMemoryError:  # other processes share the GPU: give up this step, not the run
            loss = b = None
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            ooms += 1
            print(f"step {step}: out of memory ({ooms})", flush=True)
            if ooms > args.max_oom:
                raise
            time.sleep(20)
            continue
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if not math.isfinite(gn):
            raise RuntimeError(f"gradient norm {gn} at step {step}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            r = dict(step=step, loss=sum(run) / max(1, len(run)), gn=gn, s_per_step=(time.time() - t0) / 20,
                     gb=torch.cuda.max_memory_allocated() / 1e9, h=(time.time() - t_start) / 3600)
            print({k: round(v, 4) for k, v in r.items()}, flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
            run, t0 = [], time.time()
        if step % args.eval_every == 0:
            v = validate()
            save(v)
            print(f"step {step} val {v:.4f} best {best:.4f}", flush=True)
            log.write(json.dumps(dict(step=step, val=v)) + "\n")
            if args.sample_every and step % args.sample_every == 0:
                report_samples()
            t0 = time.time()
    save(validate())
    print("done at step", step, "best val", round(best, 4))


if __name__ == "__main__":
    main()
