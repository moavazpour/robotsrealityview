"""Live status of the whole Isaac pipeline in one terminal screen. Ctrl+C quits (nothing is stopped).

  1. dataset generation (Isaac Sim container)   2. training prep (features per episode)
  3. training run isaac_c5                       4. evaluation + demo videos

Usage (server):  cd ~/RobotsRealityView && .venv/bin/python scripts/pipeline_status.py
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.expanduser("~/dataset/isaac_rv_v1"))
ap.add_argument("--repo", default=os.path.expanduser("~/RobotsRealityView"))
ap.add_argument("--run", default="isaac_c5")
ap.add_argument("--interval", type=float, default=5)
ap.add_argument("--steps", type=int, default=50000)
a = ap.parse_args()
src, repo = Path(a.src), Path(a.repo)
run = repo / "runs" / a.run
G, Y, R, D, B, X = "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"


def bar(f, w=40):
    f = min(max(f, 0.0), 1.0)
    return "█" * int(f * w) + "░" * (w - int(f * w))


def hms(s):
    if s is None or s == float("inf") or s < 0:
        return "--"
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m"


def tail(p, n):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 20000))
            return [l.decode(errors="replace").rstrip() for l in f.read().splitlines()[-n:]]
    except OSError:
        return []


def state(done, active):
    return f"{G}DONE{X}" if done else (f"{Y}RUNNING{X}" if active else f"{D}waiting{X}")


def proc_alive(pattern):
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


gen_hist, train_hist = [], []
try:
    while True:
        now = time.time()
        L = [f"{B}Isaac Reality-View pipeline{X}   {time.strftime('%Y-%m-%d %H:%M:%S')}   "
             f"disk free {shutil.disk_usage(src if src.exists() else '/').free / 1e9:.0f} GB", ""]

        # ---- 1. generation
        plan = json.load(open(src / "plan.json")) if (src / "plan.json").exists() else {"episodes": [], "ep_frames": 300}
        n_ep, fpe = len(plan["episodes"]), plan["ep_frames"]
        done_eps = [e for e in plan["episodes"] if (src / e["split"] / e["id"]).exists()]
        skipped = len(list(src.glob("*/*.skipped")))
        cur = sum(len(os.listdir(p / "chase")) for p in src.glob("*/*.partial") if (p / "chase").exists())
        frames, total = len(done_eps) * fpe + cur, max((n_ep - skipped) * fpe, 1)
        gen_hist = [h for h in gen_hist if now - h[0] < 600] + [(now, frames)]
        dt = gen_hist[-1][0] - gen_hist[0][0]
        fps = (gen_hist[-1][1] - gen_hist[0][1]) / dt if dt > 30 else 0
        gen_done = (src / "ALL_DONE").exists()
        n_gen = len(subprocess.run(["docker", "ps", "-q", "-f", "name=rrv_isaacgen"],
                                   capture_output=True, text=True).stdout.split())
        gen_on = n_gen > 0
        by = {}
        for e in done_eps:
            by[e["env"]] = by.get(e["env"], 0) + 1
        L += [f"{B}1. dataset generation{X}  [{state(gen_done, gen_on)}]   generators running: {n_gen}",
              f"   {bar(frames / total)} {frames / total:6.1%}",
              f"   episodes {len(done_eps)}/{n_ep - skipped}  (skipped {skipped})   frames {frames}/{total}",
              f"   speed {fps:4.2f} frames/s   ETA {hms((total - frames) / fps) if fps else '--'}",
              f"   per environment: " + (", ".join(f"{k} {v}" for k, v in sorted(by.items())) or "-")]
        gl = tail(src / "generator.log", 1)
        if gl:
            L.append(f"   {D}last: {gl[0][:100]}{X}")
        L.append("")

        # ---- 2. prep
        prepped = len(list((repo / "datasets" / "isaac_v1").glob("*/features/DONE")))
        pipe_on = proc_alive("[i]saac_pipeline.sh")
        prep_on = proc_alive("[i]saac_prep.py")
        prep_done = gen_done and prepped >= len(done_eps)
        L += [f"{B}2. training prep{X}  [{state(prep_done, prep_on)}]   pipeline script: "
              f"{G + 'alive' + X if pipe_on else R + 'NOT RUNNING' + X}",
              f"   {bar(prepped / max(n_ep - skipped, 1))}  {prepped} / {n_ep - skipped} episodes ready for training", ""]

        # ---- 3. training
        recs = []
        mf = run / "metrics.jsonl"
        if mf.exists():
            for l in open(mf):
                try:
                    recs.append(json.loads(l))
                except ValueError:
                    pass
        tl = repo / "logs" / f"train_{a.run}.log"
        tr_done = any(l.startswith("done:") for l in tail(tl, 5))
        tr_on = proc_alive(f"[t]rain_multi.py --name {a.run}")
        steps = [r for r in recs if "train_loss" in r]
        evals = [r for r in recs if "warm_lpips" in r]
        step = steps[-1]["step"] if steps else 0
        L.append(f"{B}3. training {a.run}{X}  [{state(tr_done, tr_on)}]")
        L.append(f"   {bar(step / a.steps)} step {step} / {a.steps}")
        if steps:
            sps = steps[-1].get("steps_per_s", 0)
            train_hist = [h for h in train_hist if now - h[0] < 900] + [(now, step)]
            L.append(f"   loss {steps[-1]['train_loss']:.4f}   {sps:.2f} it/s   ETA {hms((a.steps - step) / sps) if sps else '--'}"
                     f"   GPU mem {steps[-1].get('gpu_mem_gb', 0):.1f} GB")
        if evals:
            best = min(evals, key=lambda r: r["warm_lpips"])
            e = evals[-1]
            L.append(f"   last eval @ {e['step']}: LPIPS {e['warm_lpips']:.3f}  PSNR {e.get('warm_psnr', 0):.2f}  "
                     f"SSIM {e.get('warm_ssim', 0):.3f}   (best LPIPS {best['warm_lpips']:.3f} @ {best['step']})")
        last = [l for l in tail(tl, 30) if "Error" in l or "Traceback" in l]
        if last and not tr_on and not tr_done:
            L.append(f"   {R}{last[-1][:100]}{X}")
        L.append("")

        # ---- 4. evaluation
        ev = repo / "outputs" / "eval" / a.run
        ev_done = (ev / "final" / "results.json").exists() and (ev / "final_taesd" / "results.json").exists()
        ev_on = proc_alive("[i]saac_eval.py")
        vids = len(list((ev / "final").glob("*_demo.mp4"))) if (ev / "final").exists() else 0
        L.append(f"{B}4. evaluation + demo videos{X}  [{state(ev_done, ev_on)}]   videos {vids}")
        if (ev / "final" / "results.json").exists():
            for split, m in json.load(open(ev / "final" / "results.json"))["summary"].items():
                L.append(f"   {split:10s} model LPIPS {m['model_lpips']:.3f}  PSNR {m['model_psnr']:.2f}   |  "
                         f"prior LPIPS {m['prior_lpips']:.3f}  PSNR {m['prior_psnr']:.2f}")
        L.append("")

        L.append(f"{D}pipeline log:{X}")
        L += [f"   {D}{l[:110]}{X}" for l in tail(repo / "logs" / "isaac_pipeline.log", 4)]
        L.append(f"\n{D}Ctrl+C quits this view only (everything keeps running){X}")
        sys.stdout.write("\033[2J\033[H" + "\n".join(L) + "\n")
        sys.stdout.flush()
        time.sleep(a.interval)
except KeyboardInterrupt:
    print()
