"""Live progress of the Isaac dataset generator: episodes / frames done, speed, ETA, disk. Ctrl+C quits.
Usage (server): .venv/bin/python isaac/gen_status.py [--out ~/dataset/isaac_rv_v1]"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.expanduser("~/dataset/isaac_rv_v1"))
ap.add_argument("--interval", type=float, default=5)
a = ap.parse_args()
out = Path(a.out)


def bar(f, w=40):
    return "█" * int(f * w) + "░" * (w - int(f * w))


hist = []
try:
    while True:
        plan = json.load(open(out / "plan.json")) if (out / "plan.json").exists() else {"episodes": [], "ep_frames": 300}
        n_ep = len(plan["episodes"]); fpe = plan["ep_frames"]
        done = [e for e in plan["episodes"] if (out / e["split"] / e["id"]).exists()]
        skipped = list(out.glob("*/*.skipped"))
        partial = list(out.glob("*/*.partial"))
        cur = 0
        for p in partial:
            d = p / "chase"
            cur += len(os.listdir(d)) if d.exists() else 0
        frames = len(done) * fpe + cur
        total = (n_ep - len(skipped)) * fpe
        now = time.time()
        hist = [h for h in hist if now - h[0] < 300] + [(now, frames)]
        dt = hist[-1][0] - hist[0][0]
        fps = (hist[-1][1] - hist[0][1]) / dt if dt > 0 else 0
        eta = (total - frames) / fps if fps > 0 else float("inf")
        running = subprocess.run(["docker", "ps", "-q", "-f", "name=rrv_isaacgen"], capture_output=True, text=True).stdout.strip()
        by = {}
        for e in done:
            by.setdefault(e["env"], 0); by[e["env"]] += 1
        lines = [f"Isaac Reality-View dataset   {time.strftime('%H:%M:%S')}   generator: {'RUNNING' if running else 'stopped'}", "",
                 f"  {bar(frames / max(total, 1))}  {frames / max(total, 1):6.1%}",
                 f"  frames {frames} / {total}    episodes {len(done)} / {n_ep - len(skipped)} (skipped {len(skipped)})",
                 f"  speed {fps:4.2f} frames/s    ETA {'--' if eta == float('inf') else time.strftime('%H:%M:%S', time.gmtime(eta))}"
                 f"    disk free {shutil.disk_usage(out).free / 1e9:.0f} GB", "",
                 "  per environment: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())), ""]
        log = out / "generator.log"
        if log.exists():
            lines += ["  last log lines:"] + ["    " + l.rstrip()[:110] for l in open(log).readlines()[-6:]]
        lines.append("\n  Ctrl+C to quit (the generator keeps running)")
        sys.stdout.write("\033[2J\033[H" + "\n".join(lines) + "\n"); sys.stdout.flush()
        time.sleep(a.interval)
except KeyboardInterrupt:
    print()
