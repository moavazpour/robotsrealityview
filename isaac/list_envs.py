"""List environment folders on the Isaac asset server (for picking new scenes)."""
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import omni.client  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402

ROOT = get_assets_root_path()


def walk(p, depth):
    r, es = omni.client.list(ROOT + p)
    if r != omni.client.Result.OK:
        print("FAIL", p, r)
        return
    for e in es:
        q = p.rstrip("/") + "/" + e.relative_path
        if e.relative_path.endswith((".usd", ".usda", ".usdc")):
            print("USD", q, flush=True)
        elif depth > 0 and "." not in e.relative_path:
            walk(q, depth - 1)


walk("/Isaac/Environments", 3)
for p in ("/Isaac/Robots/Clearpath", "/Isaac/Robots/AgilexRobotics"):
    walk(p, 2)
app.close()
