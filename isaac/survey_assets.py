"""List what the Isaac asset server offers (environments, robots, people, props). Run inside Isaac Sim."""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import omni.client
from isaacsim.storage.native import get_assets_root_path
root = get_assets_root_path()

def ls(path, depth, pre=""):
    res, entries = omni.client.list(path)
    if res != omni.client.Result.OK:
        print(pre + "!! " + path, res); return
    for e in entries:
        full = path + "/" + e.relative_path
        is_dir = e.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN
        if is_dir and depth > 0:
            print(pre + e.relative_path + "/")
            ls(full, depth - 1, pre + "  ")
        elif e.relative_path.endswith((".usd", ".usda", ".usdc")):
            print(pre + e.relative_path, round(e.size / 1e6, 1), "MB")
        elif is_dir:
            print(pre + e.relative_path + "/ ...")

for sub, d in (("Isaac/Environments", 2), ("Isaac/Robots", 2), ("Isaac/People", 3), ("Isaac/Props", 1),
               ("NVIDIA/Assets/Scenes", 2)):
    print("=====", sub)
    ls(root.rsplit("/Assets/Isaac", 1)[0] + "/Assets/" + sub if sub.startswith("NVIDIA") else root + "/" + sub, d)
import omni.kit.app
mgr = omni.kit.app.get_app().get_extension_manager()
print("===== exts", [e["id"] for e in mgr.get_extensions() if any(k in e["id"] for k in ("people", "agent", "anim", "replicator"))])
app.close()
