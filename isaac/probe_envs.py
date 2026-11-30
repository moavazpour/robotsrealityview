"""Probe candidate environments: units, bounds, and a top-down orthographic height map (cameras below
the ceiling see only what a robot could bump into). Writes /rrv/isaac_test/env_<name>.png + json."""
import json
import sys
import time

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RaytracedLighting"})
import numpy as np
import omni.replicator.core as rep
import omni.usd
from isaacsim.storage.native import get_assets_root_path
from PIL import Image
from pxr import Gf, Usd, UsdGeom

ROOT = get_assets_root_path()
ENVS = {
    "full_warehouse": "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
    "warehouse_shelves": "/Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd",
    "warehouse_forklifts": "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd",
    "digital_twin_warehouse": "/Isaac/Environments/Digital_Twin_Warehouse/small_warehouse_digital_twin.usd",
    "hospital": "/Isaac/Environments/Hospital/hospital.usd",
    "office": "/Isaac/Environments/Office/office.usd",
}
names = sys.argv[1:] or list(ENVS)
for name in names:
    t = time.time()
    ctx = omni.usd.get_context()
    ctx.open_stage(ROOT + ENVS[name])
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    up = UsdGeom.GetStageUpAxis(stage)
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
        .ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    lo, hi = np.array(bb.GetMin()), np.array(bb.GetMax())
    info = dict(name=name, load_s=round(time.time() - t, 1), mpu=mpu, up=up, min=lo.tolist(), max=hi.tolist())
    print("ENV", json.dumps(info), flush=True)
    # top-down orthographic depth from 2.2 m above z=0 (scene units)
    s = 1.0 / mpu
    cx, cy = (lo[:2] + hi[:2]) / 2
    W = float(min(hi[0] - lo[0], 400 * s)); H = float(min(hi[1] - lo[1], 400 * s))
    res = 1024
    cam = UsdGeom.Camera.Define(stage, "/World/probe_cam")
    cam.CreateProjectionAttr("orthographic")
    side = max(W, H)
    cam.CreateHorizontalApertureAttr(side * 10.0)
    cam.CreateVerticalApertureAttr(side * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01 * s, 20 * s))
    x = UsdGeom.Xformable(cam)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 2.2 * s))
    rp = rep.create.render_product("/World/probe_cam", (res, res))
    dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    dep.attach(rp); rgb.attach(rp)
    for _ in range(4):
        rep.orchestrator.step(rt_subframes=2)
    d = np.asarray(dep.get_data()) * mpu
    im = np.asarray(rgb.get_data())[..., :3]
    fin = np.isfinite(d)
    print("DEPTH", name, "finite", round(float(fin.mean()), 3), "pct", np.percentile(d[fin], [1, 10, 50, 90, 99]).round(2).tolist()
          if fin.any() else None, flush=True)
    vis = np.clip(np.nan_to_num(d, nan=0, posinf=0) / 3.0, 0, 1)
    Image.fromarray(np.concatenate([im, (np.stack([vis] * 3, -1) * 255).astype(np.uint8)], 1)).save(f"/rrv/isaac_test/env_{name}.jpg")
    json.dump(info | dict(side=side, center=[cx, cy]), open(f"/rrv/isaac_test/env_{name}.json", "w"))
    rp.destroy()
app.close()
