"""Probe robots / characters / props: bounding boxes, forward axis, skeletons; test a walk animation.
Writes /rrv/isaac_test/assets.json and assets_*.jpg."""
import json

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RaytracedLighting"})
import numpy as np
import omni.client
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.storage.native import get_assets_root_path
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdSkel

ROOT = get_assets_root_path()
out = {}
for mod in ("scipy", "cv2", "skimage"):
    try:
        __import__(mod); out[f"has_{mod}"] = True
    except Exception:
        out[f"has_{mod}"] = False


def ls(path):
    r, es = omni.client.list(ROOT + path)
    return [e.relative_path for e in es] if r == omni.client.Result.OK else []


out["props"] = {d: ls(f"/Isaac/Props/{d}") for d in ("Pallet", "KLT_Bin", "Forklift", "Dolly", "Blocks", "Shapes", "Mounts")}
out["boxes"] = ls("/Isaac/Environments/Digital_Twin_Warehouse/Shipping/Cardboard_Boxes")[:20]
out["crates"] = ls("/Isaac/Environments/Digital_Twin_Warehouse/Shipping/Wood_Crates")[:10]
out["skies"] = {d: ls(f"/Isaac/Environments/Skies/{d}") for d in ("Clear", "Cloudy", "DomeLights/Clear")}
out["unitree"] = ls("/Isaac/Robots/Unitree")
ROBOTS = {
    "carter": "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd",
    "jackal": "/Isaac/Robots/Clearpath/Jackal/jackal.usd",
    "dingo": "/Isaac/Robots/Clearpath/Dingo/dingo.usd",
    "iwhub": "/Isaac/Robots/Idealworks/iwhub/iw_hub.usd",
    "limo": "/Isaac/Robots/AgilexRobotics/limo/limo.usd",
    "anymal_d": "/Isaac/Robots/ANYbotics/anymal_d/anymal_d.usd",
    "spot": "/Isaac/Robots/BostonDynamics/spot/spot.usd",
    "x30": "/Isaac/Robots/DeepRobotics/X30/X30.usd",
    "gr1": "/Isaac/Robots/FourierIntelligence/GR-1/GR1_T2.usd",
    "digit": "/Isaac/Robots/Agility/Digit/digit_v4.usd",
    "neo": "/Isaac/Robots/1X/Neo/Neo.usd",
    "t1": "/Isaac/Robots/BoosterRobotics/BoosterT1/T1_locomotion.usd",
}
for d in ("NVIDIA/NovaCarter", "Idealworks/iwhub", "FourierIntelligence/GR-1", "Unitree/H1", "Unitree/G1", "Unitree/Go2", "Unitree/B2"):
    out[f"ls_{d}"] = [f for f in ls(f"/Isaac/Robots/{d}") if f.endswith((".usd", ".usda"))]

ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, "Z"); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(1500)
bbc = lambda: UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
out["robots"] = {}
for k, (name, p) in enumerate(ROBOTS.items()):
    prim = stage.DefinePrim(f"/World/r_{name}", "Xform")
    stage.DefinePrim(f"/World/r_{name}/asset", "Xform").GetReferences().AddReference(ROOT + p)
    for _ in range(3):
        app.update()
    r = bbc().ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        out["robots"][name] = None; prim.SetActive(False); continue
    lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
    out["robots"][name] = dict(min=lo.round(3).tolist(), max=hi.round(3).tolist())
    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(k * 2.0, 0, 0))

# characters + walk animation
chars = [c for c in ls("/Isaac/People/Characters") if c.endswith("_new/") or c.startswith(("F_", "M_"))]
out["chars"] = chars
anim = ROOT + "/Isaac/People/Animations/stand_walk_loop_in_place.skelanim.usd"
cdata = {}
for k, c in enumerate(chars[:4]):
    c = c.rstrip("/")
    files = [f for f in ls(f"/Isaac/People/Characters/{c}") if f.endswith(".usd")]
    if not files:
        continue
    prim = stage.DefinePrim(f"/World/p{k}", "Xform")
    stage.DefinePrim(f"/World/p{k}/asset", "Xform").GetReferences().AddReference(ROOT + f"/Isaac/People/Characters/{c}/{files[0]}")
    for _ in range(3):
        app.update()
    skels = [x for x in Usd.PrimRange(prim) if x.IsA(UsdSkel.Skeleton)]
    roots = [x for x in Usd.PrimRange(prim) if x.IsA(UsdSkel.Root)]
    a = stage.DefinePrim(f"/World/anim{k}", "SkelAnimation")
    a.GetReferences().AddReference(anim)
    if skels:
        UsdSkel.BindingAPI.Apply(skels[0]).CreateAnimationSourceRel().SetTargets([a.GetPath()])
    r = bbc().ComputeWorldBound(prim).ComputeAlignedRange()
    cdata[c] = dict(file=files[0], skel=[str(s.GetPath()) for s in skels][:2], roots=[str(s.GetPath()) for s in roots][:2],
                    min=np.array(r.GetMin()).round(2).tolist(), max=np.array(r.GetMax()).round(2).tolist())
    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(k * 1.5, 6.0, 0))
out["char_data"] = cdata
ta = Usd.Stage.Open(anim)
out["anim_timecodes"] = [ta.GetStartTimeCode(), ta.GetEndTimeCode(), ta.GetTimeCodesPerSecond()]

cam = UsdGeom.Camera.Define(stage, "/World/cam")
cam.CreateFocalLengthAttr(10.0); cam.CreateHorizontalApertureAttr(20.0)
x = UsdGeom.Xformable(cam); x.AddTranslateOp().Set(Gf.Vec3d(len(ROBOTS), -14, 6)); x.AddRotateXYZOp().Set(Gf.Vec3f(70, 0, 0))
cam2 = UsdGeom.Camera.Define(stage, "/World/cam2")
cam2.CreateFocalLengthAttr(18.0); cam2.CreateHorizontalApertureAttr(20.0)
x = UsdGeom.Xformable(cam2); x.AddTranslateOp().Set(Gf.Vec3d(2.25, 1.0, 1.2)); x.AddRotateXYZOp().Set(Gf.Vec3f(85, 0, 0))
rps = [rep.create.render_product("/World/cam", (1024, 512)), rep.create.render_product("/World/cam2", (768, 384))]
anns = []
for rp in rps:
    an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rp); anns.append(an)
tl = omni.timeline.get_timeline_interface()
frames = []
for i, tt in enumerate((0.0, 0.25, 0.5)):
    tl.set_current_time(tt)
    rep.orchestrator.step(rt_subframes=2)
    imgs = [np.asarray(a.get_data())[..., :3] for a in anns]
    if i == 0:
        Image.fromarray(imgs[0]).save("/rrv/isaac_test/assets_robots.jpg")
    frames.append(imgs[1])
Image.fromarray(np.concatenate(frames, 0)).save("/rrv/isaac_test/assets_people_anim.jpg")
json.dump(out, open("/rrv/isaac_test/assets.json", "w"), indent=1)
print("DONE_ASSETS", flush=True)
app.close()
