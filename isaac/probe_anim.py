"""Debug: why does the walk animation not deform the characters?"""
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RaytracedLighting"})
import numpy as np
import omni.client
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.storage.native import get_assets_root_path
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdSkel

ROOT = get_assets_root_path()
ctx = omni.usd.get_context(); ctx.new_stage(); stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, "Z"); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.SetTimeCodesPerSecond(30); stage.SetStartTimeCode(0); stage.SetEndTimeCode(100000)
UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(1500)
r, es = omni.client.list(ROOT + "/Isaac/People/Characters")
print("CHARS", [e.relative_path for e in es])
anim_path = ROOT + "/Isaac/People/Animations/stand_walk_loop_in_place.skelanim.usd"
for d in ("Reallusion/Worker/Motions", "Reallusion/Worker", "Reallusion/Debra", "original_male_adult_construction_01"):
    r, es = omni.client.list(ROOT + "/Isaac/People/Characters/" + d); print("LS", d, [e.relative_path for e in es][:30])
astage = Usd.Stage.Open(anim_path)
ap = astage.GetDefaultPrim()
print("ANIM default prim", ap.GetPath(), ap.GetTypeName(), [c.GetPath() for c in ap.GetChildren()][:5])
anims = [p for p in astage.Traverse() if p.IsA(UsdSkel.Animation)]
print("ANIM prims", [str(a.GetPath()) for a in anims][:3])
aj = UsdSkel.Animation(anims[0]).GetJointsAttr().Get() if anims else []
print("ANIM joints", len(aj), list(aj)[:6])
variants = []
for k, c in enumerate(("original_male_adult_construction_01", "original_female_adult_business_02")):
    r, es = omni.client.list(ROOT + f"/Isaac/People/Characters/{c}")
    files = [e.relative_path for e in es if e.relative_path.endswith(".usd")]
    print("FILES", c, files)
    prim = stage.DefinePrim(f"/World/p{k}", "Xform")
    child = stage.DefinePrim(f"/World/p{k}/asset", "Xform")
    child.GetReferences().AddReference(ROOT + f"/Isaac/People/Characters/{c}/{files[0]}")
    for _ in range(3):
        app.update()
    skels = [x for x in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if x.IsA(UsdSkel.Skeleton)]
    roots = [x for x in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if x.IsA(UsdSkel.Root)]
    sj = UsdSkel.Skeleton(skels[0]).GetJointsAttr().Get()
    print("SKEL", c, skels[0].GetPath(), "instance_proxy", skels[0].IsInstanceProxy(), "joints", len(sj), list(sj)[:6])
    print("  existing animSource", UsdSkel.BindingAPI(skels[0]).GetAnimationSourceRel().GetTargets(),
          "root", roots[0].GetPath() if roots else None)
    a = stage.DefinePrim(f"/World/anim{k}", "SkelAnimation")
    a.GetReferences().AddReference(anim_path, anims[0].GetPath() if anims else ap.GetPath())
    for target in (skels[0], roots[0]):
        try:
            UsdSkel.BindingAPI.Apply(target).CreateAnimationSourceRel().SetTargets([a.GetPath()])
            print("  bound on", target.GetPath(), UsdSkel.BindingAPI(target).GetAnimationSourceRel().GetTargets())
        except Exception as ex:
            print("  bind fail", target.GetPath(), ex)
    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(k * 2.0, 4.0, 0))
cam = UsdGeom.Camera.Define(stage, "/World/cam"); cam.CreateFocalLengthAttr(18.0); cam.CreateHorizontalApertureAttr(20.0)
x = UsdGeom.Xformable(cam); x.AddTranslateOp().Set(Gf.Vec3d(1.0, -1.0, 1.0)); x.AddRotateXYZOp().Set(Gf.Vec3f(90, 0, 0))
rp = rep.create.render_product("/World/cam", (512, 384))
an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rp)
tl = omni.timeline.get_timeline_interface()
fr = []
for tt in (0.0, 0.4, 0.8):
    tl.set_current_time(tt)
    for _ in range(2):
        app.update()
    rep.orchestrator.step(rt_subframes=2, delta_time=0.0)
    fr.append(np.asarray(an.get_data())[..., :3])
Image.fromarray(np.concatenate(fr, 1)).save("/rrv/isaac_test/anim_debug.jpg")
print("DONE_ANIM", flush=True)
app.close()
