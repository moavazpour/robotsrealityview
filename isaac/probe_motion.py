from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.storage.native import get_assets_root_path
from pxr import Usd, UsdSkel
ROOT = get_assets_root_path()
for f in ("Worker_Idle_Pose.usd", "TrafficGuard_M.usd"):
    s = Usd.Stage.Open(ROOT + "/Isaac/People/Characters/Reallusion/Worker/Motions/" + f)
    print("FILE", f, "default", s.GetDefaultPrim().GetPath() if s.GetDefaultPrim() else None, s.GetStartTimeCode(), s.GetEndTimeCode(), s.GetTimeCodesPerSecond())
    for p in s.Traverse():
        if p.IsA(UsdSkel.Animation) or p.IsA(UsdSkel.Skeleton) or p.IsA(UsdSkel.Root) or p.GetTypeName() in ("Xform", "Scope", ""):
            extra = ""
            if p.IsA(UsdSkel.Animation):
                j = UsdSkel.Animation(p).GetJointsAttr().Get(); extra = f"joints {len(j)} {list(j)[:3]}"
            print("  ", p.GetPath(), p.GetTypeName(), extra)
s = Usd.Stage.Open(ROOT + "/Isaac/People/Characters/Reallusion/Worker/Worker.usd")
for p in s.Traverse():
    if p.IsA(UsdSkel.Skeleton) or p.IsA(UsdSkel.Root):
        print("WORKER", p.GetPath(), p.GetTypeName(), UsdSkel.BindingAPI(p).GetAnimationSourceRel().GetTargets())
app.close()
