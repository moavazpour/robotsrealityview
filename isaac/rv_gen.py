"""Isaac Sim dataset generator for Reality View (chase-camera view synthesis), resumable.

Each EPISODE = one environment + one ego robot (wheeled / quadruped / humanoid) driving a collision-free
path for EP_FRAMES frames at FPS, with random people walking, other robots / forklifts moving, random
static clutter and random lighting. Per frame it records
  ego/cam{0..3}/NNNNNN.jpg     4 on-board cameras (front/left/back/right, 360 deg), EGO_RES^2, pinhole
  ego_depth/NNNNNN.npz         their depth (float16 metres, distance to image plane)
  chase/NNNNNN.png             the TRUE chase-camera view (behind + above the robot), CHASE_RES^2
  chase_aux/NNNNNN.npz         chase depth (float16) + ego-robot mask (uint8)
  meta.jsonl                   poses (world <- base / cams / chase, OpenCV camera axes), validity flags
  info.json                    intrinsics, robot, environment, lighting, seeds
Episodes are written to <id>.partial/ and renamed when complete, so an interrupted run (power off,
docker stop) loses at most the episode in progress; on restart every finished episode is skipped and
partial ones are redone. The whole plan (which env / robot / lights / people per episode) is fixed by
plan.json, generated once from a seed.

Run inside the Isaac Sim container (see isaac/run_generator.sh):
    /isaac-sim/python.sh /rrv/isaac/rv_gen.py --out /dataset/isaac_rv_v1
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/dataset/isaac_rv_v1")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--episodes", type=int, default=340)
ap.add_argument("--ep-frames", type=int, default=300)
ap.add_argument("--only", default="", help="run only these episode ids (comma separated)")
ap.add_argument("--orbit", type=float, default=0.0, help="demo: the chase rig orbits the robot, one turn per this "
                "many seconds (0 = always behind the robot, as in training)")
ap.add_argument("--sweep", type=float, default=0.0, help="demo: the chase rig swings left/right about the robot by "
                "+- this many degrees (sine, see --sweep-period)")
ap.add_argument("--sweep-period", type=float, default=20.0, help="seconds per full left-right-left swing")
ap.add_argument("--smooth-yaw", type=float, default=0.5, help="chase rig heading smoothing, s (training: 0.5)")
ap.add_argument("--smooth-pos", type=float, default=0.3, help="chase rig position smoothing, s (training: 0.3)")
ap.add_argument("--set", default="", help="override plan fields of the chosen episodes, e.g. n_people=8,n_clutter=15")
ap.add_argument("--shard", default="0/1", help="i/n: make only plan episodes with index %% n == i "
                "(several generators in parallel, each in its own container)")
ap.add_argument("--max-episodes", type=int, default=0, help="debug: stop after N episodes")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RaytracedLighting"})

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdSkel  # noqa: E402

ROOT = get_assets_root_path()
FPS = 10
EGO_RES, EGO_HFOV = 320, 100.0
CHASE_RES, CHASE_HFOV = 256, 90.0
MAP_RES = 0.05            # m per occupancy cell
OUT = Path(args.out)

# ------------------------------------------------------------------ catalogue
ENVS = {  # name: (asset, split)   office is held out entirely (unseen environment for evaluation)
    "full_warehouse": ("/Isaac/Environments/Simple_Warehouse/full_warehouse.usd", "train"),
    "warehouse_shelves": ("/Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd", "train"),
    "warehouse_forklifts": ("/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd", "train"),
    "digital_twin_warehouse": ("/Isaac/Environments/Digital_Twin_Warehouse/small_warehouse_digital_twin.usd", "train"),
    "hospital": ("/Isaac/Environments/Hospital/hospital.usd", "train"),
    "office": ("/Isaac/Environments/Office/office.usd", "val_unseen"),
}
ROBOTS = {  # name: (asset, class)   (all checked to load, see isaac/probe_assets.py)
    "nova_carter": ("/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd", "wheeled"),
    "jackal": ("/Isaac/Robots/Clearpath/Jackal/jackal.usd", "wheeled"),
    "dingo": ("/Isaac/Robots/Clearpath/Dingo/dingo.usd", "wheeled"),
    "iwhub": ("/Isaac/Robots/Idealworks/iwhub/iw_hub.usd", "wheeled"),
    "limo": ("/Isaac/Robots/AgilexRobotics/limo/limo.usd", "wheeled"),
    "anymal_d": ("/Isaac/Robots/ANYbotics/anymal_d/anymal_d.usd", "quadruped"),
    "spot": ("/Isaac/Robots/BostonDynamics/spot/spot.usd", "quadruped"),
    "x30": ("/Isaac/Robots/DeepRobotics/X30/X30.usd", "quadruped"),
    "go2": ("/Isaac/Robots/Unitree/Go2/go2.usd", "quadruped"),
    "b2": ("/Isaac/Robots/Unitree/B2/b2.usd", "quadruped"),
    "h1": ("/Isaac/Robots/Unitree/H1/h1.usd", "humanoid"),
    "g1": ("/Isaac/Robots/Unitree/G1/g1.usd", "humanoid"),
    "digit": ("/Isaac/Robots/Agility/Digit/digit_v4.usd", "humanoid"),
    "neo": ("/Isaac/Robots/1X/Neo/Neo.usd", "humanoid"),
}
CLASS_SPEED = {"wheeled": (0.5, 1.5), "quadruped": (0.4, 1.2), "humanoid": (0.3, 0.9)}
# Reallusion characters (all share one 101-joint skeleton) + motions made for that skeleton
PEOPLE = ["F_Business_02", "F_Medical_01", "M_Medical_01", "female_adult_police_01_new", "female_adult_police_02",
          "female_adult_police_03_new", "male_adult_construction_01_new", "male_adult_construction_03",
          "male_adult_construction_05_new", "male_adult_police_04"]
PEOPLE_MOTIONS = ["Kitchen_CleanTable_M.usd", "Market_Sales_Assisting_M.usd", "Market_Sales_SortOut_M.usd",
                  "StandingDiscussion_LookingDown_M.usd", "TrafficGuard_M.usd", "Worker_Idle_Pose.usd"]
MOTION_DIR = "/Isaac/People/Characters/Reallusion/Worker/Motions/"
CHAR_YAW = math.pi / 2          # characters face -y in their own frame
CLUTTER = ["/Isaac/Props/Pallet/pallet.usd", "/Isaac/Props/Pallet/o3dyn_pallet.usd", "/Isaac/Props/KLT_Bin/small_KLT.usd",
           "/Isaac/Props/Forklift/forklift.usd", "/Isaac/Props/Dolly/dolly.usd", "/Isaac/Props/Mounts/table.usd",
           "/Isaac/Props/Mounts/textured_table.usd", "/Isaac/Props/Pallet/pallet_holder.usd"]
MOVERS = ["/Isaac/Props/Forklift/forklift.usd", "/Isaac/Props/Dolly/dolly.usd"]


def resolve_people():
    """Character folder -> usd file (checked on the asset server)."""
    import omni.client
    out = {}
    for c in PEOPLE:
        r, es = omni.client.list(ROOT + f"/Isaac/People/Characters/{c}")
        f = [e.relative_path for e in es if e.relative_path.endswith(".usd")] if r == omni.client.Result.OK else []
        if f:
            out[c] = f[0]
    return out


# ------------------------------------------------------------------ plan (deterministic, resumable)
def make_plan():
    rng = random.Random(args.seed)
    envs = list(ENVS)
    robots = list(ROBOTS)
    eps = []
    for i in range(args.episodes):
        env = envs[i % len(envs)]
        split = ENVS[env][1]
        if split == "train" and rng.random() < 0.08:
            split = "val_seen"           # new paths / lights / people in a seen environment
        robot = rng.choice(robots)
        eps.append(dict(
            id=f"ep{i:04d}_{env}_{robot}", env=env, split=split, robot=robot, seed=rng.randrange(1 << 30),
            light_scale=round(rng.uniform(0.3, 1.6), 3), light_temp=round(rng.uniform(3000, 7500)),
            dome=round(rng.uniform(0.0, 1.0), 3),
            n_people=rng.choice([0, 1, 2, 3, 4, 6, 8]), n_movers=rng.choice([0, 0, 1, 2]),
            n_clutter=rng.randrange(0, 16),
            chase_back=round(rng.uniform(0.85, 1.15), 3), chase_up=round(rng.uniform(0.85, 1.15), 3),
        ))
    return dict(seed=args.seed, fps=FPS, ep_frames=args.ep_frames, episodes=eps)


# ------------------------------------------------------------------ USD helpers
def ctx_stage():
    return omni.usd.get_context().get_stage()


def open_env(asset):
    ctx = omni.usd.get_context()
    ctx.open_stage(ROOT + asset)
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    for _ in range(20):
        app.update()
    stage = ctx.get_stage()
    return stage, UsdGeom.GetStageMetersPerUnit(stage)


def bbc():
    return UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])


def set_pose(prim, xyz, yaw, mpu, z_off=0.0):
    x = UsdGeom.Xformable(prim)
    ops = x.GetOrderedXformOps()
    if len(ops) != 2 or ops[0].GetOpName() != "xformOp:translate":
        x.ClearXformOpOrder()
        ops = [x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble), x.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)]
    s = 1.0 / mpu
    ops[0].Set(Gf.Vec3d(xyz[0] * s, xyz[1] * s, (xyz[2] + z_off) * s))
    ops[1].Set(math.degrees(yaw))


def set_matrix(prim, T, mpu):
    """T: 4x4 world <- local in metres, USD camera axes."""
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    M = np.array(T, dtype=float).copy()
    M[:3, 3] /= mpu
    x.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(M.T.tolist()))


def make_camera(stage, path, hfov_deg, res, mpu, near=0.05, far=200.0):
    cam = UsdGeom.Camera.Define(stage, path)
    ap_mm = 20.0
    cam.CreateHorizontalApertureAttr(ap_mm)
    cam.CreateVerticalApertureAttr(ap_mm)
    cam.CreateFocalLengthAttr(ap_mm / 2 / math.tan(math.radians(hfov_deg) / 2))
    cam.CreateClippingRangeAttr(Gf.Vec2f(near / mpu, far / mpu))
    f = res / 2 / math.tan(math.radians(hfov_deg) / 2)
    return cam.GetPrim(), [[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]]


def add_ref(stage, path, asset, offset=None):
    """Our own Xform (we set its pose) with the asset referenced as a child (keeps the asset's own
    xformOps, e.g. unit scaling)."""
    prim = stage.DefinePrim(path, "Xform")
    child = stage.DefinePrim(path + "/asset", "Xform")
    if offset is None:
        child.GetReferences().AddReference(ROOT + asset)
    else:
        child.GetReferences().AddReference(ROOT + asset, offset)
    return prim


def disable_physics(prim):
    """Kinematic playback only: the timeline never plays, but make sure nothing simulates."""
    for p in Usd.PrimRange(prim):
        for attr in ("physics:rigidBodyEnabled", "physxArticulation:articulationEnabled", "physics:jointEnabled",
                     "physics:collisionEnabled"):
            a = p.GetAttribute(attr)
            if a and a.IsValid():
                a.Set(False)


def label(prim, cls):
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, labels=[cls], instance_name="class")
        return
    except Exception:
        pass
    from pxr import Semantics
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(cls)


# ------------------------------------------------------------------ occupancy map (top-down ortho depth)
def render_topdown(stage, mpu, center, side, res, z_cam):
    s = 1.0 / mpu
    cam = UsdGeom.Camera.Define(stage, "/World/_topdown")
    cam.CreateProjectionAttr("orthographic")
    cam.CreateHorizontalApertureAttr(side * s * 10.0)
    cam.CreateVerticalApertureAttr(side * s * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01 * s, 40 * s))
    x = UsdGeom.Xformable(cam)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(center[0] * s, center[1] * s, z_cam * s))
    rp = rep.create.render_product("/World/_topdown", (res, res))
    dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    dep.attach(rp)
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=1)
    d = np.asarray(dep.get_data(), dtype=np.float32) * mpu
    dep.detach(); rp.destroy()
    stage.RemovePrim("/World/_topdown")
    h = z_cam - d                     # height of the top surface below the camera, metres
    h[~np.isfinite(h)] = np.nan
    return h                          # image row 0 = +y edge, col 0 = -x edge


class Occupancy:
    def __init__(self, stage, mpu):
        r = bbc().ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
        lo, hi = np.array(r.GetMin()) * mpu, np.array(r.GetMax()) * mpu
        z_cam = 2.2
        # coarse pass over everything (max 400 m), then crop to the largest floor area
        c0 = (lo[:2] + hi[:2]) / 2
        side0 = float(min(max(hi[0] - lo[0], hi[1] - lo[1]), 400.0))
        h0 = render_topdown(stage, mpu, c0, side0, 1024, z_cam)
        floor = self._floor_level(h0)
        free0 = np.abs(h0 - floor) < 0.06
        ys, xs = np.where(self._largest(free0))
        px = side0 / 1024
        x0, x1 = c0[0] - side0 / 2 + xs.min() * px, c0[0] - side0 / 2 + (xs.max() + 1) * px
        y1, y0 = c0[1] + side0 / 2 - ys.min() * px, c0[1] + side0 / 2 - (ys.max() + 1) * px
        side = float(max(x1 - x0, y1 - y0) + 4.0)
        res = int(min(2048, max(256, side / MAP_RES)))
        self.center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        self.side, self.res, self.px = side, res, side / res
        self.h = render_topdown(stage, mpu, self.center, side, res, z_cam)
        self.floor = self._floor_level(self.h)
        self.free = self._largest(np.abs(self.h - self.floor) < 0.06)
        self.clear = self._clearance(self.free)
        self.extra = np.zeros_like(self.free)     # clutter footprints of the current episode

    @staticmethod
    def _floor_level(h):
        v = h[np.isfinite(h)]
        v = v[(v > -3) & (v < 1.0)]
        hist, edges = np.histogram(v, bins=400)
        return float(edges[hist.argmax()] + (edges[1] - edges[0]) / 2)

    @staticmethod
    def _largest(mask):
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        if n == 0:
            return mask
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        return lab == (1 + int(np.argmax(sizes)))

    def _clearance(self, free):
        from scipy import ndimage
        return ndimage.distance_transform_edt(free) * self.px

    def w2g(self, xy):
        xy = np.asarray(xy, dtype=float)
        col = (xy[..., 0] - (self.center[0] - self.side / 2)) / self.px
        row = ((self.center[1] + self.side / 2) - xy[..., 1]) / self.px
        return np.stack([row, col], -1)

    def g2w(self, rc):
        rc = np.asarray(rc, dtype=float)
        x = self.center[0] - self.side / 2 + (rc[..., 1] + 0.5) * self.px
        y = self.center[1] + self.side / 2 - (rc[..., 0] + 0.5) * self.px
        return np.stack([x, y], -1)

    def clearance_at(self, xy):
        rc = np.round(self.w2g(xy)).astype(int)
        r = np.clip(rc[..., 0], 0, self.res - 1); c = np.clip(rc[..., 1], 0, self.res - 1)
        return self.clear_ep[r, c]

    def height_at(self, xy):
        rc = np.round(self.w2g(xy)).astype(int)
        r = np.clip(rc[..., 0], 0, self.res - 1); c = np.clip(rc[..., 1], 0, self.res - 1)
        return np.nan_to_num(self.h[r, c], nan=10.0)

    def begin_episode(self):
        self.extra[:] = False
        self.clear_ep = self.clear.copy()

    def add_footprint(self, xy, radius):
        rc = self.w2g(xy)
        rr = int(radius / self.px) + 1
        r0, c0 = int(rc[0]), int(rc[1])
        y, x = np.ogrid[-rr:rr + 1, -rr:rr + 1]
        disk = x * x + y * y <= rr * rr
        r_lo, c_lo = max(0, r0 - rr), max(0, c0 - rr)
        r_hi, c_hi = min(self.res, r0 + rr + 1), min(self.res, c0 + rr + 1)
        self.extra[r_lo:r_hi, c_lo:c_hi] |= disk[r_lo - (r0 - rr):r_hi - (r0 - rr), c_lo - (c0 - rr):c_hi - (c0 - rr)]
        self.clear_ep = self._clearance(self.free & ~self.extra)

    def sample_free(self, rng, min_clear, near=None, max_dist=None, tries=4000):
        ok = np.argwhere(self.clear_ep >= min_clear)
        if len(ok) == 0:
            return None
        for _ in range(tries):
            rc = ok[rng.randrange(len(ok))]
            xy = self.g2w(rc)
            if near is None or np.linalg.norm(xy - near) <= max_dist:
                return xy
        return None

    def plan(self, a, b, min_clear, step=4):
        """A* on a coarse grid (step cells), cost favours staying away from obstacles."""
        C = self.clear_ep[::step, ::step]
        H, W = C.shape
        sa = tuple(np.clip((self.w2g(a) / step).round().astype(int), 0, [H - 1, W - 1]))
        sb = tuple(np.clip((self.w2g(b) / step).round().astype(int), 0, [H - 1, W - 1]))
        ok = C >= min_clear
        if not ok[sa] or not ok[sb]:
            return None
        pen = 1.0 + 2.0 / (C + 0.3)
        dist = {sa: 0.0}
        prev = {}
        pq = [(0.0, sa)]
        nb = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while pq:
            _, u = heapq.heappop(pq)
            if u == sb:
                break
            du = dist[u]
            for dr, dc, w in nb:
                v = (u[0] + dr, u[1] + dc)
                if not (0 <= v[0] < H and 0 <= v[1] < W) or not ok[v]:
                    continue
                nd = du + w * pen[v]
                if nd < dist.get(v, 1e18):
                    dist[v] = nd; prev[v] = u
                    heapq.heappush(pq, (nd + math.hypot(v[0] - sb[0], v[1] - sb[1]), v))
        if sb not in prev and sb != sa:
            return None
        path = [sb]
        while path[-1] != sa:
            path.append(prev[path[-1]])
        return self.g2w(np.array(path[::-1], dtype=float) * step)


def smooth_resample(pts, speeds, n, rng, allow_stops=True):
    """Polyline -> n positions at FPS, speed profile with random accelerations / stops; yaw along path."""
    pts = np.asarray(pts, dtype=float)
    k = 7
    if len(pts) > k:
        ker = np.ones(k) / k
        pts = np.stack([np.convolve(np.pad(pts[:, i], k // 2, mode="edge"), ker, "valid") for i in range(2)], 1)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    v = rng.uniform(*speeds)
    pos_s, cur, vel = [], 0.0, v
    stop_left = 0
    for i in range(n):
        if allow_stops and stop_left == 0 and rng.random() < 0.004:
            stop_left = rng.randrange(10, 40)
        if stop_left > 0:
            stop_left -= 1; tgt = 0.0
        else:
            if rng.random() < 0.02:
                v = rng.uniform(*speeds)
            tgt = v
        vel += np.clip(tgt - vel, -0.1, 0.1)
        cur = min(cur + vel / FPS, s[-1])
        pos_s.append(cur)
    pos_s = np.array(pos_s)
    xy = np.stack([np.interp(pos_s, s, pts[:, i]) for i in range(2)], 1)
    d = np.gradient(np.stack([np.interp(np.minimum(pos_s + 0.3, s[-1]), s, pts[:, i]) for i in range(2)], 1) - xy * 0, axis=0)
    look = np.stack([np.interp(np.minimum(pos_s + 0.5, s[-1]), s, pts[:, i]) for i in range(2)], 1) - \
        np.stack([np.interp(np.maximum(pos_s - 0.5, 0), s, pts[:, i]) for i in range(2)], 1)
    yaw = np.unwrap(np.arctan2(look[:, 1], look[:, 0]))
    for i in range(1, n):  # hold heading when (almost) not moving
        if np.linalg.norm(look[i]) < 1e-3:
            yaw[i] = yaw[i - 1]
    return xy, yaw, pos_s


def long_path(occ, rng, start, length, min_clear):
    pts = [start]
    total, tries = 0.0, 0
    while total < length and tries < 40:
        tries += 1
        goal = occ.sample_free(rng, min_clear, near=pts[-1], max_dist=25.0)
        if goal is None or np.linalg.norm(goal - pts[-1]) < 3.0:
            continue
        p = occ.plan(pts[-1], goal, min_clear)
        if p is None or len(p) < 2:
            continue
        pts.extend(list(p[1:]))
        total += float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    return np.array(pts) if len(pts) > 1 else None


def gaussian_smooth(a, sigma):
    if sigma <= 0:
        return a
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.pad(a, [(r, r)] + [(0, 0)] * (a.ndim - 1), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, "valid") for i in range(a.shape[1])], 1) if a.ndim == 2 \
        else np.convolve(pad, k, "valid")


def look_at(eye, target, up=(0, 0, 1)):
    """4x4 world <- camera in OpenCV axes (x right, y down, z forward)."""
    z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


CV2USD = np.diag([1.0, -1.0, -1.0, 1.0])   # OpenCV camera axes -> USD camera axes (look -z, y up)


# ------------------------------------------------------------------ one episode
class Episode:
    def __init__(self, stage, mpu, occ, ep):
        self.stage, self.mpu, self.occ, self.ep = stage, mpu, occ, ep
        self.rng = random.Random(ep["seed"])
        self.prims = []

    def spawn(self, path, asset):
        p = add_ref(self.stage, path, asset)
        self.prims.append(path)
        return p

    def setup_lights(self):
        self.light_backup = []
        temp = self.ep["light_temp"]
        tint = Gf.Vec3f(*kelvin_rgb(temp))
        for p in self.stage.Traverse():
            if p.HasAPI(UsdLux.LightAPI) or p.IsA(UsdLux.BoundableLightBase) or p.IsA(UsdLux.NonboundableLightBase):
                L = UsdLux.LightAPI(p)
                ia, ca = L.GetIntensityAttr(), L.GetColorAttr()
                self.light_backup.append((ia, ia.Get(), ca, ca.Get()))
                if ia.Get() is not None:
                    ia.Set(float(ia.Get()) * self.ep["light_scale"])
                ca.Set(tint)
        dome = UsdLux.DomeLight.Define(self.stage, "/World/_rv_dome")
        dome.CreateIntensityAttr(300.0 * self.ep["dome"])
        dome.CreateColorAttr(tint)
        self.prims.append("/World/_rv_dome")

    def restore_lights(self):
        for ia, iv, ca, cv in self.light_backup:
            if iv is not None:
                ia.Set(iv)
            if cv is not None:
                ca.Set(cv)

    def run(self, out_dir: Path, pool):
        ep, rng, occ, mpu, stage = self.ep, self.rng, self.occ, self.mpu, self.stage
        n = args.ep_frames
        occ.begin_episode()
        self.setup_lights()
        # ---- ego robot
        r_asset, r_class = ROBOTS[ep["robot"]]
        robot = self.spawn("/World/_rv_robot", r_asset)
        disable_physics(robot)
        label(robot, "ego_robot")
        for _ in range(3):
            app.update()
        rb = bbc().ComputeWorldBound(robot).ComputeAlignedRange()
        rlo, rhi = np.array(rb.GetMin()) * mpu, np.array(rb.GetMax()) * mpu
        height = float(rhi[2] - rlo[2])
        radius = float(max(rhi[0] - rlo[0], rhi[1] - rlo[1]) / 2)
        z_off = -float(rlo[2])                  # puts the lowest point of the robot on the floor
        # ---- static clutter (changes the layout every episode)
        for k in range(ep["n_clutter"]):
            xy = occ.sample_free(rng, 1.6)
            if xy is None:
                break
            p = self.spawn(f"/World/_rv_clutter{k}", rng.choice(CLUTTER))
            disable_physics(p)
            for _ in range(2):
                app.update()
            b = bbc().ComputeWorldBound(p).ComputeAlignedRange()
            lo = np.array(b.GetMin()) * mpu
            set_pose(p, (xy[0], xy[1], occ.floor), rng.uniform(-math.pi, math.pi), mpu, z_off=-float(lo[2]) if np.isfinite(lo[2]) else 0)
            occ.add_footprint(xy, 0.9)
        # ---- ego path
        min_clear = radius + 0.35
        start = occ.sample_free(rng, min_clear + 0.3)
        vmax = CLASS_SPEED[r_class][1]
        pts = long_path(occ, rng, start, vmax * n / FPS * 1.1, min_clear) if start is not None else None
        if pts is None:
            return "no_path"
        xy, yaw, _ = smooth_resample(pts, CLASS_SPEED[r_class], n, rng)
        # ---- people (standing / working, animated) near the ego path but never on it
        actors = []
        for k in range(ep["n_people"]):
            near = xy[rng.randrange(n)]
            for _ in range(30):
                s0 = occ.sample_free(rng, 0.45, near=near, max_dist=6.0)
                if s0 is not None and np.min(np.linalg.norm(xy - s0, axis=1)) > radius + 0.7:
                    break
            else:
                continue
            c = rng.choice(list(CHAR_FILES))
            prim = self.spawn(f"/World/_rv_person{k}", f"/Isaac/People/Characters/{c}/{CHAR_FILES[c]}")
            for _ in range(2):
                app.update()
            skels = [x for x in Usd.PrimRange(prim) if x.IsA(UsdSkel.Skeleton)]
            if skels:
                apath = f"/World/_rv_anim{k}"
                make_motion(self.stage, skels[0], rng.choice(PEOPLE_MOTIONS), apath, rng.uniform(0, 1))
                self.prims.append(apath)
                UsdSkel.BindingAPI.Apply(skels[0]).CreateAnimationSourceRel().SetTargets([Sdf.Path(apath)])
            label(prim, "person")
            # face the robot's path (people look at passing robots) +- noise
            to_path = near - s0
            fy = math.atan2(to_path[1], to_path[0]) + rng.uniform(-1.2, 1.2)
            actors.append((prim, np.repeat(s0[None], n, 0), np.full(n, fy + CHAR_YAW), 0.0))
        # ---- moving forklifts / dollies / other robots, each on its own collision-free path near the ego path
        for k in range(ep["n_movers"]):
            near = xy[rng.randrange(n)]
            s0 = occ.sample_free(rng, 0.9, near=near, max_dist=10.0)
            if s0 is None:
                continue
            ppts = long_path(occ, rng, s0, 1.5 * n / FPS, 0.9)
            if ppts is None:
                continue
            pxy, pyaw, _ = smooth_resample(ppts, (0.4, 1.4), n, rng, allow_stops=True)
            prim = self.spawn(f"/World/_rv_mover{k}", rng.choice(MOVERS + [ROBOTS[r][0] for r in ROBOTS]))
            disable_physics(prim)
            for _ in range(2):
                app.update()
            b = bbc().ComputeWorldBound(prim).ComputeAlignedRange()
            lo = np.array(b.GetMin()) * mpu
            actors.append((prim, pxy, pyaw, -float(lo[2]) if np.isfinite(lo[2]) else 0.0))
        # ---- cameras: 4 ego (rigidly on the robot) + chase
        cam_h = float(np.clip(0.85 * height, 0.35, 1.6))
        mounts = []
        ext = {0: rhi[0], 1: rhi[1], 2: -rlo[0], 3: -rlo[1]}      # body extent in each direction (base frame)
        for c, a in enumerate((0.0, math.pi / 2, math.pi, -math.pi / 2)):   # front, left, back, right
            off = np.array([math.cos(a), math.sin(a), 0.0]) * (float(ext[c]) + 0.04)   # just outside the body
            mounts.append((off + np.array([0, 0, cam_h - z_off]), a))   # base frame: base is z_off above floor
        # cameras / render products are created once per loaded environment and reused (re-creating
        # render products between episodes crashed the renderer)
        ego_cams, chase_prim, ann, c_rgb, c_dep, c_sem, K_ego, K_chase = get_rig(stage, mpu)
        # chase rig (smoothed, gravity aligned), scaled with robot size
        # chase distance scales with the robot so it fills a similar part of the view (Tesla-like framing)
        back = float(np.clip(3.6 * height, 1.6, 3.6)) * ep["chase_back"]
        up = float(np.clip(1.9 * height, 0.9, 2.1)) * ep["chase_up"]
        ahead = float(np.clip(2.0 * height, 0.8, 1.8))
        hs = gaussian_smooth(np.stack([np.cos(yaw), np.sin(yaw)], 1), args.smooth_yaw * FPS)
        hs /= np.linalg.norm(hs, axis=1, keepdims=True)
        ps = gaussian_smooth(xy, args.smooth_pos * FPS)
        base_z = self.occ.floor + z_off
        for d in ("ego/cam0", "ego/cam1", "ego/cam2", "ego/cam3", "ego_depth", "chase", "chase_aux"):
            (out_dir / d).mkdir(parents=True, exist_ok=True)
        tl = omni.timeline.get_timeline_interface()
        meta = open(out_dir / "meta.jsonl", "w")
        futures = []
        t0 = time.time()
        for i in range(n):
            T_base = np.eye(4)
            T_base[:3, :3] = rotz(yaw[i]); T_base[:3, 3] = [xy[i, 0], xy[i, 1], base_z]
            set_pose(robot, (xy[i, 0], xy[i, 1], self.occ.floor), yaw[i], mpu, z_off=z_off)
            T_cams = []
            for c, (off, a) in enumerate(mounts):
                T_bc = np.eye(4)
                fwd = np.array([math.cos(a), math.sin(a), 0.0])
                T_bc = look_at(off, off + fwd + np.array([0, 0, -0.12]))       # slight downward tilt
                T_wc = T_base @ T_bc
                set_matrix(ego_cams[c], T_wc @ CV2USD, mpu)
                T_cams.append(T_wc)
            h2 = np.array([hs[i, 0], hs[i, 1], 0.0])
            if args.orbit > 0:                       # rotate the whole rig (eye and look-at point) about the robot
                h2 = rotz(2 * math.pi * i / (args.orbit * FPS)) @ h2
            if args.sweep > 0:
                h2 = rotz(math.radians(args.sweep) * math.sin(2 * math.pi * i / (args.sweep_period * FPS))) @ h2
            eye = np.array([ps[i, 0], ps[i, 1], self.occ.floor]) - back * h2 + np.array([0, 0, up])
            tgt = np.array([ps[i, 0], ps[i, 1], self.occ.floor + 0.5 * height]) + ahead * h2
            T_chase = look_at(eye, tgt)
            set_matrix(chase_prim, T_chase @ CV2USD, mpu)
            for prim, pxy, pyaw, zo in actors:
                set_pose(prim, (pxy[i, 0], pxy[i, 1], self.occ.floor), pyaw[i], mpu, z_off=zo)
            tl.set_current_time(i / FPS)
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
            ego = [(np.asarray(a1.get_data())[..., :3].copy(), np.asarray(a2.get_data(), dtype=np.float32) * mpu)
                   for a1, a2 in ann]
            crgb = np.asarray(c_rgb.get_data())[..., :3].copy()
            cdep = np.asarray(c_dep.get_data(), dtype=np.float32) * mpu
            sem = c_sem.get_data()
            ids = np.asarray(sem["data"])
            robot_ids = [int(k) for k, v in sem["info"]["idToLabels"].items() if "ego_robot" in str(v)]
            rmask = np.isin(ids, robot_ids).astype(np.uint8)
            # validity: chase camera not inside / right behind geometry, robot visible
            eye_free = occ.height_at(eye[:2]) < eye[2] - 0.3
            near_frac = float(np.mean(np.nan_to_num(cdep, nan=1e3, posinf=1e3) < 0.4))
            valid = bool(eye_free and near_frac < 0.05 and rmask.sum() > 30)
            futures.append(pool.submit(save_frame, out_dir, i, ego, crgb, cdep, rmask))
            meta.write(json.dumps(dict(
                i=i, t=round(i / FPS, 3), valid=valid, robot_px=int(rmask.sum()), chase_near_frac=round(near_frac, 4),
                T_world_base=np.round(T_base, 5).tolist(), T_world_ego=[np.round(T, 5).tolist() for T in T_cams],
                T_world_chase=np.round(T_chase, 5).tolist(),
                speed=round(float(np.linalg.norm(xy[min(i + 1, n - 1)] - xy[i]) * FPS), 3))) + "\n")
        for f in futures:
            f.result()
        meta.close()
        dt = time.time() - t0
        json.dump(dict(
            episode=ep, env_asset=ENVS[ep["env"]][0], robot_asset=r_asset, robot_class=r_class,
            robot_height_m=round(height, 3), robot_radius_m=round(radius, 3), floor_z=self.occ.floor,
            fps=FPS, n_frames=n, seconds_to_render=round(dt, 1),
            ego=dict(res=EGO_RES, hfov_deg=EGO_HFOV, K=K_ego, names=["front", "left", "back", "right"],
                     T_base_cam=[np.round(look_at(o, o + np.array([math.cos(a), math.sin(a), -0.12])), 5).tolist()
                                 for o, a in mounts]),
            chase=dict(res=CHASE_RES, hfov_deg=CHASE_HFOV, K=K_chase, back_m=back, up_m=up, ahead_m=ahead,
                       smooth_yaw_s=args.smooth_yaw, smooth_pos_s=args.smooth_pos),
            conventions="metres; world z up; T_world_* camera poses in OpenCV axes (x right, y down, z forward); "
                        "depth = distance to image plane; chase_aux robot_mask = ego robot pixels",
        ), open(out_dir / "info.json", "w"), indent=1)
        return f"ok {n / dt:.2f} fps"

    def cleanup(self):
        self.restore_lights()
        for p in self.prims:
            if self.stage.GetPrimAtPath(p):
                self.stage.RemovePrim(p)
        for _ in range(3):
            app.update()


RIG = {}
MOTION_CACHE = {}


def make_motion(stage, skel_prim, motion, path, phase):
    """Re-target a Reallusion motion onto one character: joint ROTATIONS from the motion (same 101-joint
    skeleton), joint TRANSLATIONS from the character's own rest pose (the motion files are authored in
    other units, copying their translations stretches the mesh). Constant pose if the motion is static."""
    if motion not in MOTION_CACHE:
        ms = Usd.Stage.Open(ROOT + MOTION_DIR + motion)
        a = UsdSkel.Animation(ms.GetPrimAtPath("/Worker/Animation"))
        ra = a.GetRotationsAttr()
        times = ra.GetTimeSamples() or [Usd.TimeCode.Default()]
        rots = [ra.Get(t) for t in times[:: max(1, len(times) // 300)]]
        MOTION_CACHE[motion] = (list(a.GetJointsAttr().Get()), rots, ms.GetTimeCodesPerSecond())
    joints, rots, tps = MOTION_CACHE[motion]
    sk = UsdSkel.Skeleton(skel_prim)
    rest = sk.GetRestTransformsAttr().Get()
    anim = UsdSkel.Animation.Define(stage, path)
    anim.CreateJointsAttr().Set(joints)
    trans = [Gf.Vec3f(m.ExtractTranslation()) for m in rest] if rest else [Gf.Vec3f(0, 0, 0)] * len(joints)
    anim.CreateTranslationsAttr().Set(trans[:len(joints)])
    anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1)] * len(joints))
    ra = anim.CreateRotationsAttr()
    stage_tps = stage.GetTimeCodesPerSecond()
    n = len(rots)
    if n == 1:
        ra.Set(rots[0])
        return
    # loop the motion over the whole episode: one key per generator frame
    off = int(phase * n)
    for i in range(args.ep_frames):
        r = rots[(off + i) % n]
        ra.Set(r, Usd.TimeCode(i / FPS * stage_tps))


def get_rig(stage, mpu):
    """4 ego cameras + chase camera with their render products / annotators, once per stage."""
    key = id(stage)
    if RIG.get("key") != key:
        RIG.clear()
        ego_cams, ann = [], []
        for c in range(4):
            prim, K_ego = make_camera(stage, f"/World/_rv_rig/ego{c}", EGO_HFOV, EGO_RES, mpu, near=0.03)
            ego_cams.append(prim)
        chase_prim, K_chase = make_camera(stage, "/World/_rv_rig/chase", CHASE_HFOV, CHASE_RES, mpu, near=0.05)
        for p in ego_cams:
            rp = rep.create.render_product(str(p.GetPath()), (EGO_RES, EGO_RES))
            a1 = rep.AnnotatorRegistry.get_annotator("rgb"); a1.attach(rp)
            a2 = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); a2.attach(rp)
            ann.append((a1, a2))
        rp_c = rep.create.render_product(str(chase_prim.GetPath()), (CHASE_RES, CHASE_RES))
        c_rgb = rep.AnnotatorRegistry.get_annotator("rgb"); c_rgb.attach(rp_c)
        c_dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); c_dep.attach(rp_c)
        c_sem = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
        c_sem.attach(rp_c)
        RIG.update(key=key, val=(ego_cams, chase_prim, ann, c_rgb, c_dep, c_sem, K_ego, K_chase))
    return RIG["val"]


def save_frame(out_dir, i, ego, crgb, cdep, rmask):
    for c, (rgb, _) in enumerate(ego):
        Image.fromarray(rgb).save(out_dir / f"ego/cam{c}/{i:06d}.jpg", quality=93)
    np.savez_compressed(out_dir / f"ego_depth/{i:06d}.npz",
                        depth=np.stack([np.nan_to_num(d, nan=0, posinf=0) for _, d in ego]).astype(np.float16))
    Image.fromarray(crgb).save(out_dir / f"chase/{i:06d}.png")
    np.savez_compressed(out_dir / f"chase_aux/{i:06d}.npz", depth=np.nan_to_num(cdep, nan=0, posinf=0).astype(np.float16),
                        robot_mask=rmask)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def kelvin_rgb(t):
    t = t / 100.0
    r = 255 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.1 if t <= 66 else 288.1 * (t - 60) ** -0.0755
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5 * math.log(t - 10) - 305.0)
    return [float(np.clip(v, 0, 255) / 255) for v in (r, g, b)]


CHAR_FILES = {}


def main():
    global CHAR_FILES
    CHAR_FILES = resolve_people()
    print("people:", list(CHAR_FILES), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan_p = OUT / "plan.json"
    if not plan_p.exists():
        json.dump(make_plan(), open(plan_p, "w"), indent=1)
    plan = json.load(open(plan_p))
    si, sn = map(int, args.shard.split("/"))
    mine = [e for k, e in enumerate(plan["episodes"]) if k % sn == si]
    for e in mine:  # only this shard's unfinished episodes; other shards may be writing theirs right now
        shutil.rmtree(OUT / e["split"] / (e["id"] + ".partial"), ignore_errors=True)
    todo = [e for e in mine if not (OUT / e["split"] / e["id"]).exists()
            and not (OUT / e["split"] / (e["id"] + ".skipped")).exists()]
    if args.only:
        todo = [e for e in plan["episodes"] if e["id"] in args.only.split(",")]
        for e in todo:
            for kv in filter(None, args.set.split(",")):
                k, v = kv.split("=")
                e[k] = type(e[k])(float(v)) if isinstance(e[k], (int, float)) else v
    by_env = {}
    for e in todo:
        by_env.setdefault(e["env"], []).append(e)
    log = open(OUT / "generator.log", "a")
    done = 0
    pool = ThreadPoolExecutor(6)
    for env, eps in by_env.items():
        t = time.time()
        stage, mpu = open_env(ENVS[env][0])
        occ = Occupancy(stage, mpu)
        log.write(f"{time.strftime('%F %T')} env {env} loaded in {time.time() - t:.0f}s, map {occ.side:.0f} m, "
                  f"floor {occ.floor:.2f}, free {occ.free.mean():.2f}\n"); log.flush()
        Image.fromarray((np.clip(occ.clear, 0, 3) / 3 * 255).astype(np.uint8)).save(OUT / f"map_{env}.png")
        for e in eps:
            final = OUT / e["split"] / e["id"]
            part = OUT / e["split"] / (e["id"] + ".partial")
            shutil.rmtree(part, ignore_errors=True)
            part.mkdir(parents=True)
            epi = Episode(stage, mpu, occ, e)
            try:
                res = epi.run(part, pool)
            except Exception as ex:  # keep going; the episode is retried on the next start
                import traceback
                res = "error " + repr(ex)
                traceback.print_exc()
            epi.cleanup()
            if res.startswith("ok"):
                part.rename(final)
            else:
                shutil.rmtree(part, ignore_errors=True)
                if res == "no_path":   # impossible layout: mark so it is not retried forever
                    (OUT / e["split"]).mkdir(parents=True, exist_ok=True)
                    (OUT / e["split"] / (e["id"] + ".skipped")).write_text(res)
            log.write(f"{time.strftime('%F %T')} {e['id']} {res}\n"); log.flush()
            print(e["id"], res, flush=True)
            done += 1
            if args.max_episodes and done >= args.max_episodes:
                app.close(); return
    (OUT / f"SHARD_{si}of{sn}_DONE").write_text(time.strftime("%F %T"))
    if all((OUT / e["split"] / e["id"]).exists() or (OUT / e["split"] / (e["id"] + ".skipped")).exists()
           for e in plan["episodes"]):
        (OUT / "ALL_DONE").write_text(time.strftime("%F %T"))
    app.close()


main()
