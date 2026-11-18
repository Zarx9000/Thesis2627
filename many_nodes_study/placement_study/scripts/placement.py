"""
placement.py -- Geometry core of the placement study: mount zones on the CARLA Prius mesh, node optics
from the automotive catalogue, and pods (rigid housings with a fan of camera modules).

Conventions: ego frame (x forward, y left, z up, origin rear-axle centre on the ground), metres, degrees,
yaw 0 = forward, positive to the left; pitch positive = up.

Inputs
    data/carla_prius/prius_ego_parts.npz      mesh + material per triangle (scripts/car_model.py)
    configs/camera_catalogue.yaml             module housings (SOURCED drawings)
    results/catalogue_modes.csv               node operating modes (scripts/camera_catalogue.py)

Labelled items introduced here (ASSUMED unless stated):
    GAP_MM = 2         clearance between neighbouring modules in a pod
    WALL_MM = 3        housing wall / window thickness
    STANDOFF_M = 0.005 gap between housing and body surface (outside) or glass (inside)
    NODE_BOARD_MM = 10 extra module depth for the node board in place of the GMSL serializer (the module face and
    lens stay the SOURCED Leopard envelope); a pod-level power / network board is not modelled
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import trimesh
import yaml

import ps_paths as pp

GAP_MM = 2.0
NODE_BOARD_MM = 10.0   # ASSUMED extra module depth for the node board (STM32N6-class MCU, power, network PHY) that replaces the
                       # GMSL serializer; the 30 mm face matches ST's 30 mm wide STM32N6 MIPI camera board (UM3354 Fig. 9, SOURCED)
WALL_MM = 3.0
STANDOFF_M = 0.005
WINDOW_GLASS = "GlassInstance"
PARTS = os.path.join(pp.DATA, "carla_prius", "prius_ego_parts.npz")


# ---------------------------------------------------------------- car mesh
class Car:
    def __init__(self):
        d = np.load(PARTS, allow_pickle=True)
        self.mesh = trimesh.Trimesh(d["vertices"], d["faces"], process=False)
        self.face_mat = d["face_material"]
        from trimesh.ray.ray_triangle import RayMeshIntersector
        self.ri = RayMeshIntersector(self.mesh)
        self.dims = pd.read_csv(pp.out("car_dimensions.csv")).set_index("quantity")["value"]
        import gpu_ray
        self.gpu = gpu_ray.GpuRays(self.mesh.vertices, self.mesh.faces, self.face_mat == WINDOW_GLASS) if gpu_ray.available() else None
        self.surf, fi = trimesh.sample.sample_surface(self.mesh, 400000, seed=0)
        self.surf_mat = self.face_mat[fi]

    def glass_hit(self, origin, direction):
        """Distance to the first window-glass triangle along one ray (nan if none)."""
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        loc, ray, tri = self.ri.intersects_location(np.atleast_2d(origin).astype(float), d[None], multiple_hits=True)
        g = self.face_mat[tri] == WINDOW_GLASS
        return float(np.min(np.linalg.norm(loc[g] - np.asarray(origin, float), axis=1))) if g.any() else float("nan")

    def pts_in_box(self, centre, axes, size, tol=0.001):
        loc = (self.surf - centre) @ axes.T
        return int(np.all(np.abs(loc) <= size / 2 - tol, axis=1).sum())

    def first_hit(self, origins, dirs, skip_glass=False, max_dist=np.inf):
        """Per ray: (distance, triangle index) of the first hit; nan / -1 if none. Window glass can be ignored."""
        origins = np.atleast_2d(origins).astype(float)
        dirs = np.atleast_2d(dirs).astype(float)
        if len(dirs) == 1 and len(origins) > 1:
            dirs = np.repeat(dirs, len(origins), 0)
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        if self.gpu is not None and len(origins) >= 256:      # GPU only pays off for large batches (MEASURED: small calls slower)
            return self.gpu.cast(origins, dirs, skip_glass, max_dist)
        loc, ray, tri = self.ri.intersects_location(origins, dirs, multiple_hits=True)
        dist = np.full(len(origins), np.nan)
        tidx = np.full(len(origins), -1)
        if len(loc):
            dd = np.linalg.norm(loc - origins[ray], axis=1)
            keep = dd > 1e-6
            if skip_glass:
                keep &= self.face_mat[tri] != WINDOW_GLASS
            keep &= dd <= max_dist
            for k in np.where(keep)[0]:
                r = ray[k]
                if np.isnan(dist[r]) or dd[k] < dist[r]:
                    dist[r], tidx[r] = dd[k], tri[k]
        return dist, tidx

    def anchor(self, origin, direction):
        """Surface point hit by a ray, with the triangle normal turned towards the ray origin, and the material."""
        dist, t = self.first_hit(origin, direction)
        if t[0] < 0:
            raise ValueError(f"ray from {origin} along {direction} misses the car")
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        p = np.asarray(origin, float) + dist[0] * d
        n = self.mesh.face_normals[t[0]]
        if np.dot(n, d) > 0:
            n = -n
        return p, n, str(self.face_mat[t[0]])


# Mount zones: a ray that finds the surface point (ego frame), whether the pod sits inside behind glass,
# and the outward direction used to place the housing. Positions chosen on the MEASURED body (car_model.md).
ZONES = {
    "windscreen_top_in": dict(origin=(1.85, 0.0, 3.0), dir=(0, 0, -1), inside=True, desc="behind the windscreen top, centre"),
    "roof_front":        dict(origin=(1.60, 0.0, 3.0), dir=(0, 0, -1), desc="roof, front edge, centre"),
    "roof_centre":       dict(origin=(1.10, 0.0, 3.0), dir=(0, 0, -1), desc="roof, centre (highest point)"),
    "roof_rear":         dict(origin=(0.55, 0.0, 3.0), dir=(0, 0, -1), desc="roof, rear edge, centre"),
    "roof_fl":           dict(origin=(1.50, 0.50, 3.0), dir=(0, 0, -1), desc="roof, front-left corner"),
    "roof_fr":           dict(origin=(1.50, -0.50, 3.0), dir=(0, 0, -1), desc="roof, front-right corner"),
    "roof_rl":           dict(origin=(0.60, 0.50, 3.0), dir=(0, 0, -1), desc="roof, rear-left corner"),
    "roof_rr":           dict(origin=(0.60, -0.50, 3.0), dir=(0, 0, -1), desc="roof, rear-right corner"),
    "front_bumper":      dict(origin=(6.0, 0.0, 0.55), dir=(-1, 0, 0), desc="front bumper, centre"),
    "front_corner_l":    dict(origin=(5.0, 2.30, 0.60), dir=(-1, -1, 0), desc="front bumper, left corner"),
    "front_corner_r":    dict(origin=(5.0, -2.30, 0.60), dir=(-1, 1, 0), desc="front bumper, right corner"),
    "mirror_l":          dict(origin=(2.39, 0.98, 0.50), dir=(0, 0, 1), desc="under the left mirror housing (surround-view camera position)"),
    "mirror_r":          dict(origin=(2.39, -0.98, 0.50), dir=(0, 0, 1), desc="under the right mirror housing"),
    "fender_l":          dict(origin=(2.25, 3.0, 0.85), dir=(0, -1, 0), desc="left front fender behind the wheel (Tesla badge position)"),
    "fender_r":          dict(origin=(2.25, -3.0, 0.85), dir=(0, 1, 0), desc="right front fender behind the wheel"),
    "b_pillar_l":        dict(origin=(1.20, 3.0, 1.20), dir=(0, -1, 0), desc="left B-pillar area"),
    "b_pillar_r":        dict(origin=(1.20, -3.0, 1.20), dir=(0, 1, 0), desc="right B-pillar area"),
    "rear_corner_l":     dict(origin=(-2.40, 2.30, 0.60), dir=(1, -1, 0), desc="rear bumper, left corner"),
    "rear_corner_r":     dict(origin=(-2.40, -2.30, 0.60), dir=(1, 1, 0), desc="rear bumper, right corner"),
    "rear_top":          dict(origin=(-3.0, 0.0, 1.20), dir=(1, 0, 0), desc="tailgate spoiler, centre (above the upper rear glass)"),
    "rear_mid":          dict(origin=(-3.0, 0.0, 0.92), dir=(1, 0, 0), desc="tailgate below the lower rear glass, centre"),
    "rear_bumper":       dict(origin=(-3.0, 0.0, 0.50), dir=(1, 0, 0), desc="rear bumper, centre"),
}


# ---------------------------------------------------------------- catalogue and node optics
def catalogue():
    with open(os.path.join(pp.CONFIGS, "camera_catalogue.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def modes():
    return pd.read_csv(pp.out("catalogue_modes.csv")).set_index(["module", "mode"])


@dataclass
class Tier:
    """One node operating mode of one module (rows of results/catalogue_modes.csv)."""
    key: str
    module: str
    mode: str
    hfov: float
    vfov: float
    px_per_deg: float          # centre value (full mode: centre value of the downscaled image)
    f_net: float
    net_w: int
    net_h: int
    housing: dict
    module_hfov_rect: float = float("nan")   # rectilinear HFOV of the whole module from EFL (DERIVED), for crop grouping
    fps: float = 30.0                        # node rate with one crop per frame (256 px: 30 Hz target; 320 px: DERIVED)

    @property
    def mean_px_per_deg(self):  # used for coverage in 'full' mode (stated HFOV, includes barrel distortion)
        return self.net_w / self.hfov if self.mode == "full" else self.px_per_deg


def tiers():
    cat, md = catalogue(), modes()
    out = {}
    spec = {"wide_full": ("LI-AR0233-GW5400-GMSL2-120H", "full"), "wide_sq": ("LI-AR0233-GW5400-GMSL2-120H", "square"),
            "mid": ("LI-AR0233-GW5400-GMSL2-060H", "square"), "tele": ("LI-AR0233-GW5400-GMSL2-060H", "bin2"),
            "tele2": ("LI-AR0233-GW5400-GMSL2-060H", "native"), "wide_bin2": ("LI-AR0233-GW5400-GMSL2-120H", "bin2")}
    for k, (mod, mode) in spec.items():
        r = md.loc[(mod, mode)]
        out[k] = Tier(k, mod, mode, float(r.hfov_deg), float(r.vfov_deg), float(r.px_per_deg), float(r.f_net_px),
                      int(r.net_w), int(r.net_h), cat["modules"][mod]["housing_mm"], float(r.hfov_rectilinear_from_efl_deg))
    # 320 px variant of the tele tier: 2x2 binning + 320 px crop of the 060H module (DERIVED). Rate from the SOURCED
    # 320x320 STM32N6 time (node_infer_ms_320) + node_pre_post_ms (ASSUMED). The pixel thresholds were measured at
    # 256 px tiles; they are reused here (flagged in the report).
    import common as cm
    t = out["tele"]
    f_px = float(cat["modules"][t.module]["lens"]["efl_mm"]) / (cat["sensors"]["AR0233AT"]["pixel_um"] / 1000) / 2
    a = math.degrees(2 * math.atan(160 / f_px))
    fps = 1000.0 / (cm.C("node_infer_ms_320") + cm.C("node_pre_post_ms"))
    out["tele320"] = Tier("tele320", t.module, "bin2_320", a, a, f_px * math.pi / 180, f_px, 320, 320, t.housing, t.module_hfov_rect, fps)
    return out


def conv_tier(hfov):
    """nuScenes conventional camera as a 'tier': 1600x900, evaluated at the 1280 px detector input of the parent
    study (conventional recall curve, YOLO11n float32 at 1280 px). Housing: no datasheet; drawn as a 30 mm cube
    (ASSUMED, display only)."""
    f = 1280 / (2 * math.tan(math.radians(hfov) / 2))
    vfov = math.degrees(2 * math.atan(720 / (2 * f)))
    h = dict(face=[30.0, 30.0], body_depth=30.0, connector_depth=0.0, total_length_ref=40.0, lens_base_diameter=22.0)
    return Tier(f"conv_{hfov:g}", "nuScenes camera (1600x900)", "conv1280", hfov, vfov, f * math.pi / 180, f, 1280, 720, h)


# ---------------------------------------------------------------- pods
@dataclass
class Node:
    name: str
    tier: Tier
    pos: np.ndarray            # optical centre (lens front), ego frame
    yaw: float
    pitch: float
    pod: str
    module_id: str             # nodes sharing a module_id are crops of one module (variant b)
    fps: float = 30.0


@dataclass
class Pod:
    name: str
    zone: str
    anchor: np.ndarray
    normal: np.ndarray
    material: str
    inside: bool
    yaw: float
    nodes: list = field(default_factory=list)
    modules: list = field(default_factory=list)      # (module_id, tier, centre, yaw, pitch) of every physical module
    box_size: np.ndarray = None                     # housing size in the pod frame (m): depth (along yaw), width, height
    box_centre: np.ndarray = None
    box_axes: np.ndarray = None                     # rows: pod x (yaw), pod y (left), z
    standoff_extra_m: float = 0.0                   # extra shift needed to clear the curved body surface


def _rect(cx, cy, ang, length, width):
    """Corners of a rectangle (2D footprint of a module) centred at (cx, cy), long axis at angle ang (rad)."""
    c, s = math.cos(ang), math.sin(ang)
    hx, hy = length / 2, width / 2
    pts = np.array([[hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy]])
    return pts @ np.array([[c, s], [-s, c]]) + [cx, cy]


def _overlap(a, b):
    """Separating-axis test for two convex quads."""
    for poly in (a, b):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]])
            pa, pb = a @ n, b @ n
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def module_dims(t):
    h = t.housing
    lens = h["total_length_ref"] - h["body_depth"] - h["connector_depth"]
    board = 0.0 if t.mode == "conv1280" else NODE_BOARD_MM
    return dict(face=h["face"][0] / 1000, body=(h["body_depth"] + h["connector_depth"] + board) / 1000, lens=lens / 1000,
                lens_d=h["lens_base_diameter"] / 1000, length=(h["total_length_ref"] + board) / 1000)


def build_pod(car, name, zone, yaw, node_specs, multi_crop=False, pitch_default=0.0, ring=False, per_row=4):
    """node_specs: list of (tier, yaw_offset_deg, pitch_deg). multi_crop=True: consecutive specs with the same
    tier and a 'group' share one physical module (variant b); here every spec is its own module unless multi_crop.

    Modules are laid out in rows of at most 4 in the pod frame, sorted by yaw, each rotated by its yaw offset;
    the spacing is the smallest that keeps the module footprints GAP_MM apart (separating-axis test)."""
    z = ZONES[zone]
    p, n, mat = car.anchor(z["origin"], z["dir"])
    pod = Pod(name, zone, p, n, mat, z.get("inside", False), yaw)
    specs = sorted(node_specs, key=lambda s: -s[1])            # left to right in the pod frame
    if multi_crop:                                             # variant b: crops of one tier share a module while they fit its FOV
        mods, cur = [], []
        for s in specs:
            t = s[0]
            fits = cur and cur[0][0].key == t.key and t.mode != "full" and                 (max(c[1] for c in cur + [s]) - min(c[1] for c in cur + [s]) + t.hfov) <= t.module_hfov_rect
            if fits:
                cur.append(s)
            else:
                if cur:
                    mods.append(((cur[0][0].module, len(mods)), cur))
                cur = [s]
        mods.append(((cur[0][0].module, len(mods)), cur))
    else:
        mods = [((s[0].module, i), [s]) for i, s in enumerate(specs)]
    placed = []                                                # (module_id, tier, local (x, y, z), yaw_off, pitch)
    if ring:                                                   # radial layout: lens fronts on a circle, axes radial
        levels = {}
        for key, g in mods:
            levels.setdefault(g[0][0].key, []).append((key, g))
        zlev = 0.0
        for lev in levels.values():
            offs = sorted(float(np.mean([s[1] for s in g])) for _, g in lev)
            step = min(np.diff(offs + [offs[0] + 360.0])) if len(offs) > 1 else 360.0
            md = module_dims(lev[0][1][0][0])
            r = md["length"] + (md["face"] + GAP_MM / 1000) / (2 * math.sin(math.radians(min(step, 179.0)) / 2))
            for key, g in lev:
                a = float(np.mean([s[1] for s in g]))
                c = np.array([r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), zlev])
                placed.append((f"{name}_m{len(placed):02d}", g, c, a, md))
            zlev += md["face"] + GAP_MM / 1000
        rows = []
    else:
        rows = [mods[i:i + per_row] for i in range(0, len(mods), per_row)]   # per_row=1 stacks modules vertically
    row_h = max(module_dims(g[0][0])["face"] for _, g in mods) + GAP_MM / 1000
    for r_i, row in enumerate(rows):
        y_cursor, prev = 0.0, None
        local = []
        for (key, g) in row:
            t = g[0][0]
            md = module_dims(t)
            yaw_off = float(np.mean([s[1] for s in g]))         # module axis = mean of its crop directions
            ang = math.radians(yaw_off)
            L, W = md["length"], md["face"] + GAP_MM / 1000
            if prev is None:
                y = 0.0
            else:
                y = prev[0] - W
                while _overlap(_rect(-L / 2 * math.cos(ang), y - L / 2 * math.sin(ang), ang, L, W), prev[1]):
                    y -= 0.001
            fp = _rect(-L / 2 * math.cos(ang), y - L / 2 * math.sin(ang), ang, L, W)
            prev = (y, fp)
            local.append((key, g, y, yaw_off, md))
        ys = [l[2] for l in local]
        shift = -(max(ys) + min(ys)) / 2
        zrow = -r_i * row_h
        for key, g, y, yaw_off, md in local:
            placed.append((f"{name}_m{len(placed):02d}", g, np.array([0.0, y + shift, zrow]), yaw_off, md))
    # housing size from the placed module footprints (pod frame: x along pod yaw, y left, z up)
    pts = []
    for mid, g, c, yaw_off, md in placed:
        fp = _rect(c[0] - md["length"] / 2 * math.cos(math.radians(yaw_off)),
                   c[1] - md["length"] / 2 * math.sin(math.radians(yaw_off)), math.radians(yaw_off), md["length"], md["face"])
        for q in fp:
            pts += [[q[0], q[1], c[2] - md["face"] / 2], [q[0], q[1], c[2] + md["face"] / 2]]
    pts = np.array(pts)
    wall = WALL_MM / 1000
    lo, hi = pts.min(0) - wall, pts.max(0) + wall
    pod.box_size = hi - lo
    # pod frame axes in the ego frame
    a = math.radians(yaw)
    ex, ey, ez = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0]), np.array([0, 0, 1.0])
    pod.box_axes = np.vstack([ex, ey, ez])
    # place the housing: outside -> along the surface normal until it clears the anchor; inside -> behind the glass
    centre_local = (lo + hi) / 2
    half = pod.box_size / 2
    ext_n = abs(n @ ex) * half[0] + abs(n @ ey) * half[1] + abs(n @ ez) * half[2]   # half extent along the normal
    if pod.inside:
        # behind the glass: highest housing position (1 cm steps down from 30 mm below the glass anchor) whose front
        # edge is 5 mm behind the glass at the housing top and that touches no interior surface (roof liner, mirror)
        centre = None
        for dz in np.arange(0.03, 0.40, 0.01):
            z_top = p[2] - dz
            d = car.glass_hit((p[0] - 1.0, p[1], z_top), (1, 0, 0))
            if np.isnan(d):
                continue
            c = np.array([p[0] - 1.0 + d - STANDOFF_M - half[0], p[1], z_top - half[2]])
            if car.pts_in_box(c, pod.box_axes, pod.box_size) == 0:
                centre = c
                break
        if centre is None:
            raise ValueError(f"{name}: no free position behind the glass")
        step = np.array([-0.002, 0, 0])
    else:
        centre = p + n * (ext_n + STANDOFF_M)
        step = n * 0.002
    moved = 0.0
    while car.pts_in_box(centre, pod.box_axes, pod.box_size) > 0 and moved < 0.15:   # clear the curved surface
        centre = centre + step
        moved += 0.002
    pod.standoff_extra_m = moved
    offset = centre - pod.box_axes.T @ centre_local
    pod.box_centre = centre
    for mid, g, c, yaw_off, md in placed:
        ego_c = offset + pod.box_axes.T @ c
        front = ego_c                                          # lens front: module axis points along yaw_off; c is the lens front
        pod.modules.append((mid, g[0][0], ego_c, yaw + yaw_off, g[0][2] if g[0][2] is not None else nearfield_pitch(ego_c[2])))
        for k, s in enumerate(g):
            t, yo, pit = s[0], s[1], s[2]
            if pit is None:
                pit = nearfield_pitch(front[2])
            fps = t.fps / len(g)                               # variant b: crops share the module's inference budget
            pod.nodes.append(Node(f"{mid}_c{k}", t, front.copy(), yaw + yo, pit, name, mid, fps))
    return pod


NEAR_D_M = 2.0       # near-field distance of the requirement (requirements.yaml, ASSUMED)
PERSON_H_M = 1.75    # MEASURED prior


def nearfield_pitch(z):
    """Pitch (deg) that centres the vertical FOV on a standing person NEAR_D_M away, for a lens at height z (DERIVED)."""
    return (math.degrees(math.atan2(PERSON_H_M - z, NEAR_D_M)) - math.degrees(math.atan2(z, NEAR_D_M))) / 2


def fan(tier, centre, span, overlap, pitch=0.0, max_nodes=None):
    """Yaw offsets of nodes of one tier covering `span` degrees around `centre` with a seam overlap fraction."""
    step = tier.hfov * (1 - overlap)
    k = max(1, math.ceil((span - tier.hfov) / step - 1e-9) + 1)
    if max_nodes:
        k = min(k, max_nodes)
    offs = centre + (np.arange(k) - (k - 1) / 2) * step
    return [(tier, float(o), pitch) for o in offs]
