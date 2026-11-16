#!/usr/bin/env python3
"""
freespace.py -- Free space / occupancy for Autoware's occupancy-map input, per sensor interface level.

Grid: 0.5 m cells within 40 m of the ego origin, at each keyframe (reference ego frame, z = 0 ground).

Sources
  LiDAR ray-cast (needs the RAW sweep, L0): per 0.5 deg azimuth bin, free up to the first obstacle return
      (more than 0.3 m above the local ground, edge_lidar.preprocess) or the farthest return; obstacle returns
      occupy their cell. This is how Autoware's pointcloud-based occupancy grid separates free from
      unobserved [13]; it is also the
      REFERENCE for free-space coverage below (so it scores itself perfectly there: noted, not a result).
  LiDAR polar (obstacle points L1, or a 720 B polar message from the LiDAR, L3): per 1 deg azimuth the
      nearest obstacle point; cells nearer than that (minus 0.5 m) are free, up to 40 m.
  Camera columns (node, 64 B per mask): per column of the node's 19-class mask, the first cell from the
      bottom that is not road / sidewalk / terrain. A ground cell is free when it projects into a node's view
      below that boundary. Nodes only know what they see: the 11.6 deg nodes see no ground nearer than about
      10 m (their strip ends 192 px below the horizon), the single wide node sees the full image at 4 px/deg.
  Camera unknown obstacles: boundary columns whose boundary class is an obstacle class (wall, fence, pole,
      sign, light, person, rider, vehicles, bicycle) within 40 m, grouped over adjacent columns (range within
      1.5 m), lifted with flat ground -> UNKNOWN objects, 16 B each. Gives camera-only bundles an obstacle
      output outside the YOLO classes.

Fusion rule (conservative): a cell is free if any source says free and no source reports an obstacle there
(LiDAR obstacle points, detected object footprints).

Metrics
  false_free  share of ground-truth footprint cells (ALL annotated classes, incl. barriers and cones, boxes with
              at least one LiDAR or radar point) declared free. This is the dangerous error.
  free_cov    share of reference-free cells (LiDAR ray-cast) declared free: how much drivable space is known.

    python many_nodes_study/fusion/freespace.py --selftest
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "emulation"))
import data as D                                              # noqa: E402
import edge_camera as EC                                      # noqa: E402
import edge_lidar as EL                                       # noqa: E402

sys.path.insert(0, D.cm.SST)
sys.path.insert(0, D.cm.NUSC_SIM)
import geometry as geo                                        # noqa: E402
from representations.segmentation import CLASSES             # noqa: E402

CELL, R_MAX = 0.5, 40.0
FREE_CLASSES = [CLASSES.index(c) for c in ("road", "sidewalk", "terrain")]
OBSTACLE_CLASSES = [CLASSES.index(c) for c in ("wall", "fence", "pole", "traffic light", "traffic sign", "person",
                                                "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")]
_xs = np.arange(-R_MAX + CELL / 2, R_MAX, CELL)
GX, GY = np.meshgrid(_xs, _xs, indexing="ij")
IN = np.hypot(GX, GY) <= R_MAX
CX, CY = GX[IN], GY[IN]                                       # cell centres inside the disk
N_CELLS = len(CX)


def cell_index(x, y):
    """Index into CX/CY for points (vectorised); -1 outside the disk."""
    i = np.floor((np.asarray(x) + R_MAX) / CELL).astype(int)
    j = np.floor((np.asarray(y) + R_MAX) / CELL).astype(int)
    ok = (i >= 0) & (i < len(_xs)) & (j >= 0) & (j < len(_xs))
    lut = np.full(GX.shape, -1)
    lut[IN] = np.arange(N_CELLS)
    out = np.full(np.shape(i), -1)
    out[ok] = lut[i[ok], j[ok]]
    return out


# ------------------------------------------------------------------------------------------------ LiDAR
def lidar_raycast(fr, raw, bin_deg=0.5):
    """(free, occupied) boolean arrays over the cells, from the raw sweep, polar like Autoware's grid:
    per azimuth bin the space is free up to the FIRST obstacle return (or the farthest return if there is no
    obstacle); beyond the first obstacle it is unknown. A plain 2D ray cast would clear cars whose roof the
    rays pass over (MEASURED: 57 % false-free on GT footprints), so it is not used."""
    origin = fr.lidar[0][1][:2, 3]
    hag = raw[:, 2] - EL.ground_height(raw)
    obst = (hag > EL.GROUND_MARGIN) & (hag < EL.TOP)
    d = raw[:, :2] - origin
    r = np.hypot(d[:, 0], d[:, 1])
    nb = int(round(360 / bin_deg))
    b = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360 / bin_deg).astype(int) % nb
    far = np.zeros(nb)
    np.maximum.at(far, b, r)
    first = np.full(nb, np.inf)
    np.minimum.at(first, b[obst], r[obst])
    limit = np.minimum(far, first - 0.5)
    dc = np.stack([CX - origin[0], CY - origin[1]], 1)
    bc = (np.degrees(np.arctan2(dc[:, 1], dc[:, 0])) % 360 / bin_deg).astype(int) % nb
    free = np.hypot(dc[:, 0], dc[:, 1]) < limit[bc]
    occ = obstacle_cells(raw[obst])
    return free & ~occ, occ


def lidar_polar(obst, origin=(0.9, 0.0)):
    """Free cells from the nearest obstacle point per 1 deg azimuth (obstacle points or the polar message)."""
    o = np.asarray(origin)
    near = np.full(360, R_MAX + 1.0)
    if len(obst):
        d = obst[:, :2] - o
        b = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360).astype(int)
        np.minimum.at(near, b, np.hypot(d[:, 0], d[:, 1]))
    dc = np.stack([CX - o[0], CY - o[1]], 1)
    bc = (np.degrees(np.arctan2(dc[:, 1], dc[:, 0])) % 360).astype(int)
    return np.hypot(dc[:, 0], dc[:, 1]) < near[bc] - 0.5


def obstacle_cells(obst):
    occ = np.zeros(N_CELLS, bool)
    if len(obst):
        k = cell_index(obst[:, 0], obst[:, 1])
        occ[k[k >= 0]] = True
    return occ


# ------------------------------------------------------------------------------------------------ camera
def _views(fr, seg, src):
    """(camera, mask, x0, y0, w, h) per node view in image pixels."""
    from nuscenes_detectors import tile_rects
    out = []
    for ch, cam in fr.cams.items():
        if src == "n1":
            out.append((cam, seg[f"{ch}|n1"], 0.0, 0.0, float(cam.W), float(cam.H)))
        else:
            for k, (x0, y0, w) in enumerate(tile_rects("t116", cam.W, cam.H, cam.K[1, 2])):
                out.append((cam, seg[f"{ch}|t116|{k}"], x0, y0, w, w))
    return out


def boundary_rows(mask):
    """Per column: index of the lowest row that is NOT free, scanning from the bottom (-1 = all free).
    Returned as 'first free row from the top of the free run', i.e. rows > b are free."""
    free = np.isin(mask, FREE_CLASSES)
    H = mask.shape[0]
    b = np.full(mask.shape[1], -1)
    for j in range(mask.shape[1]):
        col = free[::-1, j]
        nf = np.flatnonzero(~col)
        b[j] = H - 1 - nf[0] if len(nf) else -1               # row index of the first non-free cell from the bottom
    return b


def camera_free(fr, seg, src):
    """Free cells from the node free-space columns, and the message bytes."""
    free = np.zeros(N_CELLS, bool)
    pts = np.vstack([CX, CY, np.zeros(N_CELLS)])
    n_msgs = 0
    for cam, m, x0, y0, w, h in _views(fr, seg, src):
        n_msgs += 1
        b = boundary_rows(m)
        uv, depth = geo.project_points(cam.K, geo.invert_T(cam.T_ref_cam), pts)
        u, v = uv
        ok = (depth > 0.5) & (u >= x0) & (u < x0 + w) & (v >= y0) & (v < y0 + h)
        idx = np.flatnonzero(ok)
        mj = np.clip(((u[idx] - x0) / w * m.shape[1]).astype(int), 0, m.shape[1] - 1)
        mi = np.clip(((v[idx] - y0) / h * m.shape[0]).astype(int), 0, m.shape[0] - 1)
        free[idx[mi > b[mj]]] = True
    return free, n_msgs


def camera_unknown(fr, seg, src, max_range=R_MAX):
    """UNKNOWN obstacle objects from columns whose boundary is an obstacle class."""
    out = []
    for cam, m, x0, y0, w, h in _views(fr, seg, src):
        b = boundary_rows(m)
        pts = []
        for j, row in enumerate(b):
            if row < 0 or m[row, j] not in OBSTACLE_CLASSES:
                continue
            u = x0 + (j + 0.5) / m.shape[1] * w
            v = y0 + (row + 1.0) / m.shape[0] * h                 # bottom edge of the obstacle cell
            o = EC.lift_box(cam, (u - 1, v - 1, u + 1, v, 0.5, 0))   # group id 0 -> 'unknown'
            if o is not None and math.hypot(o["x"], o["y"]) <= max_range:
                pts.append(o)
        group = []
        for o in pts + [None]:
            if o is not None and group and math.hypot(o["x"] - group[-1]["x"], o["y"] - group[-1]["y"]) < 1.5:
                group.append(o)
                continue
            if group:
                x, y = np.mean([g["x"] for g in group]), np.mean([g["y"] for g in group])
                out.append(dict(group[0], x=x, y=y, l=1.0, w=1.0, h=1.0, group="unknown", score=0.5, src="camera_freespace"))
            group = [o] if o is not None else []
    return out


# ------------------------------------------------------------------------------------------------ scoring
def gt_footprint(fr):
    fp = np.zeros(N_CELLS, bool)
    for g in fr.gt:
        if math.hypot(g["x"], g["y"]) > R_MAX + 5:
            continue
        c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
        dx, dy = CX - g["x"], CY - g["y"]
        fp |= (np.abs(c * dx + s * dy) <= g["l"] / 2) & (np.abs(-s * dx + c * dy) <= g["w"] / 2)
    return fp


def object_cells(objs):
    occ = np.zeros(N_CELLS, bool)
    for o in objs:
        if math.hypot(o["x"], o["y"]) > R_MAX + 5:
            continue
        c, s = math.cos(o.get("yaw", 0.0)), math.sin(o.get("yaw", 0.0))
        dx, dy = CX - o["x"], CY - o["y"]
        occ |= (np.abs(c * dx + s * dy) <= o["l"] / 2 + 0.25) & (np.abs(-s * dx + c * dy) <= o["w"] / 2 + 0.25)
    return occ


def score(free, fp, ref_free):
    return dict(false_free=float((free & fp).sum() / max(fp.sum(), 1)),
                free_cov=float((free & ref_free).sum() / max(ref_free.sum(), 1)),
                free_m2=float(free.sum() * CELL * CELL), fp_cells=int(fp.sum()))


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    frames = D.frames()
    if a.selftest:
        ff, n = [], 0
        for fr in frames[::10]:
            raw = D.lidar_points(fr)
            ref, _ = lidar_raycast(fr, raw)
            fp = np.zeros(N_CELLS, bool)
            for g in fr.gt:
                if g["n_lidar"] > 0 and math.hypot(g["x"], g["y"]) < R_MAX:
                    c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
                    dx, dy = CX - g["x"], CY - g["y"]
                    fp |= (np.abs(c * dx + s * dy) <= g["l"] / 2 - 0.25) & (np.abs(-s * dx + c * dy) <= g["w"] / 2 - 0.25)
            ff.append((ref & fp).sum() / max(fp.sum(), 1))
        print(f"LiDAR ray-cast reference: false-free on (shrunk) GT footprints with LiDAR points, mean {np.mean(ff):.4f} "
              f"over {len(ff)} keyframes (MEASURED)")


if __name__ == "__main__":
    main()
