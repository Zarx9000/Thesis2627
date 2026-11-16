"""
central.py -- Fusion operators of the central unit and the architecture registry.

Each operator is a simplified reimplementation of an Autoware perception node [13]; the Autoware name is
given next to it. They take what the sensors sent (see the interface levels in edge_*.py) and return one
object list in the reference ego frame.

late_merge    object_association_merger: Hungarian association of two object lists on Mahalanobis
              distance (gate chi2(2 dof, 99 %) = 9.21, at most 6 m), position fused by inverse covariance
              (so a camera's good bearing and a LiDAR's or radar's good range combine), class: a named
              class wins over UNKNOWN, camera class wins over LiDAR class; velocity from whoever has it.
              Unmatched objects: kept ('all'), kept only when moving faster than 1 m/s ('moving', used for
              radar to suppress static clutter, ASSUMED), or dropped ('none').
roi_cluster   roi_cluster_fusion: LiDAR clusters (L2 point sets) projected into each image; the 2D box
              of the projected points is matched to camera ROIs by horizontal IoU (Autoware's use_iou_x
              mode; >= 0.5 and some vertical overlap, ASSUMED). Full 2D IoU fails here: ground removal and
              the sparse 32-beam rows leave projected clusters much shorter than the ROI (only 31 % of ROIs
              reach IoU 0.3, against 60 % for horizontal IoU 0.3, MEASURED on 20 keyframes); a matched cluster
              takes the ROI class and score, unmatched clusters stay UNKNOWN (kept as obstacles).
roi_object    roi_detected_object_fusion: the same with the corners of fitted LiDAR boxes (L3), so the
              LiDAR side can be fully edge-processed.
roi_depth     roi_pointcloud_fusion / the error-budget 'lidar_oracle': median depth of the LiDAR obstacle
              points (L1) in the central half of each ROI (whole ROI if fewer than 3 points) replaces the
              flat-ground range. ROIs without LiDAR points fall back to flat ground.
radar_attach  radar_fusion_to_detected_object: radar points within the object footprint plus 1 m give the
              object a velocity (mean compensated radial velocity); position unchanged.
paint         pointpainting_fusion [15], with clustering instead of a learned detector: LiDAR obstacle points
              (L1) take the class of the node mask (L2mask) they project onto; vehicle-painted and
              pedestrian-painted points are clustered separately (vehicle 0.7 m, pedestrian 0.4 m tolerance
              with 0.2 m voxels and 3 points minimum, ASSUMED), so a crowd can split into persons and a
              pedestrian next to a car no longer merges with it; unpainted points are clustered as usual and
              stay UNKNOWN. Pedestrian objects: centroid of the points, prior size.
radar_roi     camera-radar frustum association (in the spirit of CenterFusion [16]): radar points whose
              azimuth lies inside the ROI's horizontal extent (+-1 deg) are candidates; the one closest to
              the flat-ground range wins if it lies within max(3 sigma_r, 30 %) of it. It gives range and
              radial velocity to the camera object.
"""

import math
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edge_camera as EC                                      # noqa: E402
import edge_lidar as EL                                       # noqa: E402

sys.path.insert(0, EC.D.cm.NUSC_SIM)
import geometry as geo                                        # noqa: E402

CHI2_GATE = 9.21
MAX_ASSOC = 6.0
ROI_IOU = 0.5
IOU_MODE = "x"
MOVING = 1.0


# ------------------------------------------------------------------------------------------------ helpers
def cov(o):
    """2x2 position covariance from radial / tangential sigma about the line of sight from the ego origin."""
    b = math.atan2(o["y"], o["x"])
    R = np.array([[math.cos(b), -math.sin(b)], [math.sin(b), math.cos(b)]])
    return R @ np.diag([o["sigma_r"] ** 2, o["sigma_t"] ** 2]) @ R.T


def _named(o):
    return o["group"] != "unknown"


def _fuse_pair(a, b):
    """a has priority for class (camera before LiDAR before radar)."""
    Ca, Cb = cov(a), cov(b)
    Ia, Ib = np.linalg.inv(Ca), np.linalg.inv(Cb)
    C = np.linalg.inv(Ia + Ib)
    p = C @ (Ia @ [a["x"], a["y"]] + Ib @ [b["x"], b["y"]])
    shape_src = b if b["src"] == "lidar" or "lidar" in b["src"] else a
    o = dict(a)
    o.update(x=p[0], y=p[1], l=shape_src["l"], w=shape_src["w"], h=shape_src["h"], yaw=shape_src["yaw"],
             score=max(a["score"], b["score"]), src=f"{a['src']}+{b['src']}")
    ev = np.linalg.eigh(C)
    o["sigma_r"] = o["sigma_t"] = float(math.sqrt(ev[0].max()))      # conservative, isotropic after fusion
    if not _named(a) and _named(b):
        o["group"] = b["group"]
    if not np.isfinite(a.get("vx", np.nan)) and np.isfinite(b.get("vx", np.nan)):
        o["vx"], o["vy"] = b["vx"], b["vy"]
    return o


def late_merge(a, b, keep_a="all", keep_b="all"):
    """object_association_merger: a has priority (class); positions fused by covariance."""
    if not a or not b:
        return _keep(a, keep_a) + _keep(b, keep_b)
    cost = np.full((len(a), len(b)), 1e6)
    for i, oa in enumerate(a):
        for j, ob in enumerate(b):
            if _named(oa) and _named(ob) and oa["group"] != ob["group"]:
                continue
            d = np.array([oa["x"] - ob["x"], oa["y"] - ob["y"]])
            if np.hypot(*d) > MAX_ASSOC:
                continue
            m = d @ np.linalg.solve(cov(oa) + cov(ob), d)
            if m <= CHI2_GATE:
                cost[i, j] = m
    ri, ci = linear_sum_assignment(cost)
    pairs = [(i, j) for i, j in zip(ri, ci) if cost[i, j] < 1e6]
    ua = set(range(len(a))) - {i for i, _ in pairs}
    ub = set(range(len(b))) - {j for _, j in pairs}
    return ([_fuse_pair(a[i], b[j]) for i, j in pairs] + _keep([a[i] for i in sorted(ua)], keep_a)
            + _keep([b[j] for j in sorted(ub)], keep_b))


def _keep(objs, mode):
    if mode == "all":
        return list(objs)
    if mode == "moving":
        return [o for o in objs if np.isfinite(o.get("vx", np.nan)) and math.hypot(o["vx"], o["vy"]) > MOVING]
    return []


def _project(cam, pts):
    uv, depth = geo.project_points(cam.K, geo.invert_T(cam.T_ref_cam), pts[:, :3].T)
    return uv, depth


# ------------------------------------------------------------------------------------------------ ROI fusion
def iou_x(a, b):
    """Horizontal IoU (Autoware use_iou_x), zero when the boxes do not overlap vertically."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ux = np.maximum(a[:, None, 2], b[None, :, 2]) - np.minimum(a[:, None, 0], b[None, :, 0])
    vy = (np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])) > 0
    return np.where(vy, ix / np.maximum(ux, 1e-9), 0.0)


def _assign_by_iou(boxes2d, rois_cam):
    """Greedy best-IoU assignment of projected boxes to ROIs. Returns {box index: roi row}."""
    if len(boxes2d) == 0 or len(rois_cam) == 0:
        return {}
    b2 = [b for _, b in boxes2d]
    iou = iou_x(b2, rois_cam[:, :4]) if IOU_MODE == "x" else geo.iou_matrix(b2, rois_cam[:, :4])
    out, used = {}, set()
    for flat in np.argsort(-iou, axis=None):
        i, j = np.unravel_index(flat, iou.shape)
        if iou[i, j] < ROI_IOU:
            break
        if boxes2d[i][0] in out or j in used:
            continue
        out[boxes2d[i][0]] = rois_cam[j]
        used.add(j)
    return out


def _labelled(objs, labels):
    """Apply ROI labels {object index: roi row} to LiDAR objects; vehicle boxes get the size correction."""
    out = []
    for k, o in enumerate(objs):
        o = dict(o)
        if k in labels:
            roi = labels[k]
            o["group"] = EC.GROUP_NAME[int(roi[5])]
            o["score"] = float(roi[4])
            o["src"] = "lidar+camera_roi"
            if o["group"] == "vehicle":
                o["x"], o["y"], o["l"], o["w"] = EL.extend_to_prior(o["x"], o["y"], o["l"], o["w"], o["yaw"])
        elif o["group"] != "unknown" and o["src"] == "lidar":
            o["group"] = "unknown"             # LiDAR-only class heuristics are not trusted once a camera exists
        out.append(o)
    return out


def roi_cluster(e, src):
    fr, obst, clusters = e["frame"], e["lidar_obst"], e["lidar_clusters"]
    objs = e["lidar_objects"]
    labels = {}
    for ch, cam in fr.cams.items():
        boxes = []
        for k, idx in enumerate(clusters):
            uv, depth = _project(cam, obst[idx])
            ok = (depth > 0.5) & (uv[0] >= 0) & (uv[0] < cam.W) & (uv[1] >= 0) & (uv[1] < cam.H)
            if ok.sum() < max(3, 0.5 * len(idx)):
                continue
            boxes.append((k, (uv[0, ok].min(), uv[1, ok].min(), uv[0, ok].max(), uv[1, ok].max())))
        for k, roi in _assign_by_iou(boxes, e[f"rois_{src}"][ch]).items():
            if k not in labels or roi[4] > labels[k][4]:
                labels[k] = roi
    return _labelled(objs, labels)


def roi_object(e, src):
    fr, objs = e["frame"], e["lidar_objects"]
    labels = {}
    for ch, cam in fr.cams.items():
        boxes = []
        for k, o in enumerate(objs):
            T = geo.make_T((o["x"], o["y"], o["z"]), geo.yaw_to_quat(o["yaw"]))
            b = geo.project_box_2d(cam.K, geo.invert_T(cam.T_ref_cam), T, (o["l"], o["w"], o["h"]), (cam.W, cam.H))
            if b is not None:
                boxes.append((k, b))
        for k, roi in _assign_by_iou(boxes, e[f"rois_{src}"][ch]).items():
            if k not in labels or roi[4] > labels[k][4]:
                labels[k] = roi
    return _labelled(objs, labels)


def roi_depth(e, src, min_points=3):
    fr, obst = e["frame"], e["lidar_obst"]
    out = []
    for ch, cam in fr.cams.items():
        rois = e[f"rois_{src}"][ch]
        if len(rois) == 0:
            continue
        uv, depth = _project(cam, obst)
        front = depth > 0.5
        uv, depth = uv[:, front], depth[front]
        for b in rois:
            x0, y0, x1, y1 = b[:4]
            cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
            z = None
            for shrink in (0.5, 1.0):
                inside = (np.abs(uv[0] - cx) <= hw * shrink) & (np.abs(uv[1] - cy) <= hh * shrink)
                if inside.sum() >= min_points:
                    z = float(np.median(depth[inside]))
                    break
            o = EC.lift_box(cam, b, depth=z)
            if o is not None:
                o["src"] = "camera+lidar_depth" if z is not None else "camera"
                out.append(o)
    return EC.merge_duplicates(out)


def radar_attach(objs, radar_pts, margin=1.0):
    out = []
    for o in objs:
        o = dict(o)
        c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
        dx, dy = radar_pts[:, 0] - o["x"], radar_pts[:, 1] - o["y"]
        inside = (np.abs(c * dx + s * dy) <= o["l"] / 2 + margin) & (np.abs(-s * dx + c * dy) <= o["w"] / 2 + margin)
        if inside.any():
            o["vx"], o["vy"] = float(radar_pts[inside, 3].mean()), float(radar_pts[inside, 4].mean())
            o["src"] = o["src"] + "+radar_vel"
        out.append(o)
    return out


def radar_roi(e, src, margin_deg=1.0):
    fr, rp = e["frame"], e["radar_pts"]
    out = []
    for ch, cam in fr.cams.items():
        c = cam.T_ref_cam[:3, 3]
        az_r = np.arctan2(rp[:, 1] - c[1], rp[:, 0] - c[0])
        rng_r = np.hypot(rp[:, 0] - c[0], rp[:, 1] - c[1])
        for b in e[f"rois_{src}"][ch]:
            fg = EC.lift_box(cam, b)
            if fg is None:
                continue
            az = []
            for u in (b[0], b[2]):
                _, d = EC.ray_ref(cam, u, (b[1] + b[3]) / 2)
                az.append(math.atan2(d[1], d[0]))
            lo, hi = min(az) - math.radians(margin_deg), max(az) + math.radians(margin_deg)
            if hi - lo > math.pi:                                   # wrap-around guard (not expected at 70 deg FOV)
                out.append(fg)
                continue
            dz = (az_r - lo + math.pi) % (2 * math.pi) - math.pi
            cand = np.flatnonzero((dz >= 0) & (dz <= hi - lo))
            r_fg = math.hypot(fg["x"] - c[0], fg["y"] - c[1])
            if len(cand):
                k = cand[np.argmin(np.abs(rng_r[cand] - r_fg))]
                if abs(rng_r[k] - r_fg) <= max(3 * fg["sigma_r"], 0.3 * r_fg):
                    d_cam, d = EC.ray_ref(cam, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    depth = rng_r[k] / max(1e-6, math.hypot(d[0], d[1]))
                    o = EC.lift_box(cam, b, depth=depth, depth_sigma=0.4, vel=(rp[k, 3], rp[k, 4]))
                    if o is not None:
                        o["src"] = "camera+radar"
                        out.append(o)
                        continue
            out.append(fg)
    return EC.merge_duplicates(out)


# ------------------------------------------------------------------------------------------------ painting
PAINT_TOL = {"vehicle": (0.7, 0.3, 5), "pedestrian": (0.4, 0.2, 3)}     # tolerance, voxel, min points


def paint_labels(e, src):
    """Class id per obstacle point (0 none, 1 vehicle, 2 pedestrian) from the node masks."""
    from nuscenes_detectors import tile_rects
    fr, obst, seg = e["frame"], e["lidar_obst"], e["seg"]
    lab = np.zeros(len(obst), np.uint8)
    for ch, cam in fr.cams.items():
        uv, depth = _project(cam, obst)
        u, v = uv
        ok = (depth > 0.5) & (u >= 0) & (u < cam.W) & (v >= 0) & (v < cam.H) & (lab == 0)
        idx = np.flatnonzero(ok)
        if src == "n1":
            m = seg[f"{ch}|n1"]
            mi = np.clip((v[idx] / cam.H * m.shape[0]).astype(int), 0, m.shape[0] - 1)
            mj = np.clip((u[idx] / cam.W * m.shape[1]).astype(int), 0, m.shape[1] - 1)
            lab[idx] = m[mi, mj]
        else:
            for k, (x0, y0, w) in enumerate(tile_rects("t116", cam.W, cam.H, cam.K[1, 2])):
                m = seg[f"{ch}|t116|{k}"]
                j = idx[(u[idx] >= x0) & (u[idx] < x0 + w) & (v[idx] >= y0) & (v[idx] < y0 + w) & (lab[idx] == 0)]
                mi = np.clip(((v[j] - y0) / w * m.shape[0]).astype(int), 0, m.shape[0] - 1)
                mj = np.clip(((u[j] - x0) / w * m.shape[1]).astype(int), 0, m.shape[1] - 1)
                lab[j] = m[mi, mj]
    return lab


def paint(e, src):
    obst = e["lidar_obst"]
    lab = paint_labels(e, src)
    out = []
    for cid, group in ((1, "vehicle"), (2, "pedestrian")):
        sel = np.flatnonzero(lab == cid)
        tol, vox, mn = PAINT_TOL[group]
        for c in EL.cluster(obst[sel], tol, vox, mn):
            p = obst[sel[c]]
            h = float(p[:, 5].max())
            if group == "vehicle":
                cx, cy, l, w, yaw = EL.lshape(p[:, :2])
                cx, cy, l, w = EL.extend_to_prior(cx, cy, l, w, yaw)
            else:
                cx, cy = p[:, 0].mean(), p[:, 1].mean()
                l = w = 0.7
                yaw = 0.0
            out.append(dict(x=cx, y=cy, z=h / 2, l=l, w=w, h=h, yaw=yaw, group=group, score=min(1.0, len(c) / 10.0),
                            vx=np.nan, vy=np.nan, n_points=len(c), sigma_r=0.3, sigma_t=0.3, src="lidar_painted"))
    rest = np.flatnonzero(lab == 0)
    for o in EL.objects(obst[rest], EL.cluster(obst[rest])):
        o["group"] = "unknown"
        out.append(o)
    return out


# ------------------------------------------------------------------------------------------------ registry
def pipelines(cam_sources, cam_label):
    P = {}
    P["LR_late"] = ("LiDAR objects + radar objects, late merge (moving radar kept)",
                    lambda e: late_merge(e["lidar_objects"], e["radar_objects"], "all", "moving"))
    P["LR_attach"] = ("LiDAR objects + radar velocity attached",
                      lambda e: radar_attach(e["lidar_objects"], e["radar_pts"]))
    for s in cam_sources:
        lab = cam_label[s]
        P[f"CL_late[{s}]"] = (f"camera 3D objects ({lab}) + LiDAR objects, late merge",
                              lambda e, s=s: late_merge(e[f"cam_{s}"], e["lidar_objects"]))
        P[f"CL_roiobj[{s}]"] = (f"camera ROIs ({lab}) + LiDAR objects, roi_detected_object_fusion",
                                lambda e, s=s: roi_object(e, s))
        P[f"CL_roicluster[{s}]"] = (f"camera ROIs ({lab}) + LiDAR clusters, roi_cluster_fusion",
                                    lambda e, s=s: roi_cluster(e, s))
        P[f"CL_roidepth[{s}]"] = (f"camera ROIs ({lab}) + LiDAR obstacle points: ROI depth, then unknown LiDAR objects merged",
                                  lambda e, s=s: late_merge(roi_depth(e, s), as_unknown(e["lidar_objects"])))
        P[f"CR_late[{s}]"] = (f"camera 3D objects ({lab}) + radar objects, late merge (moving radar kept)",
                              lambda e, s=s: late_merge(e[f"cam_{s}"], e["radar_objects"], "all", "moving"))
        P[f"CR_roi[{s}]"] = (f"camera ROIs ({lab}) + radar points, frustum association",
                             lambda e, s=s: radar_roi(e, s))
        P[f"CLR_late[{s}]"] = (f"camera, LiDAR and radar objects ({lab}), late merge",
                               lambda e, s=s: late_merge(late_merge(e[f"cam_{s}"], e["lidar_objects"]),
                                                         e["radar_objects"], "all", "moving"))
        P[f"CLR_autoware[{s}]"] = (f"roi_cluster_fusion ({lab}) + radar velocity attached (Autoware-like)",
                                   lambda e, s=s: radar_attach(roi_cluster(e, s), e["radar_pts"]))
        P[f"CLR_mid[{s}]"] = (f"ROI depth + unknown LiDAR objects ({lab}) + radar velocity attached",
                              lambda e, s=s: radar_attach(late_merge(roi_depth(e, s), as_unknown(e["lidar_objects"])),
                                                          e["radar_pts"]))
    for s in [s for s in cam_sources if s != "full1280"]:      # masks exist for node inputs only
        lab = cam_label[s]
        P[f"CL_paint[{s}]"] = (f"node masks ({lab}) painted onto LiDAR obstacle points, class-wise clustering",
                               lambda e, s=s: paint(e, s))
        P[f"CLR_paint[{s}]"] = (f"CL_paint ({lab}) + radar velocity attached",
                                lambda e, s=s: radar_attach(paint(e, s), e["radar_pts"]))
    return P


def as_unknown(objs):
    """Copies of the objects with their class set to UNKNOWN (LiDAR heuristics not trusted next to a camera)."""
    return [dict(o, group="unknown") for o in objs]
