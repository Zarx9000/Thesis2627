"""
edge_camera.py -- What a camera (node or conventional) can send: 2D ROIs, or 3D objects lifted on the node.

ROI sources (2D detections cached by emulation/nuscenes_detectors.py, groups person / vehicle only):
    full1280   YOLO11n float32 on the whole 1600x900 image at 1280 px        central unit (raw image link)
    n1         YOLO11n int8, one 256 px node per camera (4.0 px/deg)          smart node
    t116       YOLO11n int8, 12 nodes of 11.6 deg per camera (24.8 px/deg)    smart nodes, cross-node NMS
               (the NMS is the one used in nuscenes_detectors_analyse.py, IoU 0.5 per group)

Flat-ground lift (reimplemented from M02_autoware_nuscenes_replay camera_object_lifter.lift_one, which cannot
be imported without ROS): the bottom-centre pixel of the box is intersected with the ground plane z = 0,
pushed back by (length + width) / 4 along the viewing ray, with the class size prior. Range sigma from a
pixel error of 3 px: sigma_r = r^2 / (f h) * 3 + 0.3 m. Duplicates across cameras: greedy, same group
within 2 m (the lifter's merge_distance). All parameters are the lifter defaults.

The lift also accepts an external range per ROI (roi_depth / radar_roi fusion in central.py).
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "emulation"))
import data as D                                              # noqa: E402
from nuscenes_detectors import CACHE as DET_CACHE, DETECTORS, TILING_NAMES   # noqa: E402
from nuscenes_detectors_analyse import nms                    # noqa: E402

SOURCES = {"full1280": ("y11n", "full1280"), "n1": ("y11n_int8", "n1"), "t116": ("y11n_int8", "t116"),
           # intermediate node layouts (gate studies only): 3 nodes at 7.9 px/deg (overlapping), 3 nodes at
           # 11.9 px/deg (no overlap), 5 nodes at 11.9 px/deg (50 % overlap); one 256 px inference per node
           "n2": ("y11n_int8", "n2"), "n3": ("y11n_int8", "n3_o0"), "n3o50": ("y11n_int8", "n3_o50")}
CACHE_GROUP = {0: "pedestrian", 1: "vehicle"}                 # group ids used by the detection cache
PRIORS = {"vehicle": (4.6, 1.95, 1.75), "pedestrian": (0.7, 0.7, 1.75), "unknown": (1.0, 1.0, 1.0)}   # lifter priors (car, pedestrian, unknown)
PIXEL_SIGMA = 3.0
MERGE_DISTANCE = 2.0
MAX_LIFT_RANGE = 60.0
_preds = None


def _load_preds():
    global _preds
    if _preds is None:
        _preds = np.load(os.path.join(DET_CACHE, "preds.npy"))
    return _preds


def rois(source, preds=None):
    """dict img_idx -> array (n x 6): x0, y0, x1, y1, score, group id (1 vehicle, 2 pedestrian).
    preds: a detection table in the preds.npy layout (default: the keyframe cache; sweeps: sweep_preds.npy)."""
    p = _load_preds() if preds is None else preds
    det, til = SOURCES[source]
    p = p[(p[:, 1] == DETECTORS.index(det)) & (p[:, 2] == TILING_NAMES.index(til))]
    out = {}
    order = np.argsort(p[:, 0], kind="stable")
    p = p[order]
    cuts = np.flatnonzero(np.diff(p[:, 0])) + 1
    for chunk in np.split(p, cuts):
        if len(chunk) == 0:
            continue
        if chunk[:, 3].max() > 0:                             # more than one tile: cross-node NMS
            chunk = chunk[nms(chunk[:, 4:8], chunk[:, 8], chunk[:, 9])]
        g = np.array([D.GROUPS[CACHE_GROUP[int(k)]] for k in chunk[:, 9]])
        out[int(chunk[0, 0])] = np.column_stack([chunk[:, 4], chunk[:, 5], chunk[:, 4] + chunk[:, 6],
                                                 chunk[:, 5] + chunk[:, 7], chunk[:, 8], g])
    return out


GROUP_NAME = {v: k for k, v in D.GROUPS.items()}


def ray_ref(cam, u, v):
    """Unit-z ray direction of pixel (u, v) in the camera frame and its direction in the reference frame."""
    d_cam = np.linalg.solve(cam.K, np.array([u, v, 1.0]))
    return d_cam, cam.T_ref_cam[:3, :3] @ d_cam


def lift_box(cam, box, depth=None, depth_sigma=None, vel=None):
    """One 2D box -> 3D object dict, flat ground unless an optical-axis depth is given."""
    x0, y0, x1, y1, score, g = box
    group = GROUP_NAME[int(g)]
    length, width, height = PRIORS[group]
    half = (length + width) / 4.0
    c = cam.T_ref_cam[:3, 3]
    f = cam.K[1, 1]
    if depth is not None:
        d_cam, _ = ray_ref(cam, (x0 + x1) / 2, (y0 + y1) / 2)
        p = c + cam.T_ref_cam[:3, :3] @ (d_cam * depth)
        rng = math.hypot(p[0], p[1])
        sigma_r = depth_sigma if depth_sigma is not None else 0.3 + 0.02 * rng
    else:
        _, d = ray_ref(cam, (x0 + x1) / 2, y1)
        if d[2] >= -1e-6:
            return None
        p = c + (-c[2] / d[2]) * d
        rng = math.hypot(p[0], p[1])
        sigma_r = rng * rng / (f * c[2]) * PIXEL_SIGMA + 0.3
        if y1 >= cam.H - 2:
            sigma_r *= 3.0
    if rng > MAX_LIFT_RANGE:
        return None
    ray = p[:2] - c[:2]
    ray /= max(1e-6, np.linalg.norm(ray))
    x, y = p[0] + ray[0] * half, p[1] + ray[1] * half
    o = dict(x=x, y=y, z=height / 2, l=length, w=width, h=height, yaw=0.0, group=group, score=float(score),
             vx=np.nan, vy=np.nan, sigma_r=sigma_r, sigma_t=rng * PIXEL_SIGMA / f + 0.3,
             bearing=math.atan2(ray[1], ray[0]), cam=cam.name, box=(x0, y0, x1, y1), src="camera")
    if vel is not None:
        o["vx"], o["vy"] = vel
    return o


def merge_duplicates(objs, dist=MERGE_DISTANCE):
    """Greedy duplicate removal across cameras: highest score first, same group within dist."""
    kept = []
    for o in sorted(objs, key=lambda o: -o["score"]):
        if all(k["group"] != o["group"] or math.hypot(k["x"] - o["x"], k["y"] - o["y"]) >= dist for k in kept):
            kept.append(o)
    return kept


def frame_rois(fr, roi_table):
    """dict camera name -> array of ROIs for this keyframe."""
    return {ch: roi_table.get(cam.img_idx, np.zeros((0, 6))) for ch, cam in fr.cams.items()}


def objects(fr, roi_table):
    """L3 camera output: 3D objects lifted on the node (flat ground), merged across cameras."""
    out = []
    for ch, boxes in frame_rois(fr, roi_table).items():
        for b in boxes:
            o = lift_box(fr.cams[ch], b)
            if o is not None:
                out.append(o)
    return merge_duplicates(out)
