#!/usr/bin/env python3
"""
bev.py -- Bird's-eye-view (BEV) grid for one front camera.

Turns per-pixel depth + class (what a camera node can produce) into a top-down
map around the car, builds the same kind of map from LiDAR as ground truth,
and compares the two.

Coordinates are those of the rectified left colour camera (KITTI cam 2):
    x  right    (lateral, m)
    y  down     (m)      -> height above the road = CAM_HEIGHT - y
    z  forward  (m)
The BEV image has z pointing up (row 0 = farthest) and x to the right.

Lifting assumes a flat road and a level camera, which is close enough for KITTI.
"""

import numpy as np
import cv2

CAM_HEIGHT = 1.65            # KITTI colour camera height above the road (m)
X_MIN, X_MAX = -20.0, 20.0   # lateral extent of the map (m)
Z_MIN, Z_MAX = 0.0, 40.0     # forward extent of the map (m)
RES = 0.2                    # cell size (m)
NX = int(round((X_MAX - X_MIN) / RES))
NZ = int(round((Z_MAX - Z_MIN) / RES))
MIN_H, MAX_H = 0.3, 2.5      # a point between these heights above the road is an obstacle
MAX_DEPTH = 80.0             # standard KITTI evaluation cap (m)


# ─────────────────────────────────────────────────────────────────────────────
# Cell states (also used as pixel groups, so one 4-bit code covers both)
# ─────────────────────────────────────────────────────────────────────────────

NOT_VISIBLE, UNKNOWN, FREE, ROAD, GROUND, VEHICLE, VRU, OBSTACLE = range(8)
SKY = NOT_VISIBLE            # pixel group for sky: never lifted

STATE_NAMES = [
    "not visible", "unknown / occluded", "free", "road",
    "sidewalk / terrain", "vehicle", "person / cyclist", "obstacle",
]
STATE_COLORS = np.array([
    ( 10,  10,  24),
    ( 42,  42,  62),
    (110, 110, 130),
    (128,  64, 128),
    ( 80, 140,  80),
    ( 40, 110, 255),
    (230,  30,  60),
    (235, 200,  70),
], dtype=np.uint8)

OCCUPIED    = np.array([VEHICLE, VRU, OBSTACLE])   # sorted, used with searchsorted
FREE_STATES = np.array([FREE, ROAD, GROUND])

# Cityscapes trainId (same order as segmentation/seg_live.py CLASSES) -> group
CITYSCAPES_TO_GROUP = np.array([
    ROAD,      # road
    GROUND,    # sidewalk
    OBSTACLE,  # building
    OBSTACLE,  # wall
    OBSTACLE,  # fence
    OBSTACLE,  # pole
    OBSTACLE,  # traffic light
    OBSTACLE,  # traffic sign
    OBSTACLE,  # vegetation
    GROUND,    # terrain
    SKY,       # sky
    VRU,       # person
    VRU,       # rider
    VEHICLE,   # car
    VEHICLE,   # truck
    VEHICLE,   # bus
    VEHICLE,   # train
    VRU,       # motorcycle
    VRU,       # bicycle
], dtype=np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Grid geometry (computed once)
# ─────────────────────────────────────────────────────────────────────────────

_xc = X_MIN + (np.arange(NX) + 0.5) * RES
_zc = Z_MAX - (np.arange(NZ) + 0.5) * RES      # row 0 = far
CELL_X, CELL_Z = np.meshgrid(_xc, _zc)         # (NZ, NX) cell centres
CELL_R = np.hypot(CELL_X, CELL_Z)              # horizontal range from the camera
CELL_A = np.arctan2(CELL_X, CELL_Z)            # bearing, 0 = straight ahead, + = right


class Fov:
    """What the camera can see on the ground plane, from intrinsics and image size."""

    def __init__(self, K, img_shape):
        H, W = img_shape[:2]
        self.a_min = float(np.arctan2(-0.5 - K[0, 2], K[0, 0]))
        self.a_max = float(np.arctan2(W - 0.5 - K[0, 2], K[0, 0]))
        # The bottom image row sees the road at one fixed z; everything closer
        # is hidden behind the bonnet (blind zone).
        self.z_near = float(CAM_HEIGHT * K[1, 1] / (H - 0.5 - K[1, 2]))
        self.mask = (CELL_A >= self.a_min) & (CELL_A <= self.a_max)
        self.seen = self.mask & (CELL_Z >= self.z_near)

    def bins(self, angle, n):
        """Angular bin index (0..n-1) across the field of view."""
        b = np.floor((angle - self.a_min) / (self.a_max - self.a_min) * n).astype(np.int64)
        return np.clip(b, 0, n - 1)


def cell_index(x, z):
    """Flat cell index for points (x, z) and a mask of points that fall inside the grid."""
    col = np.floor((x - X_MIN) / RES).astype(np.int64)
    row = np.floor((Z_MAX - z) / RES).astype(np.int64)
    ok = (col >= 0) & (col < NX) & (row >= 0) & (row < NZ)
    return row * NX + col, ok


def unproject(depth, K):
    """Every pixel -> 3D point in the camera frame (flattened x, y, z)."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth.ravel().astype(np.float32)
    x = (u.ravel() - K[0, 2]) * z / K[0, 0]
    y = (v.ravel() - K[1, 2]) * z / K[1, 1]
    return x, y, z


def project(points, K, img_shape):
    """3D camera-frame points -> pixel coordinates and a mask of points inside the image."""
    H, W = img_shape[:2]
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    front = z > 0.5
    zs = np.where(front, z, 1.0)
    u = K[0, 0] * x / zs + K[0, 2]
    v = K[1, 1] * y / zs + K[1, 2]
    inside = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, inside


# ─────────────────────────────────────────────────────────────────────────────
# Rasterisation: points -> BEV
# ─────────────────────────────────────────────────────────────────────────────

def _rasterise(x, z, obs, labels, ground, valid, fov, n_bins, min_pts):
    """
    x, z    : point positions (m)
    obs     : points that are obstacles (right height, obstacle class)
    labels  : group per point (used for obstacle and ground labels), or None
    ground  : points that are road / sidewalk / terrain, or None
    valid   : every point that is a real observation (for how far we can see)
    """
    bev = np.full((NZ, NX), NOT_VISIBLE, np.uint8)
    bev[fov.mask] = UNKNOWN

    r = np.hypot(x, z)
    b = fov.bins(np.arctan2(x, z), n_bins)
    idx, ok = cell_index(x, z)

    # 1. Obstacle cells: at least min_pts obstacle points, label by majority vote
    sel = obs & ok
    counts = np.zeros((len(OCCUPIED), NZ * NX), np.int32)
    lab_i = np.searchsorted(OCCUPIED, labels[sel]) if labels is not None \
        else np.full(sel.sum(), len(OCCUPIED) - 1)
    np.add.at(counts, (lab_i, idx[sel]), 1)
    occ = counts.sum(0) >= min_pts
    occ_label = OCCUPIED[counts.argmax(0)]

    # 2. Per angular bin: nearest confirmed obstacle, farthest observation.
    #    Use the points (not the cells) so every bin a car covers gets a hit.
    hit = np.zeros_like(sel)
    hit[sel] = occ[idx[sel]]
    r_obs = np.full(n_bins, np.inf)
    np.minimum.at(r_obs, b[hit], r[hit])
    r_ext = np.zeros(n_bins)
    np.maximum.at(r_ext, b[valid], r[valid])

    # 3. Ray casting: seen, in front of the first obstacle, not past the last observation
    cb = fov.bins(CELL_A, n_bins)
    free = fov.seen & (CELL_R < r_obs[cb]) & (CELL_R <= r_ext[cb])
    bev[free] = FREE

    # 4. Semantic labels for free cells. Far away, consecutive image rows are
    #    more than 1 m apart on the road, so smooth the votes to fill the gaps.
    if ground is not None:
        gsel = ground & ok
        votes = []
        for grp in (ROAD, GROUND):
            m = gsel & (labels == grp)
            c = np.bincount(idx[m], minlength=NZ * NX).reshape(NZ, NX).astype(np.float32)
            votes.append(cv2.blur(c, (9, 9)))
        road, side = votes
        labelled = free & ((road + side) > 0)
        bev[labelled] = np.where(road >= side, ROAD, GROUND)[labelled]

    occ = occ.reshape(NZ, NX) & fov.mask
    bev[occ] = occ_label.reshape(NZ, NX)[occ]
    return bev


def lift(depth, groups, K, fov, n_bins=160, min_pts=3):
    """Depth map + pixel groups (same resolution, intrinsics K) -> BEV."""
    x, y, z = unproject(depth, K)
    g = groups.ravel()
    h = CAM_HEIGHT - y
    valid = (z > 0.5) & (g != SKY)
    obs = valid & np.isin(g, OCCUPIED) & (h > MIN_H) & (h < MAX_H)
    # Trust the segmentation for the road: depth errors would otherwise make
    # distant road pixels look higher than MIN_H and turn them into obstacles.
    ground = valid & np.isin(g, (ROAD, GROUND))
    return _rasterise(x, z, obs, g, ground, valid, fov, n_bins, min_pts)


def lift_polar(ranges_m, classes, fov, thickness=0.5):
    """Polar obstacle list (one range + class per angular sector, inf = clear) -> BEV."""
    n = len(ranges_m)
    bev = np.full((NZ, NX), NOT_VISIBLE, np.uint8)
    bev[fov.mask] = UNKNOWN
    cb = fov.bins(CELL_A, n)
    rr = ranges_m[cb]
    bev[fov.seen & (CELL_R < rr)] = FREE
    arc = fov.mask & (CELL_R >= rr) & (CELL_R < rr + thickness)
    bev[arc] = classes[cb][arc]
    return bev


def gt_bev(lidar_cam, K, img_shape, fov, n_bins=160, min_pts=2):
    """Ground-truth BEV from LiDAR points (camera frame), limited to what the camera sees."""
    _, _, inside = project(lidar_cam, K, img_shape)
    x, y, z = lidar_cam[inside].T
    h = CAM_HEIGHT - y
    obs = (h > MIN_H) & (h < MAX_H)
    valid = np.ones_like(obs)
    return _rasterise(x, z, obs, None, None, valid, fov, n_bins, min_pts)


def colorize(bev):
    return STATE_COLORS[bev]


def outline(mask, width=1):
    """Ring of cells just around the True cells of mask (to draw one map's obstacles over another)."""
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask


# ─────────────────────────────────────────────────────────────────────────────
# Metrics: predicted BEV vs LiDAR BEV
# ─────────────────────────────────────────────────────────────────────────────

def nearest_per_sector(bev, fov, n=64):
    """Nearest occupied cell range per angular sector (inf = nothing)."""
    occ = np.isin(bev, OCCUPIED) & fov.mask
    out = np.full(n, np.inf)
    np.minimum.at(out, fov.bins(CELL_A, n)[occ], CELL_R[occ])
    return out


def _dist_to(mask):
    """Distance (m) from every cell to the nearest cell in mask."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) * RES


def compare(pred, gt, fov, tol=1.0, n_sectors=64):
    """
    occ_f1      : obstacle cells matched within tol metres (precision and recall combined)
    free_iou    : overlap of free space
    near_err_m  : median |pred - gt| of the nearest obstacle per sector
    near_recall : share of sectors with a GT obstacle where pred is within max(tol, 10%)
    """
    p_occ, g_occ = np.isin(pred, OCCUPIED), np.isin(gt, OCCUPIED)
    p_free, g_free = np.isin(pred, FREE_STATES), np.isin(gt, FREE_STATES)

    union = (p_free | g_free).sum()
    free_iou = (p_free & g_free).sum() / union if union else np.nan

    prec = float(np.mean(_dist_to(g_occ)[p_occ] <= tol)) if p_occ.any() else np.nan
    rec  = float(np.mean(_dist_to(p_occ)[g_occ] <= tol)) if g_occ.any() else np.nan
    if np.isnan(prec) or np.isnan(rec):
        f1 = np.nan
    else:
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0

    pn = nearest_per_sector(pred, fov, n_sectors)
    gn = nearest_per_sector(gt, fov, n_sectors)
    has_gt = np.isfinite(gn)
    both = has_gt & np.isfinite(pn)
    err = np.full(n_sectors, np.inf)
    err[both] = np.abs(pn[both] - gn[both])
    found = both & (err <= np.maximum(tol, 0.1 * gn))

    return {
        "occ_f1": f1,
        "occ_prec": prec,
        "occ_rec": rec,
        "free_iou": float(free_iou),
        "near_err_m": float(np.median(err[both])) if both.any() else np.nan,
        "near_recall": float(found.sum() / has_gt.sum()) if has_gt.any() else np.nan,
    }
