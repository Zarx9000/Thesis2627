#!/usr/bin/env python3
"""
node.py -- What the smart camera node sends, and how the central unit turns it into a BEV.

Modes (bytes per frame for a 1242x375 KITTI image):
    raw     RGB pixels, central unit runs the models itself      ~1.4 MB
    full    float16 depth + uint8 class map at full resolution  ~1.4 MB
    grid64  64x64 uint8 depth + 64x64 4-bit class map            6,144 B
    polar   64 angular sectors: nearest obstacle (uint16 cm) + class (uint8)   192 B

The node side is node_encode(); the central side is central_bev().
"""

from dataclasses import dataclass

import cv2
import numpy as np

from bev import (CAM_HEIGHT, MAX_DEPTH, MAX_H, MIN_H, OCCUPIED, Z_MAX,
                 lift, lift_polar, unproject)

MODES     = ("raw", "full", "grid64", "polar")
GRID      = 64        # grid64 output size
N_SECTORS = 64        # polar sectors across the field of view
CLEAR     = 65535     # polar range code for "no obstacle within Z_MAX"


@dataclass
class Payload:
    mode: str
    n_bytes: int      # what goes over the link
    data: dict        # decoded content (for the simulation, not counted)


def quantise_uint8(depth, max_depth=MAX_DEPTH):
    """Linear 8-bit depth (0..80 m, about 0.31 m per step). Same scheme as depth/kitti_depth_weekend.py."""
    return np.round(np.clip(depth, 0, max_depth) / max_depth * 255).astype(np.uint8)


def dequantise_uint8(q, max_depth=MAX_DEPTH):
    return q.astype(np.float32) / 255 * max_depth


def scale_K(K, src_shape, dst_shape):
    """Intrinsics of an image resized from src_shape (H, W) to dst_shape (H, W)."""
    sy, sx = dst_shape[0] / src_shape[0], dst_shape[1] / src_shape[1]
    K2 = K.astype(np.float64).copy()
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K2


def polar_list(depth, groups, K, fov, n=N_SECTORS, min_pts=20):
    """
    Nearest obstacle per angular sector over the whole field of view.
    Same idea as obstacle_list() in depth/kitti_depth_weekend.py, but across
    the full ~81 deg instead of a 3 m corridor. Robust 5th percentile of range.
    """
    x, y, z = unproject(depth, K)
    g = groups.ravel()
    h = CAM_HEIGHT - y
    obs = (z > 0.5) & np.isin(g, OCCUPIED) & (h > MIN_H) & (h < MAX_H)
    r = np.hypot(x[obs], z[obs])
    b = fov.bins(np.arctan2(x[obs], z[obs]), n)
    g = g[obs]

    ranges = np.full(n, CLEAR, np.uint16)
    classes = np.zeros(n, np.uint8)
    for s in range(n):
        in_s = b == s
        rs = r[in_s]
        if rs.size < min_pts:
            continue
        near = np.percentile(rs, 5)
        if near >= Z_MAX:
            continue
        ranges[s] = int(round(near * 100))
        classes[s] = np.bincount(g[in_s][rs <= near + 1.0], minlength=8).argmax()
    return ranges, classes


# ─────────────────────────────────────────────────────────────────────────────
# Node side
# ─────────────────────────────────────────────────────────────────────────────

def node_encode(mode, rgb, depth, groups, K, fov):
    """rgb (H,W,3) uint8, depth (H,W) m, groups (H,W) BEV group codes -> Payload."""
    H, W = depth.shape

    if mode == "raw":
        # The node only forwards pixels. The central unit runs the same models,
        # so the resulting BEV equals 'full'; only the byte count differs.
        return Payload(mode, rgb.nbytes, {"rgb": rgb, "depth": depth, "groups": groups})

    if mode == "full":
        d16 = depth.astype(np.float16)
        return Payload(mode, d16.nbytes + groups.nbytes, {"depth": d16, "groups": groups})

    if mode == "grid64":
        q = quantise_uint8(cv2.resize(depth, (GRID, GRID), interpolation=cv2.INTER_AREA))
        g = cv2.resize(groups, (GRID, GRID), interpolation=cv2.INTER_NEAREST)
        n_bytes = q.nbytes + GRID * GRID // 2           # groups packed 2 per byte (4 bit)
        return Payload(mode, n_bytes, {"depth_u8": q, "groups": g, "src_shape": (H, W)})

    if mode == "polar":
        ranges, classes = polar_list(depth, groups, K, fov)
        return Payload(mode, ranges.nbytes + classes.nbytes, {"ranges": ranges, "classes": classes})

    raise ValueError(f"unknown mode {mode!r}, pick one of {MODES}")


# ─────────────────────────────────────────────────────────────────────────────
# Central side
# ─────────────────────────────────────────────────────────────────────────────

def central_bev(payload, K, fov):
    """Payload -> BEV grid. K is the full-resolution calibration the central unit knows."""
    d = payload.data

    if payload.mode in ("raw", "full"):
        return lift(d["depth"].astype(np.float32), d["groups"], K, fov, n_bins=160, min_pts=3)

    if payload.mode == "grid64":
        K64 = scale_K(K, d["src_shape"], (GRID, GRID))
        return lift(dequantise_uint8(d["depth_u8"]), d["groups"], K64, fov, n_bins=GRID, min_pts=1)

    if payload.mode == "polar":
        r = d["ranges"]
        ranges_m = np.where(r == CLEAR, np.inf, r.astype(np.float32) / 100)
        return lift_polar(ranges_m, d["classes"], fov)

    raise ValueError(f"unknown mode {payload.mode!r}")
