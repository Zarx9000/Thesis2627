"""
detect_model.py -- Per-sensor detection probability of a target at a given place.

Camera (conventional or node):
    in horizontal FOV, and at least 40 % of the target inside the vertical FOV (same rule as the
    dataset emulation), then
        pixels = visible height * f / range          (visible = not occluded and inside the VFOV)
        P = logistic(pixels)                         MEASURED recall-vs-pixels curve
    Conventional cameras are evaluated at the detector input of 1280 px (as in the emulation
    baseline), not at the 1600 px sensor resolution.

LiDAR and radar (ASSUMED, simple): detected with a fixed probability if inside range and FOV and
at least 30 % of the target height is in line of sight.
    LiDAR  P = 0.90 (pedestrian and car)
    radar  P = 0.90 (car), 0.50 (pedestrian: small radar cross-section)

Cameras look horizontally (pitch 0) except nodes with a vertical FOV under 15 deg, which are
pitched so that 25 % of the FOV is above the horizon (same as the emulation tiles).
"""

import math

import numpy as np

import common as cm
from sim.raycast import visible_fraction

P_LIDAR = {"person": 0.90, "vehicle": 0.90}       # ASSUMED
P_RADAR = {"person": 0.50, "vehicle": 0.90}       # ASSUMED
CONV_DET_WIDTH = 1280                              # detector input width used for conventional cameras


def sensor_p(s, targets, target_h, group, boxes, model):
    """P(detect) of sensor s for every target point (N, 2). Returns (N,) float32.

    model = dict(node=..., conv=...): recall curves for node cameras (YOLO11n int8 at 256 px) and for
    conventional cameras (YOLO11n float32 at 1280 px)."""
    if "node" in model:
        model = model["node"] if s.node else model["conv"]
    d = targets - np.array([s.x, s.y])[None, :]
    rng = np.hypot(d[:, 0], d[:, 1])
    az = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - s.yaw + 180) % 360 - 180
    in_fov = (np.abs(az) <= s.hfov / 2) & (rng > 0.3)
    p = np.zeros(len(targets), np.float32)
    if not in_fov.any():
        return p
    idx = np.where(in_fov)[0]
    vis = visible_fraction((s.x, s.y), s.z, targets[idx], target_h, boxes)
    r = rng[idx]
    if s.kind == "camera":
        w = s.res[0] if s.node else CONV_DET_WIDTH
        f = cm.focal_px(w, s.hfov)
        vfov = math.radians(s.vfov)
        up = 0.25 * vfov if math.degrees(vfov) < 15 else vfov / 2          # share of the VFOV above the horizon
        z_top = s.z + r * math.tan(up)
        z_bot = s.z - r * math.tan(vfov - up)
        lo = np.maximum(target_h * (1 - vis), np.maximum(z_bot, 0.0))       # lowest visible point of the target
        hi = np.minimum(target_h, z_top)
        seen = np.clip(hi - lo, 0, None)
        in_frame = np.clip(np.minimum(target_h, z_top) - np.maximum(z_bot, 0.0), 0, None) / target_h
        px = seen * f / (r * np.cos(np.radians(az[idx])))                   # depth along the optical axis
        p[idx] = np.where(in_frame >= 0.4, cm.p_detect(px, model), 0.0)
    else:
        table = P_LIDAR if s.kind == "lidar" else P_RADAR
        p[idx] = np.where((r <= s.range) & (vis >= 0.3), table[group], 0.0)
    return p
