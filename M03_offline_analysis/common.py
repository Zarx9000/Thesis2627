"""
common.py -- Shared helpers of the many-nodes study.

    cfg = load()                      sensor_configs.yaml + constants.yaml
    C("node_infer_ms_256")            value of a constant
    tag("node_infer_ms_256")          "23.84 ms (SOURCED [2])" for figure and table text
    sensors = expand(cfg, "nodes_24") list of Sensor (ring / fan generators resolved to poses)

Geometry convention (nuScenes ego frame): x forward, y left, z up, yaw in degrees, 0 = forward.
"""

import math
import os
import sys
from dataclasses import dataclass

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "sensor_configs.yaml")
CONSTANTS = os.path.join(ROOT, "configs", "constants.yaml")

# Earlier work, imported by path and never copied or edited
SST = os.path.join(REPO, "M01_cv_kitti_playground", "smart_sensor_thesis")
NUSC_SIM = os.path.join(REPO, "M02_autoware_nuscenes_replay", "ros2_ws", "src", "nusc_perception_sim", "nusc_perception_sim")
NUSC_ROOT = os.path.join(REPO, "M02_autoware_nuscenes_replay", "data", "nuscenes")

_const = None


def _constants():
    global _const
    if _const is None:
        with open(CONSTANTS, encoding="utf-8") as f:
            _const = yaml.safe_load(f)
    return _const


def C(name, which="value"):
    """Value of a constant. which = 'value' | 'low' | 'high' (low/high fall back to value)."""
    c = _constants()["constants"][name]
    return float(c.get(which, c["value"]))


def label(name):
    """'MEASURED', 'SOURCED [n]' or 'ASSUMED' for a constant."""
    c = _constants()["constants"][name]
    return f"SOURCED [{c['ref']}]" if c["label"] == "SOURCED" else c["label"]


def tag(name, fmt="g"):
    c = _constants()["constants"][name]
    return f"{format(c['value'], fmt)} {c.get('unit', '')} ({label(name)})".replace("  ", " ")


def references():
    return _constants()["references"]


@dataclass
class Sensor:
    name: str
    type: str
    kind: str            # camera | lidar | radar
    x: float
    y: float
    z: float
    yaw: float           # deg
    hfov: float          # deg
    res: tuple           # (W, H) pixels the detector sees; None for lidar / radar
    fps: float
    bytes: float         # bytes per frame sent to the central unit
    cost: float
    power: float
    link: str            # highspeed | t1s | can
    fit: float
    range: float         # m, for lidar / radar (inf for cameras: limited by pixels instead)
    node: bool

    @property
    def focal_px(self):
        return focal_px(self.res[0], self.hfov)

    @property
    def vfov(self):
        return 2 * math.degrees(math.atan(self.res[1] / 2 / self.focal_px))


def focal_px(width_px, hfov_deg):
    """Pinhole focal length in pixels: f = (W / 2) / tan(HFOV / 2)."""
    return width_px / 2 / math.tan(math.radians(hfov_deg) / 2)


def px_on_target(size_m, dist_m, f_px):
    """Pixels covered by an object of size_m at distance dist_m: size * f / Z."""
    return size_m * f_px / np.asarray(dist_m, float)


def _resolve(v):
    return C(v[1:]) if isinstance(v, str) and v.startswith("@") else v


def outline_point(yaw_deg):
    """Point on the vehicle body outline (a rectangle) seen from the body centre in direction yaw."""
    x0, x1, hw = C("body_x_min"), C("body_x_max"), C("body_half_width")
    cx, hl = (x0 + x1) / 2, (x1 - x0) / 2
    dx, dy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    t = min(hl / abs(dx) if abs(dx) > 1e-9 else 1e9, hw / abs(dy) if abs(dy) > 1e-9 else 1e9)
    return cx + t * dx, t * dy


GENERATED = os.path.join(ROOT, "configs", "generated_layouts.yaml")


def load(path=None):
    """sensor_configs.yaml, plus the layouts written by analytic/r1_requirement_layout.py if they exist."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path in (None, DEFAULT_CONFIG) and os.path.exists(GENERATED):
        with open(GENERATED, encoding="utf-8") as f:
            gen = yaml.safe_load(f) or {}
        for name, t in gen.get("sensor_types", {}).items():
            cfg["sensor_types"][name] = {**cfg["sensor_types"]["node_60"], **t}
        cfg["configurations"].update(gen.get("configurations", {}))
    return cfg


def expand(cfg, config_name):
    """All sensors of one configuration, with generators resolved."""
    out = []
    for entry in cfg["configurations"][config_name]["sensors"]:
        t = {k: _resolve(v) for k, v in cfg["sensor_types"][entry["type"]].items()}
        poses = []
        if "pose" in entry:
            poses.append((entry["name"], *entry["pose"]))
        elif "ring" in entry:
            r = entry["ring"]
            for i in range(r["count"]):
                yaw = (r.get("yaw0", 0) + 360.0 * i / r["count"] + 180) % 360 - 180
                x, y = outline_point(yaw)
                poses.append((f"{entry['name']}_{i:02d}", x, y, r["z"], yaw))
        elif "arc" in entry:
            r = entry["arc"]
            step = (r["yaw_to"] - r["yaw_from"]) / r["count"]
            for i in range(r["count"]):
                yaw = (r["yaw_from"] + step * (i + 0.5) + 180) % 360 - 180
                x, y = outline_point(yaw)
                poses.append((f"{entry['name']}_{i:02d}", x, y, r["z"], yaw))
        elif "fan" in entry:
            f = entry["fan"]
            n, step = f["count"], f["span"] / f["count"]
            for i in range(n):
                yaw = -f["span"] / 2 + step * (i + 0.5)
                y = (i - (n - 1) / 2) * (2 * C("body_half_width") * 0.8 / max(n - 1, 1))   # spread across the windscreen
                poses.append((f"{entry['name']}_{i:02d}", f["x"], y, f["z"], yaw))
        for name, x, y, z, yaw in poses:
            out.append(Sensor(name=name, type=entry["type"], kind=t["kind"], x=x, y=y, z=z, yaw=yaw,
                              hfov=float(t["hfov"]), res=tuple(t["res"]) if "res" in t else None,
                              fps=float(t["fps"]), bytes=float(t["bytes"]), cost=float(t["cost"]),
                              power=float(t["power"]), link=t["link"], fit=float(t["fit"]),
                              range=float(t.get("range", math.inf)), node=bool(t.get("node", False))))
    return out


def config_names(cfg):
    return list(cfg["configurations"])


def out_dir(name):
    d = os.path.join(ROOT, "results", name)
    os.makedirs(d, exist_ok=True)
    return d


def savefig(fig, name):
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    path = os.path.join(ROOT, "figures", name)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return path


def args_config(description):
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    return p


def detect_model(group="person", source=None, node=True):
    """Recall curve P(detect | box height in network pixels) fitted in the emulation phase.

    Returns dict(a, b, pmax, h50, h90, source). P = pmax / (1 + exp(-(a + b * ln h))).
    source: 'nuscenes' or 'kitti'; None = nuScenes if it exists (real labels, both classes), else KITTI.
    node=True: YOLO11n int8 on 256 px tiles (node-realistic). node=False: YOLO11n float32 at 1280 px
    (the conventional reference); falls back to the node curve if the file has no such entry.
    """
    import json
    for src in ([source] if source else ["nuscenes", "kitti"]):
        path = os.path.join(ROOT, "results", "calibration", f"detect_model_{src}.json")
        if os.path.exists(path):
            with open(path) as f:
                m = json.load(f)
            if not node and group in m.get("conv", {}):
                return {**m["conv"][group], "source": src}
            if group in m:
                return {**m[group], "source": src}
    sys.exit("No detection model found: run emulation/kitti_recall_vs_pixels.py first.")


def p_detect(h_px, model, ceiling=False):
    """Recall-vs-pixels curve. ceiling=False gives the curve normalised to 1 at many pixels (used by the
    analytic models and the simulator); ceiling=True multiplies by the measured plateau pmax."""
    h = np.maximum(np.asarray(h_px, float), 1e-6)
    p = 1 / (1 + np.exp(-(model["a"] + model["b"] * np.log(h))))
    return p * model.get("pmax", 1.0) if ceiling else p


def fit_logistic(h_px, hit):
    """Maximum-likelihood fit of P = pmax * sigmoid(a + b ln h).

    pmax is the plateau that recall reaches with ample pixels (below 1 on real data: occlusion, night,
    label noise). h50 and h90 are the heights at 50 % and 90 % OF THE PLATEAU, i.e. where the detector
    stops being limited by pixels. Returns dict(a, b, pmax, h50, h90, n).
    """
    from scipy.optimize import minimize
    x, y = np.log(np.maximum(np.asarray(h_px, float), 1e-6)), np.asarray(hit, float)

    def nll(p):
        pmax = 1 / (1 + np.exp(-p[2]))
        q = pmax / (1 + np.exp(-np.clip(p[0] + p[1] * x, -30, 30)))
        return -np.sum(y * np.log(q + 1e-12) + (1 - y) * np.log(1 - q + 1e-12))

    best = None
    for start in ([-5.0, 1.5, 2.0], [-8.0, 3.0, 0.5], [-3.0, 1.0, 0.0]):
        r = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 8000})
        if best is None or r.fun < best.fun:
            best = r
    a, b = float(best.x[0]), float(best.x[1])
    pmax = float(1 / (1 + np.exp(-best.x[2])))
    inv = lambda p: float(np.exp((math.log(p / (1 - p)) - a) / b)) if b > 0 else float("nan")   # noqa: E731
    return {"a": a, "b": b, "pmax": pmax, "h50": inv(0.5), "h90": inv(0.9), "n": int(len(y))}


def optics(cfg):
    """Camera optics compared in the analytic models: list of dict(key, label, f, hfov, w, h, node)."""
    out = [dict(key="conv_sensor", label="conventional camera, sensor 1600 px (64.6 deg)", f=focal_px(1600, 64.6),
                hfov=64.6, w=1600, h=900, node=False),
           dict(key="conv_det1280", label="conventional camera, detector input 1280 px", f=focal_px(1280, 64.6),
                hfov=64.6, w=1280, h=720, node=False)]
    for name, t in cfg["sensor_types"].items():
        if t.get("node"):
            w, h = t["res"]
            if name.startswith("lens_"):
                continue                                      # generated layout lenses are not part of the comparison set
            out.append(dict(key=name, label=f"node {t['hfov']:g} deg, {w}x{h}", f=focal_px(w, t["hfov"]),
                            hfov=float(t["hfov"]), w=w, h=h, node=True))
    return out


def stopping_distance(v_ms, latency_s=None, decel=None):
    """Distance covered from first detection to standstill: v * t_latency + v^2 / (2 a)."""
    t = C("system_latency_s") if latency_s is None else latency_s
    a = C("decel_ms2") if decel is None else decel
    return v_ms * t + v_ms ** 2 / (2 * a)
