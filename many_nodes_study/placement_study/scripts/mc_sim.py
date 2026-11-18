#!/usr/bin/env python3
"""
mc_sim.py -- Monte Carlo street scenes for the placement-study layouts, always against the baseline (Step 3).

Reuses the parent study's simulator pieces unchanged (imported, not copied):
    sim/scene.py        random urban scenes (parked cars and vans along both kerbs, traffic) and the 1 m grid
    sim/raycast.py      line of sight past the box occluders (visible fraction of the target height)
    sim/detect_model.py LiDAR / radar model (sensor_p) and, for the self-check, the camera model
    common.p_detect     MEASURED recall-vs-pixels curves (node: YOLO11n int8 at 256 px; conventional: 1280 px)
    sim/run_mc.py       fusion as independent looks (p_any) and the failure cases

Camera model here = the parent camera model with three additions that the node layouts need:
    pitch per node (parent: horizontal, or 25 % above the horizon for VFOV < 15 deg),
    the crop's catalogue VFOV and focal length instead of the pinhole value from (W, H, HFOV),
    line of sight past the own CARLA Prius body (mesh ray cast on the GPU, window glass transparent).
Self-check before any new result: with pitch 0, the pinhole VFOV and no own-body test, the camera model must
reproduce sim.detect_model.sensor_p exactly, and the parent configuration nuscenes_rig must give the parent's
results/sim/summary_urban.csv values.

Every layout is run on the same scenes (same seed) as REF_nuscenes; differences vs REF are reported with a
paired bootstrap 95 % interval over scenes. Two sensor sets per layout: cameras + the nuScenes LiDAR and 5 radars
(identical for every layout), and cameras only.

    python many_nodes_study/placement_study/scripts/mc_sim.py [--scenes 40] [--seed 1]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import common as cm                                           # noqa: E402
from sim import scene as sc                                   # noqa: E402
from sim.raycast import visible_fraction                      # noqa: E402
from sim.detect_model import sensor_p                         # noqa: E402
from sim.run_mc import p_any, NEAR_M, DIRT_FACTOR, DIRT_BELOW_Z  # noqa: E402
import placement as P                                         # noqa: E402
import proposals as Q                                         # noqa: E402

LAYOUTS = ["REF_nuscenes", "C90_mixed_native_sides", "C_mixed", "Cb_mixed_multicrop"]
XC = 1.38                                                     # body centre used by the parent statistics


class Cam:
    """Camera / node for the extended model."""
    def __init__(self, name, x, y, z, yaw, pitch, hfov, vfov, f, node, pod, fps):
        self.name, self.x, self.y, self.z, self.yaw, self.pitch = name, x, y, z, yaw, pitch
        self.hfov, self.vfov, self.f, self.node, self.pod, self.fps = hfov, vfov, f, node, pod, fps
        self.kind = "camera"


def cam_p(s, targets, target_h, boxes, model, body_clear=None):
    """Extended parent camera model (see module docstring). body_clear: (N,) bool line of sight past the own car."""
    d = targets - np.array([s.x, s.y])[None, :]
    rng = np.hypot(d[:, 0], d[:, 1])
    az = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - s.yaw + 180) % 360 - 180
    in_fov = (np.abs(az) <= s.hfov / 2) & (rng > 0.3)
    if body_clear is not None:
        in_fov &= body_clear
    p = np.zeros(len(targets), np.float32)
    if not in_fov.any():
        return p
    idx = np.where(in_fov)[0]
    vis = visible_fraction((s.x, s.y), s.z, targets[idx], target_h, boxes)
    r = rng[idx]
    lo_a, hi_a = math.radians(s.pitch - s.vfov / 2), math.radians(s.pitch + s.vfov / 2)
    z_top = s.z + r * math.tan(hi_a)
    z_bot = s.z + r * math.tan(lo_a)
    lo = np.maximum(target_h * (1 - vis), np.maximum(z_bot, 0.0))
    hi = np.minimum(target_h, z_top)
    seen = np.clip(hi - lo, 0, None)
    in_frame = np.clip(np.minimum(target_h, z_top) - np.maximum(z_bot, 0.0), 0, None) / target_h
    px = seen * s.f / (r * np.cos(np.radians(az[idx])))
    p[idx] = np.where(in_frame >= 0.4, cm.p_detect(px, model), 0.0)
    return p


def cams_from_pods(pods):
    out = []
    for pod in pods:
        for n in pod.nodes:
            t = n.tier
            conv = t.mode == "conv1280"
            f = t.f_net if not (t.mode == "full") else t.net_w / math.radians(t.hfov)
            out.append(Cam(n.name, n.pos[0], n.pos[1], n.pos[2], n.yaw, n.pitch, t.hfov, t.vfov, f, not conv, pod.name, n.fps))
    return out


def body_clear_mask(car, cams, cells, H):
    """Line of sight from each camera past the own body to the mid-height of a target in each cell (GPU ray cast)."""
    out = {}
    for c in cams:
        tgt = np.column_stack([cells, np.full(len(cells), H / 2)])
        o = np.array([c.x, c.y, c.z])
        dirs = tgt - o
        dist, _ = car.first_hit(np.repeat(o[None], len(cells), 0), dirs, skip_glass=True)
        out[c.name] = np.isnan(dist) | (dist > np.linalg.norm(dirs, axis=1) - 0.05)
    return out


def self_check(cfg, models, heights, cells, scenes):
    """Extended model == parent sensor_p for the parent nuScenes cameras (pitch 0, pinhole VFOV, no body test)."""
    S = [s for s in cm.expand(cfg, "nuscenes_rig") if s.kind == "camera"]
    worst = 0.0
    for s in S:
        f = cm.focal_px(1280, s.hfov)
        vf = math.degrees(2 * math.atan(720 / 2 / f))
        c = Cam(s.name, s.x, s.y, s.z, s.yaw, 0.0, s.hfov, vf, f, False, "", 12)
        for g in ("person", "vehicle"):
            a = sensor_p(s, cells, heights[g], g, scenes[0], models[g])
            b = cam_p(c, cells, heights[g], scenes[0], models[g]["conv"])
            worst = max(worst, float(np.abs(a - b).max()))
    return worst


def run_layout(name, cams, extras, cells, scenes, models, heights, clear, near, lane):
    """Per scene metrics for one sensor set. Returns dict of per-scene arrays and free-field values."""
    res = {}
    for g in ("person", "vehicle"):
        mdl = models[g]
        empty = np.zeros((0, 5))
        P0 = np.stack([cam_p(c, cells, heights[g], empty, mdl["node"] if c.node else mdl["conv"], clear[g][c.name]) for c in cams] +
                      [sensor_p(s, cells, heights[g], g, empty, mdl) for s in extras])
        free = p_any(P0)
        centre = (np.abs(cells[:, 1]) <= 0.5) & (cells[:, 0] > 4)
        xr = cells[centre, 0]
        ok = free[centre] >= 0.9
        res[f"{g}_forward_range_p90_m"] = float(xr[ok].max() - 3.42) if ok.any() else 0.0
        frac, meanp, lanep = [], [], []
        fails = {"k=1": [], "k=2": [], "worst single": [], "worst pod": [], "dirt below 1 m": []}
        rng = np.random.default_rng(7)
        pods = sorted({c.pod for c in cams})
        for boxes in scenes:
            valid = ~sc.inside_any(cells, boxes)
            Pm = np.stack([cam_p(c, cells, heights[g], boxes, mdl["node"] if c.node else mdl["conv"], clear[g][c.name]) for c in cams] +
                          [sensor_p(s, cells, heights[g], g, boxes, mdl) for s in extras])
            pa = p_any(Pm)
            m = near & valid
            frac.append(float((pa[m] >= 0.9).mean()))
            meanp.append(float(pa[m].mean()))
            lm = lane & valid & (cells[:, 0] < 63.4)
            lanep.append(float(pa[lm].mean()))
            if g == "person":
                n = len(Pm)
                for k in (1, 2):
                    vals = []
                    for _ in range(6):
                        alive = np.ones(n, bool)
                        alive[rng.choice(len(cams), min(k, len(cams)), replace=False)] = False   # cameras fail, LiDAR / radar stay
                        vals.append((p_any(Pm, alive)[m] >= 0.9).mean())
                    fails[f"k={k}"].append(float(np.mean(vals)))
                fails["worst single"].append(float(min((p_any(Pm, np.arange(n) != i)[m] >= 0.9).mean() for i in range(len(cams)))))
                wp = 1.0
                for pod in pods:
                    alive = np.array([c.pod != pod for c in cams] + [True] * len(extras))
                    wp = min(wp, (p_any(Pm, alive)[m] >= 0.9).mean())
                fails["worst pod"].append(float(wp))
                scale = np.array([DIRT_FACTOR if c.z < DIRT_BELOW_Z else 1.0 for c in cams] +
                                 [DIRT_FACTOR if s.z < DIRT_BELOW_Z else 1.0 for s in extras])
                fails["dirt below 1 m"].append(float((p_any(Pm, scale=scale)[m] >= 0.9).mean()))
        res[f"{g}_near_frac_p90"] = np.array(frac)
        res[f"{g}_near_mean_p"] = np.array(meanp)
        res[f"{g}_lane_mean_p_0_60m"] = np.array(lanep)
        if g == "person":
            for k, v in fails.items():
                res[f"person_near_frac_p90 | {k}"] = np.array(v)
    return res


def boot(d, n=2000, seed=0):
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    cfg = cm.load()
    models = {g: {"node": cm.detect_model(g, "nuscenes", node=True), "conv": cm.detect_model(g, "nuscenes", node=False)}
              for g in ("person", "vehicle")}
    heights = {"person": cm.C("ped_height_m"), "vehicle": cm.C("car_height_m")}
    xs, ys, cells = sc.grid()
    near = np.hypot(cells[:, 0] - XC, cells[:, 1]) <= NEAR_M
    lane = (np.abs(cells[:, 1]) < 1.75) & (cells[:, 0] > 4)
    rng = np.random.default_rng(a.seed)
    scenes = [sc.make_scene(rng, "urban") for _ in range(a.scenes)]

    dev = self_check(cfg, models, heights, cells, scenes)
    print(f"self-check: extended camera model vs parent sensor_p, max |difference| = {dev:.2e}")
    if dev > 1e-5:
        sys.exit("self-check failed: the camera model does not reproduce the parent simulator")

    # reproduce the parent nuscenes_rig row (same scenes as the parent: seed 1, 40 scenes, urban)
    extras_all = cm.expand(cfg, "nuscenes_rig")
    lidar_radar = [s for s in extras_all if s.kind != "camera"]
    if a.scenes == 40 and a.seed == 1:
        par = pd.read_csv(os.path.join(cm.ROOT, "results", "sim", "summary_urban.csv")).set_index(["config", "target"])
        cams_par = []
        for s in extras_all:
            if s.kind == "camera":
                f = cm.focal_px(1280, s.hfov)
                cams_par.append(Cam(s.name, s.x, s.y, s.z, s.yaw, 0.0, s.hfov, math.degrees(2 * math.atan(360 / f)), f, False, s.name, 12))
        no_body = {g: {c.name: None for c in cams_par} for g in heights}
        r = run_layout("parent", cams_par, lidar_radar, cells, scenes, models, heights, no_body, near, lane)
        for g in ("person", "vehicle"):
            mine, theirs = r[f"{g}_near_mean_p"].mean(), par.loc[("nuscenes_rig", g), "near_occl_mean_p"]
            print(f"reproduce parent nuscenes_rig {g}: near mean P {mine:.3f} vs parent {theirs:.3f}; forward range p90 "
                  f"{r[f'{g}_forward_range_p90_m']:.2f} vs {par.loc[('nuscenes_rig', g), 'forward_range_p90_m']:.2f}")
            if abs(mine - theirs) > 0.002:
                sys.exit("could not reproduce the parent simulator's nuscenes_rig result")
    print(f"checks done ({time.time() - t0:.0f} s)")

    car = P.Car()
    props = Q.all_proposals(car)
    rows, per_scene = [], {}
    for name in LAYOUTS:
        cams = cams_from_pods(props[name])
        clear = {g: body_clear_mask(car, cams, cells, heights[g]) for g in heights}
        for set_name, extras in (("cameras + LiDAR + radar", lidar_radar), ("cameras only", [])):
            t1 = time.time()
            r = run_layout(name, cams, extras, cells, scenes, models, heights, clear, near, lane)
            per_scene[(name, set_name)] = r
            print(f"{name} [{set_name}]: {time.time() - t1:.0f} s")
    for (name, set_name), r in per_scene.items():
        ref = per_scene[("REF_nuscenes", set_name)]
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                d = v - ref[k]
                lo, hi = boot(d) if name != "REF_nuscenes" else (0.0, 0.0)
                rows.append(dict(layout=name, sensors=set_name, metric=k, value=float(v.mean()), ref=float(ref[k].mean()),
                                 diff_vs_ref=float(d.mean()), ci95_lo=lo, ci95_hi=hi))
            else:
                rows.append(dict(layout=name, sensors=set_name, metric=k, value=v, ref=ref[k], diff_vs_ref=v - ref[k], ci95_lo=np.nan, ci95_hi=np.nan))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(pp.out("mc_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    for set_name in ("cameras + LiDAR + radar", "cameras only"):
        print(f"\n=== {set_name} ({a.scenes} urban scenes, seed {a.seed}; difference vs REF with paired bootstrap 95 % CI)")
        t = df[df.sensors == set_name].copy()
        t["cell"] = t.apply(lambda x: f"{x.value:.3f}" if x.layout == "REF_nuscenes" else
                            f"{x.value:.3f} ({x.diff_vs_ref:+.3f}" + (f" [{x.ci95_lo:+.3f}, {x.ci95_hi:+.3f}])" if not np.isnan(x.ci95_lo) else ")"), axis=1)
        print(t.pivot(index="metric", columns="layout", values="cell")[LAYOUTS].to_string())
    print(f"\ntotal {time.time() - t0:.0f} s; GPU peak memory {__import__('torch').cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
