#!/usr/bin/env python3
"""
render_bev_compare.py -- side-by-side bird's-eye video of two Tier 3 runs of the same cell (e.g. REF vs NOCAM),
aligned on the scenario trigger, to SHOW what the per-sample metrics count (handoff deck, 2026-11-23).

Per arm: the bird's-eye view of render_fusion_video.py (LiDAR grey, ground truth white, CenterPoint dashed cyan,
camera-labelled clusters thin colour, Autoware's final objects thick + class name), plus a header with the time after
the trigger and a live check: is the scenario pedestrian in Autoware's final output? (a final object of any class whose
centre lies within MATCH_M of the walker's ground-truth centre; ground truth from perception_eval.jsonl at 2 Hz,
linearly interpolated per actor). The running share counts only frames with the walker 0-36 m from the ego.

    python carla_checks/render_bev_compare.py <run_a> <run_b> <out.mp4> [--pre 2] [--post 12] [--labels A B]
Runs are folders under carla_autoware/results/raw (need rec/ from demo_recorder.py and perception_eval.jsonl).
CPU only. Paths derive from this file's location.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "carla_autoware" / "results" / "raw"
sys.path.insert(0, str(HERE.parent / "carla_autoware" / "tools"))
sys.path.insert(0, str(HERE))
import render_demo as RD  # noqa: E402
import render_fusion_video as RF  # noqa: E402

MATCH_M = 1.5     # ASSUMED match radius for "pedestrian in the output" (walker 0.4 m wide, tracker box offsets)
GREEN, RED, AMBER = (90, 200, 90), (70, 70, 230), (0, 200, 255)


def trigger_time(run):
    for line in open(run / "events.jsonl"):
        e = json.loads(line)
        if e.get("type") == "episode_trigger" and e.get("actor") == "target":
            return e["sim_time"]
    raise SystemExit(f"no target trigger in {run}")


class Walkers:
    """Ground-truth walkers from perception_eval.jsonl, interpolated per actor id (CARLA coords: y right)."""

    def __init__(self, path):
        self.t, self.rows = [], []
        for line in open(path):
            r = json.loads(line)
            self.t.append(r["t"])
            self.rows.append({g[0]: g for g in r["gt"]})

    def at(self, t):
        import bisect
        i = bisect.bisect_right(self.t, t) - 1
        if i < 0 or i + 1 >= len(self.t):
            return {}
        a, b, ta, tb = self.rows[i], self.rows[i + 1], self.t[i], self.t[i + 1]
        f = (t - ta) / (tb - ta) if tb > ta else 0.0
        out = {}
        for k, g in a.items():
            h = b.get(k, g)
            out[k] = [*g[:3], g[3] + f * (h[3] - g[3]), g[4] + f * (h[4] - g[4]), *g[5:]]
        return out


class Arm:
    def __init__(self, run, label):
        self.run, self.label = run, label
        rec = run / "rec"
        self.t0 = trigger_time(run)
        self.ego = RD.Stream(rec / "ego.jsonl")
        self.obj = RD.Stream(rec / "objects.jsonl")
        self.st = {k: RD.Stream(rec / f"stage_{k}.jsonl") for k in ("lidar", "fusion")}
        self.lidar = RD.Files(rec / "lidar", "npy")
        self.gt = Walkers(run / "perception_eval.jsonl")
        self.vehicles = RD.Stream(run / "perception_eval.jsonl")
        self.n_in = self.n_found = 0

    def frame(self, dt):
        t = self.t0 + dt
        ego = self.ego.at(t, 0.3)
        img = np.full((540, 960, 3), 22, np.uint8)
        if ego is None:
            return img, t, None
        gt, ped = [], None
        pe = self.vehicles.at(t, 0.6)
        for g in (pe["gt"] if pe else []):                       # vehicles: nearest 2 Hz sample (they barely move here)
            if g[1] != "walker":
                x, y = RD.to_ego(g[3], -g[4], ego)
                gt.append((RF.GT_CLASS(g[1], g[2]), x, y, math.radians(-g[6]) - ego["yaw"], 2 * g[7], 2 * g[8]))
        for g in self.gt.at(t).values():                         # walkers: interpolated
            if g[1] == "walker":
                x, y = RD.to_ego(g[3], -g[4], ego)
                gt.append(("pedestrian", x, y, math.radians(-g[6]) - ego["yaw"], 2 * g[7], 2 * g[8]))
                if ped is None or math.hypot(x, y) < math.hypot(*ped):
                    ped = (x, y)
        stages = {}
        for k in ("lidar", "fusion"):
            r = self.st[k].at(t, 0.3)
            if r:
                stages[k] = [o if r["frame"] != "map" else [*RD.to_ego(o[0], o[1], ego), o[2] - ego["yaw"], *o[3:]]
                             for o in r["objects"]]
        fin = []
        ob = self.obj.at(t, 0.3)
        for o in (ob["objects"] if ob else []):
            x, y = RD.to_ego(o["x"], o["y"], ego)
            fin.append(dict(o, x=x, y=y, yaw=o["yaw"] - ego["yaw"]))
        img = RF.bev(t, ego, self.lidar.at(t, 0.11), gt, stages, fin)
        found = None
        if ped is not None:
            m = [o for o in fin if math.hypot(o["x"] - ped[0], o["y"] - ped[1]) < MATCH_M]
            found = RF.SHORT.get(m[0]["label"], m[0]["label"]) if m else ""
            if 0 <= math.hypot(*ped) <= 36:
                self.n_in += 1
                self.n_found += bool(m)
            S, ox, oy = 8.0, 480, 490                              # ring around the pedestrian (bev() scale)
            cv2.circle(img, (int(ox - ped[1] * S), int(oy - ped[0] * S)), 16, GREEN if m else RED, 2)
        return img, t, (found, ped)


def header(arm, dt, info, w=960, h=80):
    hd = np.full((h, w, 3), 12, np.uint8)
    RD.label(hd, arm.label, (12, 30), 0.85, (255, 255, 255), 2, bg=False)
    RD.label(hd, f"{dt:+5.1f} s after the pedestrian starts", (w - 380, 30), 0.6, (200, 200, 200), bg=False)
    if info and info[1] is not None:
        found, ped = info
        d = math.hypot(*ped)
        txt = f"pedestrian {d:4.1f} m away: " + (f"IN Autoware's output ({found})" if found else "NOT in Autoware's output")
        RD.label(hd, txt, (12, 64), 0.6, GREEN if found else RED, 2, bg=False)
    if arm.n_in:
        RD.label(hd, f"so far (0-36 m): {arm.n_found}/{arm.n_in} frames", (w - 330, 64), 0.55, AMBER, bg=False)
    return hd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a"), ap.add_argument("run_b"), ap.add_argument("out")
    ap.add_argument("--pre", type=float, default=2.0)
    ap.add_argument("--post", type=float, default=12.0)
    ap.add_argument("--labels", nargs=2, default=None)
    a = ap.parse_args()
    runs = [Path(r) if Path(r).exists() else RAW / r for r in (a.run_a, a.run_b)]
    labels = a.labels or [r.name for r in runs]
    arms = [Arm(r, lab) for r, lab in zip(runs, labels)]
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1928, 620))
    n = int(round((a.pre + a.post) * 10))
    for k in range(n):
        dt = -a.pre + k / 10
        out = np.full((620, 1928, 3), 255, np.uint8)
        for i, arm in enumerate(arms):
            img, t, info = arm.frame(dt)
            x0 = i * 968
            out[0:80, x0:x0 + 960] = header(arm, dt, info)
            out[80:620, x0:x0 + 960] = img
        vw.write(out)
    vw.release()
    for arm in arms:
        print(f"{arm.label}: pedestrian in output in {arm.n_found}/{arm.n_in} frames with it 0-36 m away")
    print(f"{n} frames -> {a.out}")


if __name__ == "__main__":
    main()
