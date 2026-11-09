#!/usr/bin/env python3
"""
h6_occlusion.py -- Hypothesis 6: occlusion handling from viewpoint diversity.

Two deterministic scenes, both pure geometry (line of sight against a box):

A. Top view: a pedestrian steps out from behind a parked van on the right. The ego car drives
   straight past. For each sensor position the script finds how far the pedestrian must have
   walked out of the van's shadow before the sensor has a line of sight, as a function of the
   remaining distance to the pedestrian. Earlier sight = more reaction time (walking 1.4 m/s).

B. Side view: a pedestrian (or a 1.1 m child) stands directly behind a parked car of height
   1.45 m. Which fraction of the body is visible over the car roof from a roof camera at 1.5 m
   and from a bumper node at 0.6 m?

All scene dimensions are ASSUMED and listed in SCENE below.

    python many_nodes_study/analytic/h6_occlusion.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

SCENE = dict(van_near_side_y=-2.2,      # m: van side facing the ego lane (ego centre line at y = 0), ASSUMED
             van_width=2.0, van_length=5.5,
             ped_ahead_of_van=0.7,      # m: pedestrian path is this far beyond the van's front... see below
             walk_speed=1.4,            # m/s
             occluder_height=1.45, occluder_depth=1.8, gap_behind=0.5, child_height=1.1)

# Sensor positions (x forward from rear axle, y left) compared in scene A
VIEWPOINTS = {"roof camera, centre (CAM_FRONT)": (1.70, 0.0),
              "bumper node, centre": (3.42, 0.0),
              "bumper node, right corner": (3.42, -0.87),
              "bumper node, left corner": (3.42, 0.87),
              "mirror node, right": (2.0, -1.0),
              "mirror node, left": (2.0, 1.0)}


def segment_hits_box(p, q, box):
    """Does the segment p -> q cross the axis-aligned box (x0, x1, y0, y1)? (slab test)"""
    x0, x1, y0, y1 = box
    t0, t1 = 0.0, 1.0
    for a, b, lo, hi in ((p[0], q[0], x0, x1), (p[1], q[1], y0, y1)):
        d = b - a
        if abs(d) < 1e-12:
            if a < lo or a > hi:
                return False
        else:
            ta, tb = (lo - a) / d, (hi - a) / d
            t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
            if t0 > t1:
                return False
    return True


def first_visible_y(sensor_xy, dist_to_ped):
    """Lateral position at which the pedestrian becomes visible while walking from the kerb towards the lane.

    The pedestrian walks along the line x = ped_x (world), from behind the van (y very negative) towards
    y = 0. The van's far end (seen from the ego) is at ped_x - ped_ahead_of_van, i.e. the pedestrian
    crosses just beyond the van. Ego reference point (rear axle) is dist_to_ped + 3.42 m before ped_x,
    so dist_to_ped is the gap between the front bumper and the pedestrian's path.
    """
    sc = SCENE
    ped_x = 0.0
    ego_x = ped_x - dist_to_ped - 3.42
    van = (ped_x - sc["ped_ahead_of_van"] - sc["van_length"], ped_x - sc["ped_ahead_of_van"],
           sc["van_near_side_y"] - sc["van_width"], sc["van_near_side_y"])
    s = (ego_x + sensor_xy[0], sensor_xy[1])
    for y in np.arange(sc["van_near_side_y"] - sc["van_width"], 0.01, 0.01):
        if not segment_hits_box(s, (ped_x, y), van):
            return y
    return 0.0


def visible_fraction_over(sensor_h, sensor_dist, target_h):
    """Side view: fraction of a target of height target_h visible over a box occluder.

    The occluder (height H, depth D) has its near face at sensor_dist; the target stands gap_behind
    beyond its far face. The sight line grazing the far top edge decides (for a sensor below H) or the
    near top edge (never limiting for a sensor above H looking down past the far edge).
    """
    sc = SCENE
    H, D = sc["occluder_height"], sc["occluder_depth"]
    xt = sensor_dist + D + sc["gap_behind"]
    lows = []
    for xe in (sensor_dist, sensor_dist + D):                 # both top edges
        lows.append(sensor_h + (H - sensor_h) * xt / xe)      # height of the grazing ray at the target
    hidden_up_to = max(lows)
    return float(np.clip((target_h - hidden_up_to) / target_h, 0, 1))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm.load(cm.args_config(__doc__).parse_args().config)
    sc = SCENE
    print("Scene A (ASSUMED geometry): van side %.1f m right of the ego centre line, pedestrian crosses %.1f m beyond the van"
          % (-sc["van_near_side_y"], sc["ped_ahead_of_van"]))
    dists = [5, 10, 15, 20, 30, 40]
    rows = []
    for name, xy in VIEWPOINTS.items():
        r = {"viewpoint": name}
        for d in dists:
            y = first_visible_y(xy, d)
            r[f"first_seen_y_at_{d}m"] = y
        rows.append(r)
    A = pd.DataFrame(rows).set_index("viewpoint")
    ref = A.loc["roof camera, centre (CAM_FRONT)"]
    gain = (A - ref) * -1 / sc["walk_speed"]                  # more negative y = seen earlier
    A.round(2).to_csv(os.path.join(cm.out_dir("analytic"), "h6_occlusion_topview.csv"))
    pd.set_option("display.width", 250)
    print("Lateral position (m, 0 = ego centre line, van side at %.1f) where the pedestrian is first seen:" % sc["van_near_side_y"])
    print(A.round(2).to_string())
    print("\nTime gained vs the roof centre camera (s, positive = seen earlier, walking %.1f m/s):" % sc["walk_speed"])
    print(gain.round(2).rename(columns=lambda c: c.replace("first_seen_y_at_", "at ")).to_string())

    print("\nScene B (ASSUMED geometry): target 0.5 m behind a parked car, height %.2f m, depth %.1f m" % (sc["occluder_height"], sc["occluder_depth"]))
    rowsB = []
    for sensor, h in (("roof camera at 1.5 m", 1.5), ("bumper node at 0.6 m", 0.6), ("roof LiDAR at 1.84 m", 1.84)):
        for target, th in (("adult 1.75 m", cm.C("ped_height_m")), ("child 1.1 m", sc["child_height"])):
            r = dict(sensor=sensor, target=target)
            for d in (5, 10, 20, 40):
                r[f"visible_frac_at_{d}m"] = visible_fraction_over(h, d, th)
            rowsB.append(r)
    B = pd.DataFrame(rowsB)
    B.round(3).to_csv(os.path.join(cm.out_dir("analytic"), "h6_occlusion_sideview.csv"), index=False)
    print(B.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    dd = np.arange(3, 45, 1.0)
    for name, xy in VIEWPOINTS.items():
        ax.plot(dd, [first_visible_y(xy, d) for d in dd], label=name, ls="--" if "roof" in name else "-",
                color="k" if "roof" in name else None)
    ax.axhline(sc["van_near_side_y"], color="gray", lw=0.8)
    ax.text(30, sc["van_near_side_y"] - 0.12, "van side (edge of the shadow for a far viewer)", fontsize=7, color="gray")
    ax.set(xlabel="distance from front bumper to the pedestrian's path (m)",
           ylabel="lateral position where the pedestrian is first seen (m)",
           title="Pedestrian stepping out behind a parked van: who sees it first?\n(lower = earlier)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    print("Saved", cm.savefig(fig, "h6_occlusion.png"))


if __name__ == "__main__":
    main()
