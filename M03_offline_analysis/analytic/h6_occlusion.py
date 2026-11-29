#!/usr/bin/env python3
"""
h6_occlusion.py -- Hypothesis 6: occlusion handling from viewpoint diversity.

Case studied: a pedestrian emerges between parked cars and walks into the path of the ego car,
timed so that he reaches the ego car's right front corner exactly when the car arrives
(the worst case: a collision course). Pure geometry, line of sight against boxes (top view).

For every sensor position on the car the script finds the first moment with a line of sight to
the pedestrian's body centre and reports it as

    distance left to the pedestrian's path at first sight (m)     = speed * time to impact
    gain over the roof-centre camera (m of travel, and s)
    impact speed if the car brakes after the system latency       (0 = stops in time)

A second table (side view) shows which fraction of a pedestrian standing behind a parked car is
visible over its roof from roof height and from bumper height.

All scene dimensions are ASSUMED and listed in SCENE. Latency and deceleration: constants.yaml.

    python M03_offline_analysis/analytic/h6_occlusion.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

SCENE = dict(parked_near_side_y=-2.2,   # m: side of the parked row facing the ego lane (ego centre line y = 0)
             van=(5.5, 2.0),            # length, width of the vehicle the pedestrian is hidden behind
             car=(4.5, 1.9),            # the next parked car, beyond the gap
             gap=1.4,                   # m: gap between the two parked vehicles; the pedestrian walks in its middle
             walk_speed=1.4,            # m/s
             impact_y=-0.87,            # the pedestrian meets the car's right front corner
             occluder_height=1.45, occluder_depth=1.8, gap_behind=0.5, child_height=1.1)

# Sensor positions (x forward from the rear axle, y left)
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


def boxes():
    """The parked row before the gap and the car after it; the pedestrian's path is the line x = 0.

    Before the gap the row is modelled as closed (bumper-to-bumper parking, 80 m long): otherwise a far
    viewer sees the pedestrian on the pavement through the spaces between cars, which hides the effect studied."""
    sc = SCENE
    y1 = sc["parked_near_side_y"]
    van = (-sc["gap"] / 2 - 80.0, -sc["gap"] / 2, y1 - sc["van"][1], y1)
    car = (sc["gap"] / 2, sc["gap"] / 2 + sc["car"][0], y1 - sc["car"][1], y1)
    return [van, car]


def first_sight(sensor_xy, v):
    """(time to impact, bumper distance to the pedestrian's path) at the first line of sight, at ego speed v (m/s)."""
    sc, bx = SCENE, boxes()
    for t in np.arange(4.0, -0.001, -0.005):                  # time before impact, searched from early to late
        ped = (0.0, sc["impact_y"] - sc["walk_speed"] * t)
        bumper_x = -v * t                                     # front bumper position; rear axle is 3.42 m behind
        s = (bumper_x - 3.42 + sensor_xy[0], sensor_xy[1])
        if not any(segment_hits_box(s, ped, b) for b in bx):
            return t, v * t
    return 0.0, 0.0


def impact_speed(v, dist, lat=None, a=None):
    """Speed at the pedestrian's path when braking starts lat seconds after first sight (m/s)."""
    lat = cm.C("system_latency_s") if lat is None else lat
    a = cm.C("decel_ms2") if a is None else a
    brake = dist - v * lat
    return v if brake <= 0 else math.sqrt(max(v * v - 2 * a * brake, 0.0))


def visible_fraction_over(sensor_h, sensor_dist, target_h):
    """Side view: fraction of a target visible over a box occluder (see sim/raycast.py for the same rule)."""
    sc = SCENE
    H, D = sc["occluder_height"], sc["occluder_depth"]
    xt = sensor_dist + D + sc["gap_behind"]
    hidden = max(sensor_h + (H - sensor_h) * xt / xe for xe in (sensor_dist, sensor_dist + D))
    return float(np.clip((target_h - hidden) / target_h, 0, 1))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm.load(cm.args_config(__doc__).parse_args().config)
    sc = SCENE
    print(f"Scene (ASSUMED): parked row {-sc['parked_near_side_y']:.1f} m right of the ego centre line, gap {sc['gap']:.1f} m, "
          f"pedestrian {sc['walk_speed']:.1f} m/s on a collision course; latency {cm.tag('system_latency_s')}, braking {cm.tag('decel_ms2')}")
    rows = []
    for kmh in (30, 50):
        v = kmh / 3.6
        t_ref, d_ref = first_sight(VIEWPOINTS["roof camera, centre (CAM_FRONT)"], v)
        for name, xy in VIEWPOINTS.items():
            t, d = first_sight(xy, v)
            rows.append(dict(speed_kmh=kmh, viewpoint=name, first_sight_time_to_impact_s=t, first_sight_distance_m=d,
                             gain_vs_roof_m=d - d_ref, gain_vs_roof_s=t - t_ref,
                             impact_speed_kmh=3.6 * impact_speed(v, d),
                             impact_speed_kmh_fast_system=3.6 * impact_speed(v, d, cm.C("system_latency_s", "low"), cm.C("decel_ms2", "high"))))
        # the best any viewpoint on this car could do: the whole car as one sensor
        best = max(r["first_sight_distance_m"] for r in rows if r["speed_kmh"] == kmh)
        print(f"  {kmh} km/h: stopping distance {cm.stopping_distance(v):.1f} m; first sight at {d_ref:.1f} m (roof camera), "
              f"at best {best:.1f} m (any viewpoint on the car)")
    A = pd.DataFrame(rows)
    A.round(2).to_csv(os.path.join(cm.out_dir("analytic"), "h6_occlusion_emerging_pedestrian.csv"), index=False)
    pd.set_option("display.width", 250)
    print(A.round(2).to_string(index=False))

    print(f"\nSide view (ASSUMED): target {sc['gap_behind']} m behind a parked car, height {sc['occluder_height']} m, depth {sc['occluder_depth']} m")
    rowsB = []
    for sensor, h in (("roof camera at 1.5 m", 1.5), ("bumper node at 0.6 m", 0.6), ("roof LiDAR at 1.84 m", 1.84)):
        for target, th in (("adult 1.75 m", cm.C("ped_height_m")), ("child 1.1 m", sc["child_height"])):
            rowsB.append(dict(sensor=sensor, target=target, **{f"visible_frac_at_{d}m": visible_fraction_over(h, d, th) for d in (5, 10, 20, 40)}))
    B = pd.DataFrame(rowsB)
    B.round(3).to_csv(os.path.join(cm.out_dir("analytic"), "h6_occlusion_sideview.csv"), index=False)
    print(B.round(2).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = list(VIEWPOINTS)
    for a_, kmh in zip(ax, (30, 50)):
        d = A[A.speed_kmh == kmh].set_index("viewpoint").loc[names]
        cols = ["k" if "roof" in n else ("tab:green" if "left" in n else "tab:orange" if "right" in n else "tab:blue") for n in names]
        a_.barh(range(len(names)), d.first_sight_distance_m, color=cols)
        a_.axvline(cm.stopping_distance(kmh / 3.6), color="tab:red", ls="--", label="stopping distance (ASSUMED latency, braking)")
        for i, n in enumerate(names):
            a_.text(d.first_sight_distance_m.iloc[i] + 0.1, i, f"{d.gain_vs_roof_m.iloc[i]:+.2f} m, impact {d.impact_speed_kmh.iloc[i]:.0f} km/h",
                    va="center", fontsize=7)
        a_.set(yticks=range(len(names)), yticklabels=names if kmh == 30 else [], xlabel="distance to the pedestrian's path at first sight (m)",
               title=f"Pedestrian emerging between parked cars, {kmh} km/h", xlim=(0, max(cm.stopping_distance(kmh / 3.6), d.first_sight_distance_m.max()) * 1.45))
        a_.tick_params(axis="y", labelsize=7)
        a_.legend(fontsize=7, loc="lower right")
        a_.grid(alpha=0.3, axis="x")
    print("Saved", cm.savefig(fig, "h6_occlusion.png"))


if __name__ == "__main__":
    main()
