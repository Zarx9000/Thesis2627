#!/usr/bin/env python3
"""
d1_range_vs_speed.py -- Disadvantage 1: long-range detection at speed.

A stationary obstacle must be detected no later than the stopping distance

    d_stop = v * t_latency + v^2 / (2 a) + v * n_confirm / fps

(t_latency, a, n_confirm ASSUMED, see constants.yaml). The camera detection range is the distance
at which the target still has enough pixels:  R = H * f / h_required, with h_required taken from
the MEASURED recall-vs-pixels model (h50 or h90). Radar and LiDAR ranges are SOURCED.

Output: the maximum speed each optic supports, and the crossover speed between optics.

    python M03_offline_analysis/analytic/d1_range_vs_speed.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402


def d_stop(v, lat, a, fps):
    return cm.stopping_distance(v, lat, a) + v * cm.C("confirm_frames") / fps


def v_max(R, lat, a, fps):
    """Largest speed (m/s) whose stopping distance fits in range R (bisection)."""
    lo, hi = 0.0, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if d_stop(mid, lat, a, fps) <= R else (lo, mid)
    return lo


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    ped = cm.C("ped_height_m")
    mp = cm.detect_model("person")                           # nodes: YOLO11n int8 at 256 px
    mc = cm.detect_model("person", node=False)               # conventional: YOLO11n float32 at 1280 px
    lat, a = cm.C("system_latency_s"), cm.C("decel_ms2")
    lat_lo, lat_hi = cm.C("system_latency_s", "low"), cm.C("system_latency_s", "high")
    a_lo, a_hi = cm.C("decel_ms2", "low"), cm.C("decel_ms2", "high")

    print(f"Stopping distance, latency {cm.tag('system_latency_s')}, deceleration {cm.tag('decel_ms2')}, "
          f"{cm.tag('confirm_frames')} at 30 Hz:")
    for kmh in cfg["speeds_kmh"]:
        v = kmh / 3.6
        best, worst = d_stop(v, lat_lo, a_hi, 30), d_stop(v, lat_hi, a_lo, 30)
        print(f"  {kmh:4d} km/h: {d_stop(v, lat, a, 30):6.1f} m   ({best:.0f} to {worst:.0f} m over the ASSUMED ranges)")

    def row(sensor, criterion, R, fps):
        return dict(sensor=sensor, criterion=criterion, range_m=R, vmax_kmh=3.6 * v_max(R, lat, a, fps),
                    vmax_kmh_pessimistic=3.6 * v_max(R, lat_hi, a_lo, fps),
                    vmax_kmh_optimistic=3.6 * v_max(R, lat_lo, a_hi, fps))

    rows = []
    for o in cm.optics(cfg):
        fps = cm.C("node_fps") if o["node"] else cm.C("nusc_cam_fps")
        for q in ("h50", "h90"):
            m = mp if o["node"] else mc
            rows.append(row(o["label"], f"pedestrian, {q[1:]} % of plateau recall per frame", ped * o["f"] / m[q], fps))
    rows.append(row("long-range radar", "range limit (SOURCED [1])", cm.C("radar_range_m"), cm.C("radar_fps")))
    rows.append(row("LiDAR (HDL-32E class)", "range limit (SOURCED [1])", cm.C("lidar_range_m"), cm.C("lidar_fps")))
    df = pd.DataFrame(rows)
    df.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "d1_range_vs_speed.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"\nDetection range for a 1.75 m pedestrian (model: {mp['source']}) and the speed it supports:")
    print(df.round(0).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    v = np.linspace(0, 140, 200)
    ax.fill_between(v, [d_stop(x / 3.6, lat_lo, a_hi, 30) for x in v], [d_stop(x / 3.6, lat_hi, a_lo, 30) for x in v],
                    color="k", alpha=0.12, label="stopping distance, ASSUMED range")
    ax.plot(v, [d_stop(x / 3.6, lat, a, 30) for x in v], "k", lw=2, label="stopping distance, nominal (ASSUMED)")
    cols = {"conv_det1280": "gray", "node_60": "tab:red", "node_30": "tab:orange", "node_20": "tab:green",
            "node_tele": "tab:blue"}
    for o in cm.optics(cfg):
        if o["key"] in cols:
            m = mp if o["node"] else mc
            ax.axhline(ped * o["f"] / m["h90"], color=cols[o["key"]], lw=1.2, label=f"{o['label']}: 90 % range")
            ax.axhline(ped * o["f"] / m["h50"], color=cols[o["key"]], ls=":", lw=1.0)
    ax.axhline(cm.C("lidar_range_m"), color="tab:purple", ls="--", lw=1, label="LiDAR usable range (SOURCED [1])")
    ax.set(xlabel="speed (km/h)", ylabel="distance (m)", ylim=(0, 260), xlim=(0, 140),
           title="Required detection range vs camera range for a pedestrian\n"
                 "(solid = 90 % of plateau recall per frame, dotted = 50 %)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    print("Saved", cm.savefig(fig, "d1_range_vs_speed.png"))


if __name__ == "__main__":
    main()
