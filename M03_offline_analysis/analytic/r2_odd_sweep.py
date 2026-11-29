#!/usr/bin/env python3
"""
r2_odd_sweep.py -- How many camera nodes does an ODD need? Sweep over the maximum speed.

For each speed the forward sector (+-30 deg) must detect a pedestrian at the stopping distance
(constants.yaml: latency, deceleration, confirmation frames, all ASSUMED). Side and rear sectors
need min(stopping distance, 20 m) and min(stopping distance, 15 m), floor 5 m (ASSUMED: lateral
hazards do not grow with speed). Lenses come from the catalogue in sensor_configs.yaml; ranges
from the MEASURED node recall curve (YOLO11n int8). Reuses the solver of r1_requirement_layout.py.

Also reported: the speed at which the conventional 6-camera rig (YOLO11n at 1280 px, front camera
64.6 deg) stops meeting the forward requirement, using the same rule.

    python M03_offline_analysis/analytic/r2_odd_sweep.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402
from r1_requirement_layout import solve                       # noqa: E402

SPEEDS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 130]


def req_for(speed, stop):
    side, rear = max(5.0, min(stop, 20.0)), max(5.0, min(stop, 15.0))
    return {"speed_kmh": speed, "near_min": 2.0, "sectors": [
        {"name": "forward", "yaw_from": -30, "yaw_to": 30, "range": "stopping"},
        {"name": "front-left", "yaw_from": 30, "yaw_to": 100, "range": side},
        {"name": "front-right", "yaw_from": -100, "yaw_to": -30, "range": side},
        {"name": "rear", "yaw_from": 100, "yaw_to": 260, "range": rear}]}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    lenses = cfg["lens_catalogue_deg"]
    m, mc = cm.detect_model("person"), cm.detect_model("person", node=False)
    H = cm.C("ped_height_m")
    per_node = cm.C("node_cost_usd") + cm.C("cable_t1s_usd_m") + cm.C("link_t1s_phy_usd")
    f_conv = cm.focal_px(1280, 64.6)
    rows = []
    for v in SPEEDS:
        ms = v / 3.6
        stop = cm.stopping_distance(ms) + ms * cm.C("confirm_frames") / cm.C("node_fps")
        r = dict(speed_kmh=v, stop_m=stop, conv_front_range_h50_m=H * f_conv / mc["h50"], conv_front_range_h90_m=H * f_conv / mc["h90"])
        r["conv_meets_h50"] = r["conv_front_range_h50_m"] >= stop
        r["conv_meets_h90"] = r["conv_front_range_h90_m"] >= stop
        for crit, h in (("h50", m["h50"]), ("h90", m["h90"])):
            for ov in (1, 2):
                res = solve(req_for(v, stop), h, ov, lenses)
                if res is None:
                    r[f"nodes_{crit}_{ov}x"], r[f"mix_{crit}_{ov}x"] = None, "no lens reaches the range"
                    r[f"cost_{crit}_{ov}x"] = None
                else:
                    counts, _ = res
                    n = sum(c for c, _ in counts.values())
                    r[f"nodes_{crit}_{ov}x"] = n
                    r[f"mix_{crit}_{ov}x"] = ", ".join(f"{c}x{l:g}" for l, (c, _) in sorted(counts.items()))
                    r[f"cost_{crit}_{ov}x"] = n * per_node + cm.C("central_cpu_cost_usd")
        rows.append(r)
    df = pd.DataFrame(rows)
    df.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "r2_odd_sweep.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    show = ["speed_kmh", "stop_m", "conv_meets_h50", "conv_meets_h90", "nodes_h50_1x", "nodes_h50_2x", "nodes_h90_1x", "nodes_h90_2x"]
    print("Camera nodes needed per maximum speed (forward = stopping distance; sides 20 m, rear 15 m, capped by the stopping distance):")
    print(df[show].round(1).to_string(index=False))
    print("\nLens mix at the 50 % criterion, 2x overlap:")
    print(df[["speed_kmh", "nodes_h50_2x", "mix_h50_2x", "cost_h50_2x"]].round(0).to_string(index=False))
    print(f"\nApprox. cost = nodes x {per_node:.1f} USD (node + 1 m of cable + PHY, ASSUMED) + {cm.C('central_cpu_cost_usd'):.0f} USD CPU central; "
          "6 cameras + GPU central: 949 USD (h7_cost_power.py)")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for crit, ls in (("h50", "-"), ("h90", "--")):
        for ov, col in ((1, "tab:blue"), (2, "tab:red")):
            d = df.dropna(subset=[f"nodes_{crit}_{ov}x"])
            ax.plot(d.speed_kmh, d[f"nodes_{crit}_{ov}x"], ls, color=col, marker="o", label=f"{crit[1:]} % per-frame criterion, {ov}x coverage")
    ax.axvline(df[df.conv_meets_h50].speed_kmh.max(), color="gray", ls=":", label="6-camera rig stops meeting the 50 % criterion")
    ax.set(xlabel="maximum speed of the ODD (km/h)", ylabel="camera nodes needed", title="Nodes needed vs ODD speed (requirements ASSUMED)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    print("Saved", cm.savefig(fig, "r2_odd_sweep.png"))


if __name__ == "__main__":
    main()
