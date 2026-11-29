#!/usr/bin/env python3
"""
h7_cost_power.py -- Hypothesis 7: cost and power scaling with N.

    system cost  = sum(sensor cost) + harness cost (h5_wiring) + central unit cost
    system power = sum(sensor power) + central unit power

The central unit is GPU-class when it must run DNNs on raw images and CPU-class when it only
fuses object lists (`central:` in sensor_configs.yaml). Nearly every unit price is ASSUMED, so
the result is given three ways: nominal, with all prices at the end of their range that favours
the nodes, and at the end that favours the conventional rig. The break-even node count is

    N* = (rig total - CPU central) / (cost per node incl. its share of wiring)

    python M03_offline_analysis/analytic/h7_cost_power.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402
from h5_wiring import harness                                 # noqa: E402


def totals(cfg, name):
    S = cm.expand(cfg, name)
    central = cfg["configurations"][name]["central"]
    c_sens, p_sens = sum(s.cost for s in S), sum(s.power for s in S)
    c_harn = harness(S)["cost_usd"]
    return dict(config=name, n_sensors=len(S), sensor_cost=c_sens, harness_cost=c_harn,
                central_cost=cm.C(f"central_{central}_cost_usd"), total_cost=c_sens + c_harn + cm.C(f"central_{central}_cost_usd"),
                sensor_power=p_sens, central_power=cm.C(f"central_{central}_power_w"),
                total_power=p_sens + cm.C(f"central_{central}_power_w"))


def rig_cost(which, lidar=True, radars=5):
    c = lambda n: cm.C(n, which)                              # noqa: E731
    return 6 * (c("cam_cost_usd") + c("link_serdes_usd")) + (c("lidar_cost_usd") if lidar else 0) \
        + radars * c("radar_cost_usd") + c("central_gpu_cost_usd")


def rig_power(which, lidar=True, radars=5):
    c = lambda n: cm.C(n, which)                              # noqa: E731
    return 6 * c("cam_power_w") + (c("lidar_power_w") if lidar else 0) + radars * c("radar_power_w") + c("central_gpu_power_w")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    df = pd.DataFrame([totals(cfg, n) for n in cm.config_names(cfg)])
    df.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "h7_cost_power.csv"), index=False)
    pd.set_option("display.width", 250)
    print("Nominal values (unit prices ASSUMED unless marked otherwise in constants.yaml):")
    print(df.round(0).to_string(index=False))

    per_node_wire = 1.0 * cm.C("cable_t1s_usd_m") + cm.C("link_t1s_phy_usd")     # about 1 m of trunk per node (h5)
    print("\nBreak-even node count N* against the conventional system (nodes + CPU central vs rig + GPU central):")
    rows = []
    for case, rig_w, node_w in (("nominal", "value", "value"), ("favours nodes", "high", "low"), ("favours rig", "low", "high")):
        for rig_name, kw in (("full rig (6 cam + LiDAR + 5 radar)", {}), ("6 cameras only", dict(lidar=False, radars=0))):
            n_cost = (rig_cost(rig_w, **kw) - cm.C("central_cpu_cost_usd", node_w)) / (cm.C("node_cost_usd", node_w) + per_node_wire)
            node_p = cm.C("node_power_w", node_w) + cm.C("node_sensor_power_w", node_w)
            n_pow = (rig_power(rig_w, **kw) - cm.C("central_cpu_power_w", node_w)) / node_p
            rows.append(dict(case=case, compared_with=rig_name, rig_cost_usd=rig_cost(rig_w, **kw),
                             node_cost_usd=cm.C("node_cost_usd", node_w), N_break_even_cost=n_cost,
                             rig_power_w=rig_power(rig_w, **kw), node_power_w=node_p, N_break_even_power=n_pow))
    be = pd.DataFrame(rows)
    be.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "h7_break_even.csv"), index=False)
    print(be.round(1).to_string(index=False))
    print("\nReading: with fewer than N* nodes the node system is cheaper (or lower power). The comparison is only fair if "
          "both systems perceive equally well, which the other scripts show is not the case at long range.")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    N = np.arange(0, 65)
    for a, key, unit, node_unit, cen, rigf in (
            (ax[0], "cost", "USD", lambda w: cm.C("node_cost_usd", w) + per_node_wire, "central_cpu_cost_usd", rig_cost),
            (ax[1], "power", "W", lambda w: cm.C("node_power_w", w) + cm.C("node_sensor_power_w", w), "central_cpu_power_w", rig_power)):
        a.fill_between(N, cm.C(cen, "low") + N * node_unit("low"), cm.C(cen, "high") + N * node_unit("high"),
                       color="tab:blue", alpha=0.2)
        a.plot(N, cm.C(cen) + N * node_unit("value"), "tab:blue", label="N nodes + CPU-class central unit")
        for kw, col, lab in (({}, "k", "full rig + GPU-class central"), (dict(lidar=False, radars=0), "gray", "6 cameras + GPU-class central")):
            a.axhspan(rigf("low", **kw), rigf("high", **kw), color=col, alpha=0.10)
            a.axhline(rigf("value", **kw), color=col, label=lab)
        for name, mk in (("nodes_12", "o"), ("nodes_24", "s"), ("nodes_48", "^"), ("hybrid", "*")):
            r = df[df.config == name].iloc[0]
            a.plot(r.n_sensors, r[f"total_{key}"], mk, color="tab:red", ms=8, label=name)
        a.set(xlabel="number of nodes N", ylabel=f"system {key} ({unit})",
              title=f"System {key} vs N (bands = ASSUMED ranges)")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    print("Saved", cm.savefig(fig, "h7_cost_power.png"))


if __name__ == "__main__":
    main()
