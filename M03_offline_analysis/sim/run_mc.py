#!/usr/bin/env python3
"""
run_mc.py -- Monte Carlo geometric simulator (CPU only).

For every configuration in sensor_configs.yaml, every random scene (scene.py) and every 1 m grid
cell around the car, a standing pedestrian (and a car) is placed in that cell and each sensor's
detection probability is computed (detect_model.py: FOV, range, occlusion by ray casting, pixels
on target -> MEASURED recall curve). Sensors are fused at object level as independent looks:

    P_any = 1 - prod(1 - p_i)          at least one sensor detects the target in one frame
    P_two = P(at least two sensors)    redundancy

Independence between sensors is an optimistic assumption (two cameras that see the same dark
pedestrian tend to miss together), so P_any is an upper bound.

Outputs (results/sim, figures/sim_*.png):
    maps of P_any per configuration, coverage statistics for the near field (<= 30 m),
    forward detection range in the ego lane and the speed it supports,
    failure injection: k random failed sensors, one failed bus segment, dirt on low sensors.

    python M03_offline_analysis/sim/run_mc.py [--scenes 40] [--layout urban]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402
from sim import scene as sc                                   # noqa: E402
from sim.detect_model import sensor_p                         # noqa: E402

NEAR_M = 30.0            # near-field radius for the coverage statistics (m)
DIRT_FACTOR = 0.3        # ASSUMED: a dirty lens keeps 30 % of its detection probability
DIRT_BELOW_Z = 1.0       # ASSUMED: sensors mounted lower than 1 m catch road spray; roof / windscreen ones do not


def p_any(P, alive=None, scale=None):
    """P (S, C) per-sensor probabilities -> (C,) probability that at least one alive sensor detects."""
    q = 1.0 - (P if scale is None else P * scale[:, None])
    if alive is not None:
        q = np.where(alive[:, None], q, 1.0)
    return 1.0 - np.prod(q, axis=0)


def p_two(P):
    q = 1.0 - P
    none = np.prod(q, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        one = none * np.sum(np.where(q > 1e-9, P / np.maximum(q, 1e-9), 0.0), axis=0)
    return np.clip(1.0 - none - one, 0.0, 1.0)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = cm.args_config(__doc__)
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--layout", default="urban", choices=["urban", "highway"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--configs", default="nuscenes_rig,cameras_only_6,nodes_24,nodes_48,hybrid,urban_50_h50_1x,urban_50_h50_2x,"
                                         "urban_50_h90_2x,urban_50_radar_h50_2x", help="comma-separated configuration names")
    a = ap.parse_args()
    cfg = cm.load(a.config)
    # Recall curves MEASURED on nuScenes labels: nodes = YOLO11n int8 at 256 px, conventional = YOLO11n float32
    # at 1280 px. (KITTI tracklet labels give a vehicle curve too; it is a cross-check, see the report.)
    models = {g: {"node": cm.detect_model(g, "nuscenes", node=True), "conv": cm.detect_model(g, "nuscenes", node=False)}
              for g in ("person", "vehicle")}
    heights = {"person": cm.C("ped_height_m"), "vehicle": cm.C("car_height_m")}
    print("recall curves (MEASURED, nuScenes labels), h50 in network px: " + ", ".join(
        f"{g} node {models[g]['node']['h50']:.1f} / conventional {models[g]['conv']['h50']:.1f}" for g in models))

    xs, ys, cells = sc.grid()
    dist = np.hypot(cells[:, 0] - 1.38, cells[:, 1])          # from the body centre
    near = dist <= NEAR_M
    lane = (np.abs(cells[:, 1]) < 1.75) & (cells[:, 0] > 4)
    rng = np.random.default_rng(a.seed)
    scenes = [sc.make_scene(rng, a.layout) for _ in range(a.scenes)]
    empty = np.zeros((0, 5))

    out = cm.out_dir("sim")
    summary, failures, maps, lane_rows = [], [], {}, []
    names = [c for c in a.configs.split(",") if c in cfg["configurations"]]
    for name in names:
        S = cm.expand(cfg, name)
        n = len(S)
        for group in ("person", "vehicle"):
            # free field (no occluders): what the optics allow
            P0 = np.stack([sensor_p(s, cells, heights[group], group, empty, models[group]) for s in S])
            free_any = p_any(P0)
            # with random occluders
            acc_any, acc_two, acc_valid = np.zeros(len(cells)), np.zeros(len(cells)), np.zeros(len(cells))
            fail_acc = {}
            for boxes in scenes:
                valid = ~sc.inside_any(cells, boxes)
                P = np.stack([sensor_p(s, cells, heights[group], group, boxes, models[group]) for s in S])
                pa = p_any(P)
                acc_any += np.where(valid, pa, 0)
                acc_two += np.where(valid, p_two(P), 0)
                acc_valid += valid
                if group == "person":
                    m = near & valid
                    # k random failures
                    for k in range(0, 5):
                        for _ in range(6 if k else 1):
                            alive = np.ones(n, bool)
                            alive[rng.choice(n, min(k, n), replace=False)] = False
                            fail_acc.setdefault(f"k={k}", []).append((p_any(P, alive)[m] >= 0.9).mean())
                    # dirt on all low-mounted sensors
                    scale = np.array([DIRT_FACTOR if s.z < DIRT_BELOW_Z else 1.0 for s in S])
                    fail_acc.setdefault("dirt on low sensors", []).append((p_any(P, scale=scale)[m] >= 0.9).mean())
                    # the worst single sensor loss
                    worst = min((p_any(P, np.arange(n) != i)[m] >= 0.9).mean() for i in range(n))
                    fail_acc.setdefault("worst single failure", []).append(worst)
                    # one bus segment of up to 8 nodes: contiguous in azimuth vs interleaved
                    nodes = [i for i, s in enumerate(S) if s.node]
                    if nodes:
                        order = sorted(nodes, key=lambda i: np.arctan2(S[i].y, S[i].x - 1.38))
                        nseg = int(np.ceil(len(order) / 8))
                        for lab, groups in (("segment lost, contiguous wiring", [order[j:j + 8] for j in range(0, len(order), 8)]),
                                            ("segment lost, interleaved wiring", [order[j::nseg] for j in range(nseg)])):
                            w = 1.0
                            for g in groups:
                                alive = np.ones(n, bool)
                                alive[g] = False
                                w = min(w, (p_any(P, alive)[m] >= 0.9).mean())
                            fail_acc.setdefault(lab, []).append(w)
            mean_any = acc_any / np.maximum(acc_valid, 1)
            mean_two = acc_two / np.maximum(acc_valid, 1)
            maps[(name, group)] = (free_any, mean_any)
            # forward range in the ego lane, free field: farthest x with P_any >= 0.9 along the lane centre line
            centre = (np.abs(cells[:, 1]) <= 0.5) & (cells[:, 0] > 4)
            xr = cells[centre, 0]
            ok = free_any[centre] >= 0.9
            fwd90 = float(xr[ok].max() - 3.42) if ok.any() else 0.0
            ok5 = free_any[centre] >= 0.5
            fwd50 = float(xr[ok5].max() - 3.42) if ok5.any() else 0.0
            summary.append(dict(config=name, target=group, sensors=n,
                                near_free_frac_p90=float((free_any[near] >= 0.9).mean()),
                                near_free_frac_blind=float((free_any[near] < 0.1).mean()),
                                near_occl_mean_p=float(mean_any[near].mean()),
                                near_occl_frac_p90=float((mean_any[near] >= 0.9).mean()),
                                near_occl_mean_p_two=float(mean_two[near].mean()),
                                lane_occl_mean_p_0_60m=float(mean_any[lane & (cells[:, 0] < 63.4)].mean()),
                                forward_range_p90_m=fwd90, forward_range_p50_m=fwd50))
            for lab, vals in fail_acc.items():
                failures.append(dict(config=name, case=lab, near_frac_p90=float(np.mean(vals))))
        print(f"{name}: done ({n} sensors)")

    df = pd.DataFrame(summary)
    df.round(3).to_csv(os.path.join(out, f"summary_{a.layout}.csv"), index=False)
    fl = pd.DataFrame(failures)
    fl.round(4).to_csv(os.path.join(out, f"failures_{a.layout}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"\nLayout {a.layout}, {a.scenes} random scenes, near field = within {NEAR_M:.0f} m of the car:")
    print(df.round(2).to_string(index=False))
    print("\nFailure injection, pedestrians: fraction of the near field with P_any >= 0.9 (with occluders)")
    print(fl.pivot(index="config", columns="case", values="near_frac_p90").round(3).T.to_string())

    # speed supported by the forward range (free field, single frame, P >= 0.9)
    from analytic.d1_range_vs_speed import v_max
    print("\nForward range in the ego lane (free field, pedestrian, P_any >= 0.9 in one frame) and supported speed:")
    for _, r in df[df.target == "person"].iterrows():
        v = 3.6 * v_max(r.forward_range_p90_m, cm.C("system_latency_s"), cm.C("decel_ms2"), 30)
        print(f"  {r.config:15s} {r.forward_range_p90_m:6.0f} m -> {v:4.0f} km/h   (P >= 0.5 out to {r.forward_range_p50_m:.0f} m)")

    # figures: maps
    fig, axes = plt.subplots(2, len(names), figsize=(2.6 * len(names), 4.6), sharex=True, sharey=True)
    ext = [xs[0], xs[-1], ys[0], ys[-1]]
    for j, name in enumerate(names):
        for i, (k, title) in enumerate(((0, "free field"), (1, f"{a.layout} occluders, mean"))):
            im = axes[i, j].imshow(maps[(name, "person")][k].reshape(len(ys), len(xs)), origin="lower", extent=ext,
                                   vmin=0, vmax=1, cmap="viridis", aspect="equal")
            axes[i, j].set_title(f"{name}\n{title}", fontsize=8)
            axes[i, j].plot([-0.66, 3.42, 3.42, -0.66, -0.66], [-0.87, -0.87, 0.87, 0.87, -0.87], "r", lw=0.8)
    for ax_ in axes[-1]:
        ax_.set_xlabel("x forward (m)", fontsize=8)
    axes[0, 0].set_ylabel("y left (m)", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.7, label="P(at least one sensor detects a pedestrian), single frame")
    print("Saved", cm.savefig(fig, f"sim_pdetect_maps_{a.layout}.png"))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    cols = {"nuscenes_rig": "k", "cameras_only_6": "gray", "nodes_12": "tab:red", "nodes_24": "tab:orange",
            "nodes_48": "tab:blue", "hybrid": "tab:green", "urban_50_h50_1x": "tab:pink", "urban_50_h50_2x": "tab:purple",
            "urban_50_h90_2x": "tab:brown", "urban_50_radar_h50_2x": "tab:olive"}
    for name in names:
        d = fl[(fl.config == name) & fl.case.str.startswith("k=")]
        ax.plot([int(c[2:]) for c in d.case], d.near_frac_p90, "o-", color=cols.get(name), label=name)
    ax.set(xlabel="failed sensors k (random)", ylabel=f"near field (<= {NEAR_M:.0f} m) with P(detect pedestrian) >= 0.9",
           title=f"Coverage after k sensor failures ({a.layout} scenes with occluders)", ylim=(0, 1))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    print("Saved", cm.savefig(fig, f"sim_failures_{a.layout}.png"))


if __name__ == "__main__":
    main()
