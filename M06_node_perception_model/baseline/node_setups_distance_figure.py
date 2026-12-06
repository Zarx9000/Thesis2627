#!/usr/bin/env python3
"""
node_setups_distance_figure.py -- recall against distance for all four node setups next to Autoware and YOLO11n at
1280 px, within the nuScenes benchmark ranges.

Purpose: the step 1 figure (autoware_yolox_analyse.py) shows only the two extreme setups n1 and t116 and runs to
         100 m. This figure adds n2 and n3_o50 (YOLO11n int8 on the M03 node tiles) and stops at the nuScenes detection
         benchmark range (40 m pedestrians, 50 m vehicles; devkit detection_cvpr_2019.json), like
         figures/baseline_autoware_reference.png. Same matching as step 1: IoU 0.3, visibility >= 2, each detector at
         its default threshold (Autoware > 0.35, M03 detectors >= 0.25, as M03), not at equal false positives.
         Asserts that the Autoware, YOLO11n 1280, n1 and t116 curves reproduce results/baseline_recall_vs_distance.csv.
Inputs:  M06 data/baseline_cache/{gt.csv, autoware_dets.csv}; M03 data/emulation_cache/{gt.csv, preds.npy} (read
         only); results/baseline_recall_vs_distance.csv (check).
Outputs: M06 figures/node_setups_recall_vs_distance.png; results/node_setups_recall_vs_distance.csv (group, dist_bin, n,
         recall per detector; MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/node_setups_distance_figure.py
         CPU, under 1 min.
"""
import os
import sys
import textwrap

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from autoware_yolox_analyse import AW, BINS, GNAME, check_gt, group_hits, load, m03_hits   # noqa: E402  (step 1)

RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
BENCH = {"person": 40, "vehicle": 50}                                  # nuScenes devkit class_range
ROWS = [("YOLO11n 1280 px (full image)", "y11n", "full1280", "0.4", "--", "s"),
        ("n1: 1 node per camera (4.0 px/deg)", "y11n_int8", "n1", "#e8743b", "-", "^"),
        ("n2: 3 nodes per camera (7.9 px/deg)", "y11n_int8", "n2", "#f2b134", "-", "v"),
        ("n3_o50: 5 nodes per camera (11.9 px/deg)", "y11n_int8", "n3_o50", "#3aa35b", "-", "o"),
        ("t116: 12 nodes per camera (24.8 px/deg)", "y11n_int8", "t116", "#2a7ab9", "-", "D")]
CHECK = {"YOLO11n 1280 px (full image)": "YOLO11n 1280 px (M03 reference)",
         "n1: 1 node per camera (4.0 px/deg)": "node n1 int8 (4.0 px/deg)",
         "t116: 12 nodes per camera (24.8 px/deg)": "node t116 int8 (24.8 px/deg)"}


def main():
    gt, det, _, m3gt, m3 = load()
    check_gt(gt, m3gt)
    a = gt[gt.group >= 0].copy()
    a[AW] = group_hits(gt, det, 0.3)[a.index]
    b = m3gt.copy()
    for label, dname, til, *_ in ROWS:
        b[label] = m03_hits(m3gt, m3, dname, til, 0.3)
    a, b = a[a.vis >= 2].copy(), b[b.vis >= 2].copy()
    a["bin"], b["bin"] = pd.cut(a.dist_m, BINS), pd.cut(b.dist_m, BINS)
    rows = []
    for gid, gname in GNAME.items():
        for (bin_a, da), (bin_b, db) in zip(a[a.group == gid].groupby("bin", observed=False),
                                            b[b.group == gid].groupby("bin", observed=False)):
            assert str(bin_a) == str(bin_b) and len(da) == len(db)
            r = dict(group=gname, dist_bin=str(bin_a), hi=bin_a.right, n=len(da), **{AW: da[AW].mean()})
            r.update({label: db[label].mean() for label, *_ in ROWS})
            rows.append(r)
    R = pd.DataFrame(rows)

    ref = pd.read_csv(os.path.join(RES, "baseline_recall_vs_distance.csv"))
    ref = ref[(ref.iou == 0.3) & (ref.dist_bin != "(0, 50] all")].set_index(["group", "dist_bin"])
    mine = R.set_index(["group", "dist_bin"])
    assert np.allclose(mine.loc[ref.index, AW], ref[AW], atol=5e-4)
    for new, old in CHECK.items():
        assert np.allclose(mine.loc[ref.index, new], ref[old], atol=5e-4), f"{new} does not reproduce step 1"
    print("Autoware, YOLO11n 1280, n1 and t116 reproduce results/baseline_recall_vs_distance.csv")
    R.drop(columns="hi").to_csv(os.path.join(RES, "node_setups_recall_vs_distance.csv"), index=False,
                                float_format="%.4f")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True, gridspec_kw=dict(width_ratios=[4, 5]))
    for ax, gname in zip(axes, ("person", "vehicle")):
        d = R[(R.group == gname) & (R.hi <= BENCH[gname])]
        x = [(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:]) if hi <= BENCH[gname]]
        ax.plot(x, d[AW], "-o", color="black", lw=2.2, label="Autoware YOLOX-s+ 960 px (full image)", zorder=4)
        for label, _, _, col, ls, mk in ROWS:
            ax.plot(x, d[label], ls=ls, marker=mk, color=col, lw=1.6, label=label)
        ax.set_title(f"{'pedestrians' if gname == 'person' else 'vehicles'} (n per bin: {', '.join(map(str, d.n))})",
                     fontsize=11)
        ax.set_xlim(0, BENCH[gname])
        ax.set_xticks(range(0, BENCH[gname] + 1, 10))
        ax.set_xlabel("distance to the camera (m)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recall (IoU 0.3, visibility >= 40 %)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.05))
    fig.suptitle("Node setups (YOLO11n int8, 256 px tiles) against Autoware and YOLO11n on the full image (MEASURED)",
                 fontsize=12)
    fig.text(0.01, 0.005, textwrap.fill("Each detector at its default threshold (Autoware > 0.35, YOLO11n >= 0.25), not at equal "
             "false positives. Within the nuScenes benchmark ranges (pedestrians 40 m, vehicles 50 m). nuScenes mini. "
             "Source: M06 baseline/node_setups_distance_figure.py", 190), fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    path = os.path.join(FIG, "node_setups_recall_vs_distance.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
