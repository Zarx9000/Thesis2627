#!/usr/bin/env python3
"""
autoware_reference_figure.py -- Autoware's detector alone on nuScenes mini: recall against distance, with the effect of
the evaluation choices (IoU threshold, visibility filter, 50 m range) shown in the same figure.

Purpose: the reference figure for the weekly update and the report (step 1 without the node curves). For persons and
         vehicles, recall per distance bin (M03's bins, 0 to 100 m) at Autoware's deployed score > 0.35 for three
         settings: IoU 0.3 with visibility >= 2 (the primary setting, as M03 and step 1), IoU 0.5 with visibility >= 2,
         and IoU 0.3 over all visibilities. Number of labels per bin printed in the figure; bins with fewer than 100
         labels drawn hollow. Plotted only inside the nuScenes detection benchmark range (40 m pedestrians, 50 m
         vehicles; devkit detection_cvpr_2019.json); the CSV keeps all bins to 100 m and the 0 to 40 / 0 to 50 m totals.
         The primary setting is asserted to reproduce results/baseline_recall_vs_distance.csv.
Inputs:  M06 data/baseline_cache/{gt.csv, autoware_dets.csv}; results/baseline_recall_vs_distance.csv (check).
Outputs: M06 figures/baseline_autoware_reference.png; results/baseline_reference_variants.csv (group, setting,
         dist_bin, n, recall; MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_reference_figure.py
         CPU, about 10 s.
"""
import os
import sys
import textwrap

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from autoware_yolox_analyse import AW, BINS, GNAME, group_hits         # noqa: E402  (step 1; sets M03 paths)
from autoware_yolox_nuscenes import CACHE                              # noqa: E402

RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
BENCH = {"person": 40, "vehicle": 50}                                  # nuScenes devkit class_range (pedestrian, car)
SETTINGS = [("IoU 0.3, visibility >= 40 % (used)", 0.3, 2, "-", "o"),
            ("IoU 0.5, visibility >= 40 %", 0.5, 2, "--", "s"),
            ("IoU 0.3, all visibilities", 0.3, 1, ":", "^")]


def main():
    gt = pd.read_csv(os.path.join(CACHE, "gt.csv"))
    det = pd.read_csv(os.path.join(CACHE, "autoware_dets.csv"))
    hit = {thr: group_hits(gt, det, thr) for thr in (0.3, 0.5)}
    rows = []
    for name, thr, vmin, _, _ in SETTINGS:
        for gid, gname in GNAME.items():
            sel = (gt.group == gid) & (gt.vis >= vmin) & (gt.dist_m <= BINS[-1])
            g = gt[sel].assign(hit=hit[thr][sel.to_numpy()], bin=pd.cut(gt.dist_m[sel], BINS))
            for b, d in g.groupby("bin", observed=False):   # keep empty bins (NaN) so points stay on their own distance
                rows.append(dict(group=gname, setting=name, dist_bin=str(b), n=len(d), recall=d.hit.mean()))
            for top in (40, 50):                            # 40 m: nuScenes range for pedestrians; 50 m: used in M06
                d = g[g.dist_m <= top]
                rows.append(dict(group=gname, setting=name, dist_bin=f"(0, {top}] all", n=len(d), recall=d.hit.mean()))
    R = pd.DataFrame(rows)

    ref = pd.read_csv(os.path.join(RES, "baseline_recall_vs_distance.csv"))
    ref = ref[ref.iou == 0.3].set_index(["group", "dist_bin"])[AW]
    mine = R[R.setting == SETTINGS[0][0]].set_index(["group", "dist_bin"]).recall
    assert np.allclose(mine.loc[ref.index], ref, atol=5e-4), "primary setting does not reproduce step 1"
    print("primary setting reproduces results/baseline_recall_vs_distance.csv")
    R.to_csv(os.path.join(RES, "baseline_reference_variants.csv"), index=False, float_format="%.4f")
    print(R[R.dist_bin.str.endswith("all")].to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mids = [(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw=dict(width_ratios=[4, 5]))
    for ax, gname in zip(axes, ("person", "vehicle")):
        keep = [i for i, hi in enumerate(BINS[1:]) if hi <= BENCH[gname]]   # only bins inside the benchmark range
        xs = [mids[i] for i in keep]
        for name, _, _, ls, mk in SETTINGS:
            d = R[(R.group == gname) & (R.setting == name) & ~R.dist_bin.str.endswith("all")].iloc[keep]
            main_line = name == SETTINGS[0][0]
            col = "black" if main_line else "0.45"
            ax.plot(xs, d.recall, ls=ls, color=col, lw=2 if main_line else 1.2, label=name, zorder=3)
            for x, (_, r) in zip(xs, d.iterrows()):
                ax.plot(x, r.recall, mk, color=col, mfc=col if r.n >= 100 else "white", ms=7 if main_line else 5,
                        zorder=4)
        d0 = R[(R.group == gname) & (R.setting == SETTINGS[0][0]) & ~R.dist_bin.str.endswith("all")].iloc[keep]
        for x, n in zip(xs, d0.n):
            ax.text(x, 1.02, f"n={n}", ha="center", fontsize=8, color="0.3")
        P = R[(R.group == gname) & (R.setting == SETTINGS[0][0])].set_index("dist_bin").recall
        top = BENCH[gname]
        extra = f" (0 to 50 m: {P['(0, 50] all']:.2f})" if top != 50 else ""
        ax.set_title(f"{'pedestrians' if gname == 'person' else 'vehicles'}: recall 0 to {top} m = "
                     f"{P[f'(0, {top}] all']:.2f}{extra}", fontsize=12, pad=18)
        ax.set_xlabel("distance to the camera (m)")
        ax.set_xlim(0, top)
        ax.set_xticks(range(0, top + 1, 10))
        ax.set_ylim(0, 1.08)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recall (Autoware, score > 0.35)")
    axes[1].legend(loc="lower left", fontsize=9)
    fig.suptitle("Autoware YOLOX-s+ (960 px, FP32) on nuScenes mini: reference for the nodes (MEASURED)", fontsize=13)
    fig.text(0.01, 0.005, textwrap.fill("Distances limited to the nuScenes detection benchmark ranges (pedestrians 40 m, vehicles 50 m; devkit "
             "detection_cvpr_2019.json). Hollow markers: fewer than 100 labels "
             "in the bin (n above the plot is for the primary setting). Projected 3D nuScenes labels; visibility is "
             "the fraction of the object visible over all 6 cameras. Source: M06 baseline/autoware_reference_figure.py", 200),
             fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    path = os.path.join(FIG, "baseline_autoware_reference.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
