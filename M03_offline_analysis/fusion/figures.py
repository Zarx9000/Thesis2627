#!/usr/bin/env python3
"""
figures.py -- Figures of the fusion testbench (all data MEASURED, nuScenes mini, 404 keyframes).

    fusion_pareto.png       mAP against total link bandwidth (log scale) and against edge DNN load:
                            colour = camera source, marker = fusion level
    fusion_range_heatmap.png  class-agnostic recall per range bin, every architecture
    fusion_sensitivity.png  change in mAP under extrinsic error, fewer LiDAR beams and sensor failures

Palette: first three categorical slots of the dataviz reference palette (validated all-pairs there),
neutral gray for architectures without a camera; marker shape repeats the fusion level so identity is
never colour-only.

    python M03_offline_analysis/fusion/figures.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                               # noqa: E402
import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402

SRC_COLOR = {"full1280": "#2a78d6", "n1": "#eb6834", "t116": "#1baf7a", None: "#8a8984"}
SRC_LABEL = {"full1280": "camera: central detector, 1280 px (raw image link)", "n1": "camera: 1 node per camera",
             "t116": "camera: 12 nodes per camera", None: "no camera"}
LEVEL_MARKER = {"single": ("D", "single sensor"), "late": ("o", "late: object lists fused"),
                "roi": ("s", "ROI fusion (camera ROIs + LiDAR clusters/boxes)"),
                "mid": ("^", "mid: ROI depth / radar frustum"), "paint": ("v", "mid: node masks painted on LiDAR")}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def level(arch):
    b = arch.split("[")[0]
    if b in ("C", "L", "R"):
        return "single"
    if "late" in b:
        return "late"
    if "paint" in b:
        return "paint"
    if b in ("CL_roicluster", "CL_roiobj", "CLR_autoware"):
        return "roi"
    return "mid"


def source(arch):
    return arch.split("[")[1].rstrip("]") if "[" in arch else None


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def pareto(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, xcol, xlab in ((axes[0], "total_mbit_s", "total link bandwidth to the central unit [Mbit/s, log]"),
                           (axes[1], "edge_dnn_gflops_s", "DNN load on the camera nodes [GFLOPs/s]")):
        for _, r in df.iterrows():
            m = LEVEL_MARKER[level(r.arch)][0]
            ax.scatter(max(r[xcol], 1e-2) if xcol == "total_mbit_s" else r[xcol], r.mAP, s=58, marker=m,
                       color=SRC_COLOR[source(r.arch)], edgecolor="white", linewidth=1.2, zorder=3)
        if xcol == "total_mbit_s":
            ax.set_xscale("log")
        ax.set_xlabel(xlab, color=INK2, fontsize=9)
        style(ax)
    offsets = {"CL_roidepth[full1280]": (-118, 4), "CL_roidepth[t116]": (6, 4), "CL_late[full1280]": (-40, 30),
               "CL_paint[t116]": (6, 4), "CL_roicluster[full1280]": (6, -2), "C[full1280]": (10, -22), "L": (-12, 6),
               "CR_roi[full1280]": (-30, -48), "CL_late[t116]": (-30, 8)}
    for a, off in offsets.items():
        if a in set(df.arch):
            r = df[df.arch == a].iloc[0]
            axes[0].annotate(a, (max(r.total_mbit_s, 1e-2), r.mAP), xytext=off, textcoords="offset points",
                             fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6,
                                                                       shrinkA=0, shrinkB=4))
    axes[0].set_xlim(1e-2, 400)
    axes[0].set_ylabel("mAP (nuScenes-style, vehicle + pedestrian)", color=INK2, fontsize=9)
    h = [plt.Line2D([], [], ls="", marker="o", color=c, markersize=8, label=SRC_LABEL[s]) for s, c in SRC_COLOR.items()]
    h += [plt.Line2D([], [], ls="", marker=m, color=INK2, markersize=7, label=lab) for m, lab in LEVEL_MARKER.values()]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Perception quality against what crosses the link and what the nodes compute (MEASURED, nuScenes mini)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    return cm.savefig(fig, "fusion_pareto.png")


def heatmap(summary):
    cols = ["recall_0_10", "recall_10_20", "recall_20_30", "recall_30_50", "recall", "recall_cls", "mAP"]
    labels = ["0-10 m", "10-20 m", "20-30 m", "30-50 m", "all", "class-aware", "mAP"]
    s = summary.set_index("arch")[cols]
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(s) + 1.4))
    im = ax.imshow(s.to_numpy(float), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f0efec", "#9ec5f4", "#3987e5", "#104281"]), vmin=0, vmax=0.8, aspect="auto")
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            v = s.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.45 else INK)
    ax.set_xticks(range(len(cols)), labels, fontsize=8, color=INK2)
    ax.set_yticks(range(len(s)), s.index, fontsize=7, color=INK)
    ax.axvline(3.5, color="white", lw=2)
    ax.set_title("Recall per range bin (class-agnostic, gate 2 m + 5 % of range), class-aware recall and mAP",
                 fontsize=9, color=INK, loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7)
    return cm.savefig(fig, "fusion_range_heatmap.png")


def sensitivity(sens):
    keep = ["L", "C[full1280]", "C[t116]", "CL_late[t116]", "CL_roicluster[full1280]", "CL_roidepth[full1280]",
            "CL_roidepth[t116]", "CL_paint[t116]", "CLR_late[t116]", "CLR_autoware[full1280]", "CLR_mid[t116]"]
    conds = [c for c in ["yaw0.2", "yaw0.5", "yaw1.0", "beams16", "beams8", "radar3", "fail_lidar", "fail_radar",
                         "fail_cameras"] if c in set(sens.condition)]
    piv = sens.pivot(index="arch", columns="condition", values="d_mAP").reindex(index=[k for k in keep if k in set(sens.arch)],
                                                                                columns=conds)
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(piv) + 1.4))
    lim = np.nanmax(np.abs(piv.to_numpy(float)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    ax.imshow(piv.to_numpy(float), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(conds)), conds, fontsize=8, color=INK2, rotation=30, ha="right")
    ax.set_yticks(range(len(piv)), piv.index, fontsize=8, color=INK)
    ax.set_title("Change in mAP against the unperturbed run (red = worse, MEASURED)", fontsize=9, color=INK, loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)
    return cm.savefig(fig, "fusion_sensitivity.png")


def main():
    out = cm.out_dir("fusion")
    summary = pd.read_csv(os.path.join(out, "summary.csv"))
    costs = pd.read_csv(os.path.join(out, "costs.csv"))
    df = summary.merge(costs, on="arch")
    print(pareto(df))
    print(heatmap(summary))
    sp = os.path.join(out, "sensitivity.csv")
    if os.path.exists(sp):
        print(sensitivity(pd.read_csv(sp)))


if __name__ == "__main__":
    main()
