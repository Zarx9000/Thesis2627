"""
sweep_report.py -- The figure of sweep.py: what does shrinking the node network cost?

    (a) segmentation: occupancy mIoU (vs LiDAR) and mask agreement vs node GFLOPs
    (b) detection: mAP50 and small / large object recall (vs reference) vs node GFLOPs
    (c) node time: measured on this laptop and estimated for the node, against the frame budget
    (d) bytes per frame of R2, R3, R4 and the JPEG baseline

The dotted horizontal lines in (a) and (b) are the baseline: JPEG over the link, central
unit runs the largest setting. A node setting is "free" where it reaches that line.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics.links import get_link
from representations import REPS

SEG_C, MASK_C, DET_C = REPS["OCCUPANCY"].color, REPS["MASK"].color, REPS["OBJECTS"].color


def _label_points(ax, x, y, labels, color):
    for xi, yi, t in zip(x, y, labels):
        if yi == yi:
            ax.annotate(t, (xi, yi), textcoords="offset points", xytext=(4, 5), fontsize=7, color=color)


def make_sweep_report(summary_csv, cfg, out_png=None):
    s = pd.read_csv(summary_csv)
    out_png = out_png or os.path.join(os.path.dirname(summary_csv), "sweep_report.png")
    base = s[s["family"] == "both"].iloc[0]
    grid = s[s["rep"] == "R3 grid"].sort_values("gflops")
    mask = s[s["rep"] == "R4 mask"].sort_values("gflops")
    det = s[s["family"] == "det"].sort_values("gflops")
    budget = cfg["sweep"]["frame_budget_ms"]
    gops = cfg["sweep"]["node_effective_gops"]

    fig, axs = plt.subplots(2, 2, figsize=(14, 9.5))

    ax = axs[0, 0]
    ax.plot(grid["gflops"], grid["occ_miou"], "o-", color=SEG_C, label="occupancy mIoU vs LiDAR (R3 and R4)")
    ax.plot(mask["gflops"], mask["mask_agree_miou"], "s--", color=MASK_C, label="mask agreement vs Mask2Former")
    ax.axhline(base["occ_miou"], color=SEG_C, ls=":", lw=1)
    ax.axhline(base["mask_agree_miou"], color=MASK_C, ls=":", lw=1)
    _label_points(ax, grid["gflops"], grid["occ_miou"], [f"{w}px" for w in grid["setting"]], SEG_C)
    ax.set_xscale("log")
    ax.set_xlabel("node GFLOPs per frame (SegFormer-B0, input width in px)")
    ax.set_ylim(0, 1)
    ax.set_title("(a) Segmentation on the node: quality vs compute\n(dotted = JPEG baseline, full size at central)")
    ax.legend(fontsize=8, loc="lower right")

    ax = axs[0, 1]
    ax.plot(det["gflops"], det["map50_vs_ref"], "o-", color=DET_C, label="mAP50 vs YOLO11x@1280")
    ax.plot(det["gflops"], det["recall_small"], "v--", color="#7c3aed", label="recall small (< 25 px)")
    ax.plot(det["gflops"], det["recall_large"], "^--", color="#0891b2", label="recall large (>= 40 px)")
    ax.axhline(base["map50_vs_ref"], color=DET_C, ls=":", lw=1)
    ax.axhline(base["recall_small"], color="#7c3aed", ls=":", lw=1)
    _label_points(ax, det["gflops"], det["map50_vs_ref"], [f"{v}px" for v in det["setting"]], DET_C)
    ax.set_xscale("log")
    ax.set_xlabel("node GFLOPs per frame (YOLO11n, input size in px)")
    ax.set_ylim(0, 1)
    ax.set_title("(b) Detection on the node: agreement with a large reference model\n"
                 "(dotted = JPEG baseline; small objects drop first, H3)")
    ax.legend(fontsize=8, loc="lower right")

    ax = axs[1, 0]
    for d, c, name in ((mask, SEG_C, "SegFormer-B0 (R4)"), (det, DET_C, "YOLO11n (R2)")):
        ax.plot(d["gflops"], d["node_ms"], "o-", color=c, label=f"{name}: laptop CPU, measured")
        ax.plot(d["gflops"], d["est_node_ms"], "o:", color=c, alpha=0.7, label=f"{name}: node estimate")
    ax.axhline(budget, color="#dc2626", ls="--", lw=1)
    ax.text(0.02, budget, f" {budget} ms frame budget", color="#dc2626",
            fontsize=8, va="bottom", transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("node GFLOPs per frame")
    ax.set_ylabel("ms per frame")
    ax.set_title(f"(c) Node time. Estimate = GFLOPs / {gops} GOPS (assumed, replace with a measurement on the chosen MCU)")
    ax.legend(fontsize=7.5)

    ax = axs[1, 1]
    for rep, c in (("R2 objects", DET_C), ("R3 grid", SEG_C), ("R4 mask", MASK_C)):
        d = s[s["rep"] == rep].sort_values("gflops")
        ax.plot(d["gflops"], d["bytes"], "o-", color=c, label=rep)
    ax.axhline(base["bytes"], color="#6b7280", ls=":", lw=1.2)
    ax.text(0.02, base["bytes"], f" JPEG baseline {base['bytes'] / 1e3:.0f} KB", color="#6b7280", fontsize=8,
            va="bottom", transform=ax.get_yaxis_transform())
    link = get_link(cfg["link"]["preset"])
    fps = 10.0
    ax.axhline(link.bytes_per_frame(fps), color="#dc2626", ls="--", lw=1)
    ax.text(0.02, link.bytes_per_frame(fps), f" {link.name} budget @ {fps:g} Hz", color="#dc2626", fontsize=8,
            va="bottom", transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("node GFLOPs per frame")
    ax.set_ylabel("bytes per frame")
    ax.set_title("(d) Bytes on the link")
    ax.legend(fontsize=8, loc="center right")

    n = int(base["frames"])
    fig.suptitle(f"Node network size sweep, {n} frames ({os.path.basename(os.path.dirname(os.path.abspath(summary_csv)))})",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png
