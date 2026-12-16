#!/usr/bin/env python3
"""
size_ladder_figure.py -- figure of the size ladder (check B): pedestrian recall of COCO YOLO11n, s and m and of
Autoware on the n3_o50 256 px tiles, against compute per tile.

Purpose: draws results/checks_size_ladder.csv (size_ladder_analyse.py) as recall (0 to 50 m, at Autoware's false
         positives per camera image) with its 95 % scene-bootstrap interval, against GMACs per 256 px forward pass
         (log scale), with Autoware on the full image as a reference line. No new numbers: it only draws the
         committed results (MEASURED) and asserts that the recall gaps it prints agree with
         results/checks_size_ladder_differences.csv. Autoware's point is its detection part (backbone and detection
         head) for one 256 px pass; in the probe it ran in a 3 x 3 mosaic on its 960 px input, which costs more per
         tile (stated in the figure note, DERIVED in docs/CHECKS_4.2.md).
Inputs:  M06 results/checks_size_ladder.csv, results/checks_size_ladder_differences.csv.
Outputs: M06 figures/checks_size_ladder.png.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_figure.py
         CPU, seconds.
"""
import os
import textwrap

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
LADDER = ["YOLO11n FP32", "YOLO11s FP32", "YOLO11m FP32"]
TILES = "Autoware on 256 px tiles"
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"      # dataviz reference palette slots 1, 2


def main():
    R = pd.read_csv(os.path.join(RES, "checks_size_ladder.csv")).set_index("detector")
    D = pd.read_csv(os.path.join(RES, "checks_size_ladder_differences.csv")).set_index("quantity")
    for name in LADDER + [TILES, "Autoware full"]:
        if name not in R.index:
            raise SystemExit(f"{name} not in checks_size_ladder.csv: run size_ladder_analyse.py")
    gap = {}
    for name in LADDER:                                                # gaps printed in the figure must match
        q = D.loc[f"difference {TILES} minus {name}"]
        assert abs((R.recall_0_50[TILES] - R.recall_0_50[name]) - q.value) < 1e-3, f"{name}: CSVs disagree"
        gap[name] = q

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.6))
    full = R.recall_0_50["Autoware full"]
    ax.axhline(full, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(0.42, full + 0.012, f"Autoware, full image at 960 px: {full * 100:.0f} %", color=INK2, fontsize=9)

    L = R.loc[LADDER]
    err = [L.recall_0_50 - L.ci95_low, L.ci95_high - L.recall_0_50]
    ax.errorbar(L.GMACs_256, L.recall_0_50, yerr=err, color=BLUE, lw=2, marker="o", ms=8, capsize=4, elinewidth=1.2,
                markeredgecolor="white", markeredgewidth=1.5, label="COCO YOLO11 n / s / m, FP32", zorder=3)
    t = R.loc[TILES]
    ax.errorbar([t.GMACs_256], [t.recall_0_50], yerr=[[t.recall_0_50 - t.ci95_low], [t.ci95_high - t.recall_0_50]],
                color=ORANGE, marker="D", ms=8, capsize=4, elinewidth=1.2, ls="none", markeredgecolor="white",
                markeredgewidth=1.5, label="Autoware YOLOX-s+ on the same tiles", zorder=3)
    for name, r in L.iterrows():
        q = gap[name]
        ax.annotate(f"{name.split()[0]}  {r.params_M_256:.1f} M params\n{r.recall_0_50 * 100:.0f} %, "
                    f"{q.value * 100:.0f} pp below Autoware\n({q.ci95_low * 100:.0f} to {q.ci95_high * 100:.0f})",
                    (r.GMACs_256, r.ci95_low), xytext=(0, -8), textcoords="offset points", ha="center", va="top",
                    fontsize=8.5, color=INK)
    ax.annotate(f"Autoware  {t.params_M_256:.1f} M params\n{t.recall_0_50 * 100:.0f} %", (t.GMACs_256, t.ci95_high),
                xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, color=INK)

    ax.set_xscale("log")
    ax.set_xlim(0.35, 9)
    ticks = [0.5, 1, 2, 4, 8]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.3, 0.9)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [f"{v * 100:.0f} %" for v in
                                                           [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]])
    ax.set_xlabel("compute per 256 px tile (GMACs, log scale)")
    ax.set_ylabel("pedestrians found, 0 to 50 m")
    ax.grid(axis="y", color="#d9d9d9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set_title("Pedestrian recall against model size on the n3_o50 node tiles (MEASURED)",
                 fontsize=11.5, loc="left")
    fig.text(0.01, 0.01, textwrap.fill(
        "Every point at Autoware's false-positive rate (0.46 per camera image after cross-tile NMS; thresholds chosen "
        "on these frames, held-out check in docs/CHECKS_4.2.md moves recall by at most 0.01). Whiskers and brackets: "
        "95 % scene-bootstrap interval; pp = percentage points. GMACs and params from the ONNX graph at 256 x 256 "
        "(M03 onnx_profile.py); Autoware: backbone and detection head for one 256 px pass, while in this probe it ran "
        "in a 3 x 3 mosaic on its 960 px input (5.7 GMACs per tile, DERIVED). nuScenes mini. Source: M06 "
        "checks/size_ladder_figure.py (numbers from size_ladder_analyse.py)", 150), fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, "checks_size_ladder.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
