#!/usr/bin/env python3
"""
probes_chain_figure.py -- staircase chart of the gap between Autoware and YOLO11n int8 at n3_o50, step by step.

Purpose: shows the chain of probes_analyse.py for one tiling as bars: pedestrian recall 0 to 50 m at Autoware's
         false-positive rate after each step (Autoware full image -> image shrunk to the node's pixel scale ->
         Autoware on the 256 px tiles at their own size -> YOLO11n FP32 on the same tiles -> YOLO11n int8), with the
         cost of each step and its 95 % scene-bootstrap interval from results/probes_chain.csv. No new numbers: it
         only draws the committed results (MEASURED).
Inputs:  M06 results/probes_summary.csv, results/probes_chain.csv (probes_analyse.py).
Outputs: M06 figures/probes_chain_n3_o50.png.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/probes_chain_figure.py [--tiling n3_o50]
         CPU, seconds.
"""
import argparse
import os
import textwrap

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
# (label on the x-axis, detector in probes_summary.csv, tiling there, link in probes_chain.csv that leads to it)
STEPS = [("Autoware\nfull image", "Autoware full", "full", None),
         ("Autoware\nimage shrunk to\nnode pixels", "Autoware downscaled", None, "pixel information"),
         ("Autoware\non the 256 px tiles", "Autoware on 256 px tiles", None, "network input"),
         ("YOLO11n FP32\non the tiles", "YOLO11n FP32", None, "capacity and training"),
         ("YOLO11n int8\non the tiles", "YOLO11n int8", None, "quantisation")]
COST = {"pixel information": "lower resolution", "network input": "smaller network input",
        "capacity and training": "smaller model and\nits training", "quantisation": "int8 quantisation"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiling", default="n3_o50")
    a = p.parse_args()
    summ = pd.read_csv(os.path.join(RES, "probes_summary.csv"))
    chain = pd.read_csv(os.path.join(RES, "probes_chain.csv"))
    chain = chain[chain.tiling == a.tiling]
    rec = []
    for _, det, til, _ in STEPS:
        r = summ[(summ.detector == det) & (summ.tiling == (til or a.tiling))]
        if r.empty:
            raise SystemExit(f"{det} on {til or a.tiling} not in probes_summary.csv")
        rec.append(float(r.recall_0_50.iloc[0]))
    links = []
    for _, _, _, key in STEPS[1:]:
        r = chain[chain.link.str.startswith(key)]
        if r.empty:
            raise SystemExit(f"link '{key}' for {a.tiling} not in probes_chain.csv")
        links.append(r.iloc[0])
    for i, l in enumerate(links):                                       # chain and summary must agree
        assert abs((rec[i] - rec[i + 1]) - l.recall_drop) < 1e-3, f"step {i + 1}: summary and chain differ"
    total = chain[chain.link.str.startswith("total")].iloc[0]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.6))
    cols = ["black", "0.35", "0.55", "#3aa35b", "#2a7ab9"]
    bars = ax.bar(range(len(rec)), rec, 0.6, color=cols)
    for b, v in zip(bars, rec):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v * 100:.0f} %", ha="center", fontsize=11)
    for i, l in enumerate(links):
        x = i + 0.5
        y = max(rec[i], rec[i + 1]) + 0.09
        ax.annotate("", xy=(i + 0.82, rec[i + 1] + 0.05), xytext=(i + 0.18, rec[i] + 0.05),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3))
        d = round(l.recall_drop * 100)
        ax.text(x, y, f"{COST[l.link.split(' (')[0]]}\n{'-' if d else ''}{d} pp\n"
                f"({l.ci95_low * 100:.0f} to {l.ci95_high * 100:.0f})", ha="center", va="bottom", fontsize=9,
                color="#c0392b")
    ax.set_xticks(range(len(rec)), [s[0] for s in STEPS], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("pedestrians found, 0 to 50 m")
    ax.set_title(f"Where the gap to Autoware goes ({a.tiling}, pedestrians): total {total.recall_drop * 100:.0f} "
                 f"percentage points ({total.ci95_low * 100:.0f} to {total.ci95_high * 100:.0f}) (MEASURED)",
                 fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, textwrap.fill(
        "Every bar at Autoware's false-positive rate (0.46 per image, thresholds chosen on these frames). pp = "
        "percentage points, in brackets the 95 % scene-bootstrap interval. 'Smaller model and its training' swaps "
        "architecture, size and training data at once. nuScenes mini. Source: M06 zoo/probes_chain_figure.py "
        "(numbers from probes_analyse.py)", 175), fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = os.path.join(FIG, f"probes_chain_{a.tiling}.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
