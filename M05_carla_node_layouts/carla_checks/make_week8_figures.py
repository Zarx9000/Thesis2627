#!/usr/bin/env python3
"""
make_week8_figures.py -- Graphs, tables and video copies that support the week-8 CARLA results (setups REF, C90, C).

Purpose: one folder with everything to show next to the written results.
Inputs:  runs/night1/<cell>/metrics.json          (Tier 1: range at first confirmed detection, 2 seeds)
         runs/night1/aeb/<cell>/<arm>/ via runs/night1/night1_summary.md (Tier 2: collision, impact speed)
         runs/baseline1c/coverage_by_phase.md      (Tier 3: pedestrian in Autoware's output, walking / standing)
         ../videos/                                (hard links made by make_video_index.py)
         ../placement/figures/layout_*.png, runs/night1/<cell>_s0/ saved frames (videos drawn again, see rerender)
Outputs: ../reports/week8_logbook/ (git-ignored): fig_*.png, tables.md, setups/*.png, videos/*.mp4
Usage:   python carla_checks/make_week8_figures.py        (venv of M03_offline_analysis)
"""
import json
import os
import re
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import render_scenario_video as R

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(STUDY, "reports", "week8_logbook")

# cell folder (without seed) -> label; the order is the order of the missions in the text
CELLS = [("S1_v_kmh50", "1a adult behind van\n50 km/h"),
         ("S1_childTrue_v_kmh50", "1b child behind van\n50 km/h"),
         ("S1_extra_m2.5_v_kmh30_vanFalse", "2 adult, no van\n30 km/h"),
         ("SFP_v_kmh50", "3 pedestrian from\nfar side, 50 km/h"),
         ("S2_v_kmh50", "4 cyclist from\nright, 50 km/h"),
         ("S2_farsideTrue_v_kmh50", "5 cyclist from\nleft, 50 km/h"),
         ("S10_v_kmh50", "6 stationary car\n50 km/h")]
# (label, arm name in metrics.json, arm name in the AEB table, colour)
ARMS = [("REF (6 cameras)", "REF_nuscenes_det1280", "REF_nuscenes", "#4c72b0"),
        ("C (25 nodes)", "C_mixed", "C_mixed", "#dd8452"),
        ("C90 (35 nodes)", "C90_mixed_native_sides", "C90_mixed_native_sides", "#55a868")]


def tier1():
    """{arm label: {cell: [range seed 0, range seed 1]}}; None = never confirmed."""
    res = {a[0]: {} for a in ARMS}
    for cell, _ in CELLS:
        for seed in (0, 1):
            d = json.load(open(os.path.join(RUNS, "night1", f"{cell}_s{seed}", "metrics.json")))
            for label, key, _, _ in ARMS:
                r = d["arms"][key]["target"]["range_at_confirm_m"]
                res[label].setdefault(cell, []).append(r)
    return res


def tier2():
    """{(cell with seed, arm): impact speed in km/h, or None when there was no collision}."""
    res = {}
    for line in open(os.path.join(RUNS, "night1", "night1_summary.md"), encoding="utf-8"):
        f = [x.strip() for x in line.split("|")]
        if len(f) > 5 and f[3] in ("True", "False"):
            res[(f[1], f[2])] = float(f[4]) if f[3] == "True" else None
    return res


def grouped_bars(ax, values, labels):
    """values: {arm label: [[seed 0, seed 1] per cell]}. Bar = mean of the two seeds, dots = the seeds."""
    x = np.arange(len(labels))
    for i, (arm, _, _, colour) in enumerate(ARMS):
        pos = x + (i - 1) * 0.27
        ax.bar(pos, [np.mean(v) for v in values[arm]], 0.26, label=arm, color=colour)
        for p, v in zip(pos, values[arm]):
            ax.plot([p] * len(v), v, "k.", ms=4)
    ax.set_xticks(x, labels, fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)


def fig_range(t1):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    grouped_bars(ax, {a[0]: [t1[a[0]][c] for c, _ in CELLS] for a in ARMS}, [lab for _, lab in CELLS])
    ax.set_ylabel("distance at first confirmed detection (m)")
    ax.set_title("Detection range, camera only (CARLA, YOLO11n). Bar: mean of 2 seeds, dots: seeds")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_1_detection_range.png"), dpi=150)


def fig_aeb(t2):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    values = {a[0]: [[t2[(f"{c}_s{s}", a[2])] or 0.0 for s in (0, 1)] for c, _ in CELLS] for a in ARMS}
    grouped_bars(ax, values, [f"{lab}" for _, lab in CELLS])
    ax.set_ylabel("impact speed (km/h), 0 = no collision")
    ax.set_title("Emergency braking test (shared AEB rule). Bar: mean of 2 seeds, dots: seeds")
    for i, (c, _) in enumerate(CELLS):
        for j, a in enumerate(ARMS):
            hits = sum(t2[(f"{c}_s{s}", a[2])] is not None for s in (0, 1))
            ax.text(i + (j - 1) * 0.27, max(values[a[0]][i]) + 1.0, f"{hits}/2", ha="center", fontsize=7)
    ax.set_ylim(0, 55)
    fig.text(0.99, 0.01, "n/2 = runs with a collision", ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_2_braking.png"), dpi=150)


def fig_autoware():
    """Sum the S1E repeats (3 runs per arm) from coverage_by_phase.md."""
    counts = {"REFreal": [[0, 0], [0, 0]], "NOCAM": [[0, 0], [0, 0]]}          # [walking, standing ahead] x [found, n]
    for line in open(os.path.join(RUNS, "baseline1c", "coverage_by_phase.md"), encoding="utf-8"):
        m = re.match(r"\| b2_S1E_(REFreal|NOCAM)_r\d \| (\d+)/(\d+) .*?\| (\d+)/(\d+) ", line)
        if m:
            g = [int(v) for v in m.groups()[1:]]
            for k in (0, 1):
                counts[m[1]][k][0] += g[2 * k]
                counts[m[1]][k][1] += g[2 * k + 1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (arm, label, colour) in enumerate([("REFreal", "6 cameras + LiDAR + radar", "#4c72b0"),
                                              ("NOCAM", "LiDAR + radar only", "#999999")]):
        for k in (0, 1):
            found, n = counts[arm][k]
            p = k + (i - 0.5) * 0.36
            ax.bar(p, found / n, 0.34, color=colour, label=label if k == 0 else None)
            ax.text(p, found / n + 0.02, f"{found}/{n}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], ["pedestrian walking", "pedestrian standing at the far kerb\n(still ahead of the car)"])
    ax.set_ylabel("share of samples with the pedestrian in Autoware's output")
    ax.set_ylim(0, 1.25)
    ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.set_title("Full Autoware, scenario 2, 30 km/h, 3 runs per setup", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_3_autoware_pedestrian.png"), dpi=150)


def tables(t1, t2):
    names = " | ".join(a[0] for a in ARMS)
    rows = [lab.replace("\n", " ") for _, lab in CELLS]
    out = ["# Tables (MEASURED in CARLA, seed 0 / seed 1)", "", "## Detection range at first confirmation (m)", "",
           f"| Scenario | {names} |", "|---|---|---|---|"]
    for (c, _), name in zip(CELLS, rows):
        out.append(f"| {name} | " + " | ".join(" / ".join(f"{v:.1f}" for v in t1[a[0]][c]) for a in ARMS) + " |")
    out += ["", "## Emergency braking (stop = no collision, hit = impact speed in km/h)", "",
            f"| Scenario | {names} |", "|---|---|---|---|"]
    for (c, _), name in zip(CELLS, rows):
        cells = []
        for a in ARMS:
            v = [t2[(f"{c}_s{s}", a[2])] for s in (0, 1)]
            cells.append(" / ".join("stop" if x is None else f"hit {x:.0f}" for x in v))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")


def rerender():
    """Range videos of scenarios 3, 4 and 5: the night-1 files were drawn before the class-group fix (pedestrian and
    cyclist matched as 'vehicle'), so they are drawn again from the saved frames. No CARLA or GPU needed."""
    for n, cell in [("3", "SFP_v_kmh50"), ("4", "S2_v_kmh50"), ("5", "S2_farsideTrue_v_kmh50")]:
        ep = os.path.join(RUNS, "night1", f"{cell}_s0")
        arms, met = R.load_episode(ep)
        end = max(a["meta"]["duration_s"] for a in arms)
        ev = [met["first_physical_visibility_t"]]
        ev += [v["target"]["first_confirm_t"] for v in met["arms"].values() if v["target"]["first_confirm_t"] is not None]
        R.render(ep, os.path.join(OUT, "videos", f"range_{n}_{cell}.mp4"), max(0.0, min(ev) - 2.0),
                 min(end, max(ev) + 2.0), arms, met, end)


def copy_files():
    """Videos (seed 0) and layout drawings under readable names."""
    videos = []
    for n, cell in [("1a", "S1_v_kmh50"), ("1b", "S1_childTrue_v_kmh50"), ("2", "S1_extra_m2.5_v_kmh30_vanFalse"),
                    ("3", "SFP_v_kmh50"), ("4", "S2_v_kmh50"), ("5", "S2_farsideTrue_v_kmh50"), ("6", "S10_v_kmh50")]:
        videos.append((f"1_open_loop_perception/night1/{cell}_s0_highlight.mp4", f"range_{n}_{cell}.mp4"))
        videos.append((f"2_braking_aeb/night1/{cell}_s0.mp4", f"braking_{n}_{cell}.mp4"))
    videos += [("3_autoware_driving/comparisons/b2_S1E_r1_REF_vs_NOCAM_bev.mp4", "autoware_2_cameras_vs_lidar_only.mp4"),
               ("3_autoware_driving/comparisons/b1_SFP_REF_vs_NOCAM_bev.mp4", "autoware_3_cameras_vs_lidar_only.mp4")]
    os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "setups"), exist_ok=True)
    for src, dst in videos:
        if not dst.startswith(("range_3", "range_4", "range_5")):        # those three are rendered again below
            shutil.copy2(os.path.join(STUDY, "videos", src), os.path.join(OUT, "videos", dst))
    rerender()
    for name in ("REF_nuscenes", "C_mixed", "C90_mixed_native_sides"):
        shutil.copy2(os.path.join(STUDY, "placement", "figures", f"layout_{name}.png"), os.path.join(OUT, "setups"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t1, t2 = tier1(), tier2()
    fig_range(t1)
    fig_aeb(t2)
    fig_autoware()
    tables(t1, t2)
    copy_files()
    print(open(os.path.join(OUT, "tables.md"), encoding="utf-8").read())
    print("written to", OUT)
