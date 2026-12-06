#!/usr/bin/env python3
"""
downscaled_by_group.py -- Autoware on images shrunk to a node's pixel scale: recall for pedestrians AND vehicles.

Purpose: zoo_pixel_height.py uses the downscaled Autoware runs (autoware_yolox_downscaled.py) for pedestrians only.
         The caches hold all Autoware classes, so this gives the same resolution test per group: recall 0 to 50 m
         (IoU 0.3, visibility >= 2) at the equal-false-positive point of step 2 (lowest threshold whose FP per image
         does not exceed Autoware's on the full image at > 0.35, per group; threshold chosen on the evaluation frames).
         Factors 0.48 / 0.32 / 0.16 = pixel scale of n3_o50 / n2 / n1 at 256 px. The pedestrian rows are asserted to
         reproduce results/zoo_pixel_height_gap.csv (autoware_downscaled).
Inputs:  M06 data/baseline_cache/{gt.csv, run_log.json, autoware_dets.csv, autoware_dets_down_f*.csv};
         results/zoo_pixel_height_gap.csv (check).
Outputs: M06 results/downscaled_by_group.csv (group, setup, factor, threshold, fp_per_image, recall; MEASURED);
         figures/downscaled_by_group.png (bars per setup, plus the native-tile probe from results/probes_summary.csv).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/downscaled_by_group.py
         CPU, under 1 min.
"""
import json
import os
import sys
import textwrap

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(STUDY, "zoo"))
from autoware_yolox_nuscenes import CACHE, DET_GROUP, GROUP_ID          # noqa: E402  (step 1; sets M03 paths)
from zoo_analyse import at_fp, curve, det_table, hits                   # noqa: E402  (step 2)

SETUPS = [("n3_o50", "0.480"), ("n2", "0.320"), ("n1", "0.160")]


def grouped(df):
    d = df[df.cls.isin(list(DET_GROUP))].copy()
    d["group"] = d.cls.map(lambda c: GROUP_ID[DET_GROUP[c]])
    return d


def main():
    gt = pd.read_csv(os.path.join(CACHE, "gt.csv"))
    with open(os.path.join(CACHE, "run_log.json")) as f:
        n_img = int(json.load(f)["images"])
    full = grouped(pd.read_csv(os.path.join(CACHE, "autoware_dets.csv")))
    down = {s: grouped(pd.read_csv(os.path.join(CACHE, f"autoware_dets_down_f{f}.csv"))) for s, f in SETUPS}
    rows = []
    for gid, gname in ((0, "person"), (1, "vehicle")):
        labels = gt[gt.group == gid].reset_index(drop=True)
        tgt = ((labels.vis >= 2) & (labels.dist_m <= 50)).to_numpy()
        a = full[(full.group == gid) & (full.score > 0.35)]
        t, _ = det_table(labels, a)
        fp_target = float((1 - t[:, 2]).sum() / n_img)
        rows.append(dict(group=gname, setup="full image", factor=1.0, threshold=0.35, fp_per_image=fp_target,
                         recall=hits(labels, a, 0.3)[tgt].mean()))
        for s, f in SETUPS:
            d = down[s][down[s].group == gid]
            sc, rec, fp, _ = curve(labels, d, n_img)
            r, thr, fp_eq = at_fp(sc, rec, fp, fp_target)
            if thr is None:
                raise SystemExit(f"{gname} {s}: no detections")
            rows.append(dict(group=gname, setup=s, factor=float(f), threshold=thr, fp_per_image=fp_eq, recall=r))
    R = pd.DataFrame(rows)
    ref = pd.read_csv(os.path.join(STUDY, "results", "zoo_pixel_height_gap.csv")).set_index("tiling").autoware_downscaled
    for s, _ in SETUPS:
        mine = R[(R.group == "person") & (R.setup == s)].recall.iloc[0]
        assert abs(mine - ref[s]) < 1e-3, f"{s}: {mine:.4f} vs zoo_pixel_height_gap.csv {ref[s]:.4f}"
    print("pedestrian rows reproduce zoo_pixel_height_gap.csv")
    R.to_csv(os.path.join(STUDY, "results", "downscaled_by_group.csv"), index=False, float_format="%.4f")
    print(R.round(3).to_string(index=False))

    # figure: grouped bars per setup, plus Autoware on the native 256 px n3_o50 tiles (probe, pedestrians only)
    pr = pd.read_csv(os.path.join(STUDY, "results", "probes_summary.csv"))
    tiles = float(pr[(pr.detector == "Autoware on 256 px tiles") & (pr.tiling == "n3_o50")].recall_0_50.iloc[0])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names = ["full image", "n3_o50\n(5 nodes per camera)", "n2\n(3 nodes per camera)", "n1\n(1 node per camera)"]
    keys = ["full image", "n3_o50", "n2", "n1"]
    x = np.array([0.0, 1.0, 2.6, 3.6])                                  # gap after n3_o50 for the tile bar
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for off, (gname, col, lab) in zip((-0.2, 0.2), (("person", "#3aa35b", "pedestrians"),
                                                    ("vehicle", "#2a7ab9", "vehicles"))):
        v = [R[(R.group == gname) & (R.setup == k)].recall.iloc[0] for k in keys]
        bars = ax.bar(x + off, v, 0.38, color=col, label=lab)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val * 100:.0f} %", ha="center", fontsize=10)
    bx = 1.8
    ax.bar(bx, tiles, 0.38, facecolor="white", edgecolor="#3aa35b", hatch="//", lw=1.5,
           label="pedestrians, n3_o50 tiles at their own 256 px (no enlarging)")
    ax.text(bx, tiles + 0.015, f"{tiles * 100:.0f} %", ha="center", fontsize=10)
    ax.set_xticks(list(x) + [bx], names + ["n3_o50 tiles\nat 256 px"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("recall 0 to 50 m (IoU 0.3, visibility >= 40 %)")
    ax.set_title("Autoware with the pixel information of a node, at equal false positives (MEASURED)", fontsize=12)
    ax.legend(loc="upper center", ncol=3, fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, textwrap.fill("Image shrunk to the node's pixel scale (x0.48 / x0.32 / x0.16) and enlarged "
             "again by Autoware's preprocessing; hatched: n3_o50 tiles fed at 256 px without enlarging (pedestrians "
             "only). nuScenes mini. Source: M06 baseline/downscaled_by_group.py", 170), fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = os.path.join(STUDY, "figures", "downscaled_by_group.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
