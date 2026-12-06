#!/usr/bin/env python3
"""
node_setups_distance_figure.py -- recall against distance for all four node setups next to Autoware and YOLO11n on the
full image, at equal false positives, within the nuScenes benchmark ranges.

Purpose: the step 1 figure (autoware_yolox_analyse.py) shows only the two extreme setups n1 and t116, runs to 100 m
         and uses each detector's default threshold. This figure shows n1, n2, n3_o50 and t116 (YOLO11n int8 on the
         256 px node tiles) and YOLO11n at 1280 px on the full image, each at the equal-false-positive point of step 2:
         the lowest score threshold whose false positives per camera image do not exceed Autoware's at its deployed
         > 0.35, per group (pedestrians, vehicles). Node boxes go through cross-tile NMS first (as step 2,
         zoo_analyse.cross_tile_nms); a false positive is a box that overlaps no label of its group at IoU >= 0.3.
         Thresholds are chosen on the evaluation frames (P5). Recall: IoU 0.3, visibility >= 2, per distance bin,
         plotted within the nuScenes detection benchmark range (40 m pedestrians, 50 m vehicles; devkit
         detection_cvpr_2019.json). Checks: pedestrian recall 0 to 50 m reproduces step 2 (results/zoo_summary.csv)
         for the nodes and reference_detectors.csv for YOLO11n full image.
Inputs:  M06 data/baseline_cache/{gt.csv, autoware_dets.csv, run_log.json, yolo_full_dets.csv};
         data/zoo_cache/{y11n_int8_dets.csv (persons, zoo_nuscenes.py --yolo11n), y11n_int8_vehicle_dets.csv
         (node_vehicle_dets.py)}; results/{zoo_summary.csv, reference_detectors.csv} (checks).
Outputs: M06 figures/node_setups_recall_vs_distance.png; results/node_setups_recall_vs_distance.csv (group, dist_bin, n,
         recall per detector) and node_setups_equal_fp_thresholds.csv (threshold and FP per image reached; MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/node_setups_distance_figure.py
         CPU, about 1 min (MEASURED). The FP reached can stay below the target where the next threshold step would
         exceed it (step 2 rule): those recalls are lower bounds (thresholds and FP in the CSV).
"""
import json
import os
import sys
import textwrap

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(STUDY, "zoo"))
from autoware_yolox_nuscenes import CACHE, DET_GROUP, GROUP_ID          # noqa: E402  (step 1; sets M03 paths)
from autoware_yolox_analyse import BINS, GNAME                          # noqa: E402  (step 1)
from nuscenes_detectors import TILING_NAMES                             # noqa: E402  (M03)
from zoo_analyse import YN, at_fp, cross_tile_nms, curve, det_table, hits   # noqa: E402  (step 2)
from zoo_nuscenes import CACHE as ZOO_CACHE                             # noqa: E402

RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
BENCH = {"person": 40, "vehicle": 50}                                  # nuScenes devkit class_range
AWL = "Autoware YOLOX-s+ 960 px (full image)"
FULL = "YOLO11n 1280 px (full image)"
NODES = [("n1: 1 node per camera (4.0 px/deg)", "n1", "#e8743b", "^"),
         ("n2: 3 nodes per camera (7.9 px/deg)", "n2", "#f2b134", "v"),
         ("n3_o50: 5 nodes per camera (11.9 px/deg)", "n3_o50", "#3aa35b", "o"),
         ("t116: 12 nodes per camera (24.8 px/deg)", "t116", "#2a7ab9", "D")]


def main():
    gt = pd.read_csv(os.path.join(CACHE, "gt.csv"))
    with open(os.path.join(CACHE, "run_log.json")) as f:
        n_img = int(json.load(f)["images"])
    for log in ("y11n_run_log.json", "y11n_vehicle_run_log.json"):     # node caches must cover the same images
        with open(os.path.join(ZOO_CACHE, log)) as f:
            if int(json.load(f)["images"]) != n_img:
                raise SystemExit(f"{log}: image count differs from step 1 ({n_img}); rerun the node cache")
    aw = pd.read_csv(os.path.join(CACHE, "autoware_dets.csv"))
    aw = aw[aw.cls.isin(list(DET_GROUP))].assign(group=lambda d: d.cls.map(lambda c: GROUP_ID[DET_GROUP[c]]))
    full = pd.read_csv(os.path.join(CACHE, "yolo_full_dets.csv"))
    full = full[full.model == "yolo11n"]
    node = {0: pd.read_csv(os.path.join(ZOO_CACHE, "y11n_int8_dets.csv")),
            1: pd.read_csv(os.path.join(ZOO_CACHE, "y11n_int8_vehicle_dets.csv"))}

    rows, thr_rows, tot = [], [], {}
    for gid, gname in GNAME.items():
        labels = gt[gt.group == gid].reset_index(drop=True)
        tgt = (labels.vis >= 2).to_numpy()
        aw_g = aw[(aw.group == gid) & (aw.score > 0.35)]
        t, _ = det_table(labels, aw_g)
        fp_target = float((1 - t[:, 2]).sum() / n_img)
        hit = {AWL: hits(labels, aw_g, 0.3)}
        thr_rows.append(dict(group=gname, detector=AWL, threshold=0.35, fp_per_image=fp_target))
        cands = [(FULL, full[full.group == gid])]
        cands += [(lab, cross_tile_nms(node[gid][(node[gid]["size"] == 256) & (node[gid].til == TILING_NAMES.index(til))]))
                  for lab, til, _, _ in NODES]
        for lab, d in cands:
            sc, rec, fp, _ = curve(labels, d, n_img)
            r_eq, thr, fp_eq = at_fp(sc, rec, fp, fp_target)
            if thr is None or (fp_eq == 0.0 and r_eq == 0.0):   # no detections, or none within the FP target
                raise SystemExit(f"{lab} {gname}: no operating point at {fp_target:.3f} FP per image")
            hit[lab] = hits(labels, d[d.score >= thr], 0.3)
            near = tgt & (labels.dist_m <= 50).to_numpy()
            assert abs(hit[lab][near].mean() - r_eq) < 1e-9, f"{lab} {gname}: curve and direct matching differ"
            thr_rows.append(dict(group=gname, detector=lab, threshold=thr, fp_per_image=fp_eq))
        L = labels[tgt].assign(bin=pd.cut(labels.dist_m[tgt], BINS))
        for lab in hit:
            L[lab] = hit[lab][tgt]
        for b, d in L.groupby("bin", observed=False):
            rows.append(dict(group=gname, dist_bin=str(b), hi=b.right, n=len(d), **{lab: d[lab].mean() for lab in hit}))
        tot[gname] = {lab: L[L.dist_m <= 50][lab].mean() for lab in hit}
    R, T = pd.DataFrame(rows), pd.DataFrame(thr_rows)

    zs = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    for lab, til, _, _ in NODES:
        ref = zs[(zs.model == YN) & (zs["size"] == 256) & (zs.tiling == til)].recall_at_autoware_fp.iloc[0]
        assert abs(tot["person"][lab] - ref) < 1e-3, f"{lab}: {tot['person'][lab]:.4f} vs step 2 {ref:.4f}"
    rd = pd.read_csv(os.path.join(RES, "reference_detectors.csv")).set_index(["group", "detector"])
    for gname in GNAME.values():
        assert abs(tot[gname][FULL] - rd.loc[(gname, "YOLO11n (COCO)"), "recall_equal_fp"]) < 1e-3
        assert abs(tot[gname][AWL] - rd.loc[(gname, "Autoware YOLOX-s+"), "recall_equal_fp"]) < 1e-3
    print("node pedestrian recalls reproduce zoo_summary.csv; full-image rows reproduce reference_detectors.csv")
    R.drop(columns="hi").to_csv(os.path.join(RES, "node_setups_recall_vs_distance.csv"), index=False,
                                float_format="%.4f")
    T.to_csv(os.path.join(RES, "node_setups_equal_fp_thresholds.csv"), index=False, float_format="%.4f")
    print(T.round(3).to_string(index=False))
    print(pd.DataFrame(tot).round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True, gridspec_kw=dict(width_ratios=[4, 5]))
    for ax, gname in zip(axes, ("person", "vehicle")):
        d = R[(R.group == gname) & (R.hi <= BENCH[gname])]
        x = [(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:]) if hi <= BENCH[gname]]
        ax.plot(x, d[AWL], "-o", color="black", lw=2.2, label=AWL, zorder=4)
        ax.plot(x, d[FULL], "--s", color="0.4", lw=1.6, label=FULL)
        for lab, _, col, mk in NODES:
            ax.plot(x, d[lab], "-", marker=mk, color=col, lw=1.6, label=lab)
        fp = T[(T.group == gname) & (T.detector == AWL)].fp_per_image.iloc[0]
        lo = T[T.group == gname].fp_per_image.min()
        ax.set_title(f"{'pedestrians' if gname == 'person' else 'vehicles'}, at most {fp:.2f} false positives per image "
                     f"(reached {lo:.2f} to {fp:.2f})\n"
                     f"(n per bin: {', '.join(map(str, d.n))})", fontsize=11)
        ax.set_xlim(0, BENCH[gname])
        ax.set_xticks(range(0, BENCH[gname] + 1, 10))
        ax.set_xlabel("distance to the camera (m)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recall (IoU 0.3, visibility >= 40 %)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.05))
    fig.suptitle("Node setups (YOLO11n int8, 256 px tiles) against Autoware and YOLO11n on the full image, "
                 "at equal false positives (MEASURED)", fontsize=12)
    fig.text(0.01, 0.005, textwrap.fill(
        "Every detector's threshold set so it makes as many false boxes per camera image as Autoware at > 0.35 "
        "(chosen on these frames); where a setup stays below that count (n1 most) its recall is a lower bound. "
        "Node boxes after cross-tile NMS. Within the nuScenes benchmark ranges "
        "(pedestrians 40 m, vehicles 50 m). nuScenes mini. Source: M06 baseline/node_setups_distance_figure.py", 190),
        fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    path = os.path.join(FIG, "node_setups_recall_vs_distance.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
