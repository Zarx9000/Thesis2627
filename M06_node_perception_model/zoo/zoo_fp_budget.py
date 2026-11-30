#!/usr/bin/env python3
"""
zoo_fp_budget.py -- node recall and plateau at an equal false-positive budget PER VEHICLE, not per camera image.

Purpose: step 2 and M03's p2_curve_swap.py hold false positives (FP) per camera image at Autoware's level, so a layout
         of N independent nodes produces about N / 6 times the rig's FP. Here the budget is per vehicle frame:
             rig   B = 6 cameras x Autoware's FP per image at its deployed 0.35 (step 2, zoo_summary.csv)   (DERIVED)
             node  each of N nodes may produce B / N FP per frame.
         A node is one tile of an M03 tiling (n1, n2, n3_o50, t116 at 256 px). FP per node = FP boxes of the pooled
         tile boxes (no cross-tile NMS: nodes are independent sensors) per image, divided by the tiles per camera; a
         box is FP if it overlaps no labelled person of any visibility at IoU >= 0.3 (step 2 rule). For each N on a
         grid (6, 10 to 48 in steps of 2, 64, 96), every tiling gets the lowest score threshold whose FP per node is
         <= B / N, whatever its own node count per vehicle (n1 has 6 nodes, t116 72): the tilings only sample pixel
         heights for one curve that stands for an N-node layout (fixed-point design, checked in M03); at that
         threshold: pedestrian recall 0 to 50 m (visibility >= 2) and the recall-vs-pixels curve refitted with M03's
         rule (zoo_detect_curves.py), whose plateau is what decision D4 compares with the rig target (0.73 to 0.76,
         DERIVED from MEASURED fits in M03 results/analytic/p2_rig_recall.csv). When no threshold meets the budget,
         the node keeps no detections (recall 0).
         Node models: YOLO11n int8 (best, emulated) and ST YOLOX-nano int8 256 px (deployable).
         Limits: thresholds chosen on the evaluation frames (P5); nuScenes mini; tiles of nuScenes cameras stand in for
         nodes with their own optics (ASSUMED transferable FP rate per node); duplicate detections and tile-edge
         fragments on a labelled person are not FP here (the central merger is assumed to fuse them), which favours the
         node, while an FP box seen by two overlapping tiles counts twice, which is conservative; the rig's boxes went
         through Autoware's NMS, the node's through none. The per-camera rule of step 2 uses cross-tile NMS, which is
         one reason its plateau (0.67) is lower than the plateaus here.
Inputs:  M06 results/zoo_summary.csv, data/zoo_cache/{y11n_int8_dets.csv, st_yoloxn_dets.csv}, data/baseline_cache/gt.csv.
Outputs: M06 results/zoo_fp_budget.csv (model, N, tiling, budget per node, threshold, FP reached, recall 0 to 50 m) and
         results/zoo_fp_budget_plateau.csv (model, N, plateau and h at absolute recall 0.5 of the refitted curve, pooled
         over the four tilings as in zoo_detect_curves.py, with the curve parameters a, b used by M03
         analytic/p2_curve_swap.py for the layout consistency check). Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_fp_budget.py   (CPU, about 1 min, MEASURED)
"""
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo_analyse import AW, RES, ST, YN, at_fp, configs, curve, load         # noqa: E402
from zoo_detect_curves import MAIN, fit, node_points                         # noqa: E402
from nuscenes_detectors import TILINGS                                       # noqa: E402  (M03)

CAMERAS = 6
NODE_COUNTS = (6, *range(10, 50, 2), 64, 96)            # grid for the layout consistency check in M03 p2_curve_swap
TILES = {"n1": 1, **{k: v[1] for k, v in TILINGS.items()}}


def at_fp_strict(sc, rec, fp, target):
    """zoo_analyse.at_fp, but when even the top-scoring tie group exceeds the budget, no detection is kept:
    returns (0.0, None, 0.0) instead of a threshold at the top score."""
    if len(sc) and not (np.append(sc[:-1] > sc[1:], True) & (fp <= target)).any():
        return 0.0, None, 0.0
    return at_fp(sc, rec, fp, target)


def main():
    persons, aw, zoo, yn, _, n_img = load()
    S = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    aw_fp = float(S[(S.model == AW)].fp_per_image.iloc[0])
    budget = CAMERAS * aw_fp
    near = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    print(f"rig FP per vehicle frame: {CAMERAS} x {aw_fp:.4f} = {budget:.3f} (DERIVED)")

    cfgs = {(m, til): d for m, size, til, d in configs(aw, zoo, yn)
            if til in MAIN and ((m == YN) or (m == ST and size == 256))}
    curves = {k: curve(persons, d, n_img) for k, d in cfgs.items()}     # pooled tile boxes, no cross-tile NMS
    rows, plateau = [], []
    for model in (YN, ST):
        for N in NODE_COUNTS:
            pts = []
            for til in MAIN:
                sc, rec, fp, _ = curves[(model, til)]
                fp_node = fp / TILES[til]
                r, thr, fp_reached = at_fp_strict(sc, rec, fp_node, budget / N)
                rows.append(dict(model=model, nodes=N, tiling=til, budget_per_node=budget / N, threshold=thr,
                                 fp_per_node=fp_reached, fp_per_vehicle=fp_reached * N, recall_0_50=r))
                d = cfgs[(model, til)]
                pts.append(node_points(persons, d[d.score >= thr] if thr is not None else d.iloc[:0], 256, til))
            m = fit(pts)
            assert m["b"] > 0, f"degenerate fit (b <= 0) for {model}, N = {N}"
            h05 = (math.exp((math.log(0.5 / (m["pmax"] - 0.5)) - m["a"]) / m["b"]) if m["pmax"] > 0.5 else None)
            plateau.append(dict(model=model, nodes=N, budget_per_node=budget / N, plateau=m["pmax"], h50=m["h50"],
                                h90=m["h90"], h_abs_05=h05, n=m["n"], a=m["a"], b=m["b"]))
    R, P = pd.DataFrame(rows), pd.DataFrame(plateau)
    os.makedirs(RES, exist_ok=True)
    R.round(4).to_csv(os.path.join(RES, "zoo_fp_budget.csv"), index=False)
    P.to_csv(os.path.join(RES, "zoo_fp_budget_plateau.csv"), index=False, float_format="%.6f")   # a, b used by M03
    pd.set_option("display.width", 220)
    print("\nPer tiling, threshold for an equal FP budget per vehicle (MEASURED; budget DERIVED):")
    print(R.round(3).to_string(index=False))
    print("\nRefitted curve (M03 rule, four tilings pooled) at that budget:")
    print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
