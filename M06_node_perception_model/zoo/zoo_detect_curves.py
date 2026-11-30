#!/usr/bin/env python3
"""
zoo_detect_curves.py -- recall-vs-pixels curves from the M06 data, in the format of M03's layout models (P2, P4).

Purpose: M03's requirement-driven layout (analytic/r1_requirement_layout.py) and its verdict use detection curves
         P(h) = pmax * sigmoid(a + b ln h), h = pedestrian box height in network pixels, fitted on YOLO11n int8 at a
         fixed score 0.25 (node) and YOLO11n float32 at 1280 px (conventional reference). M03's interim tests P2 and
         P4 ask for curves at the M06 operating point and against Autoware's own detector. This script fits, with
         M03's own fitter (common.fit_logistic) and M03's own selection rule (persons, visibility 4 = 80 to 100 %,
         box height <= 0.6 x and width <= 0.5 x the view in network pixels; tilings n1, n2, n3_o50, t116), on M06's
         detections:
           - node_y11n_fixed025: YOLO11n int8 at score >= 0.25, tile boxes pooled without cross-tile NMS as in M03
             (must reproduce M03's node curve: check);
           - node_y11n_eqfp: YOLO11n int8 at each tiling's equal-FP threshold (step 2);
           - node_st_eqfp: ST YOLOX-nano int8 (the deployable model) at 256 px, equal-FP thresholds;
           - conv_autoware: Autoware YOLOX-s+ 960 px at its deployed score > 0.35, pooled over the full image and
             the images downscaled to 0.48, 0.32 and 0.16 (one pipeline; pooling covers small pixel heights);
           - conv_autoware_full: the same on the full image only.
         Pixel height: node h x S / TILE_W (non-upsampled), Autoware h x 0.6, downscaled h x f. Matching greedy at
         IoU 0.3 (step 2). Thresholds of the equal-FP rows are chosen on the evaluation frames (P5); nuScenes mini;
         person only (M03's vehicle curves are not replaced).
Inputs:  M06 results/zoo_summary.csv; data/zoo_cache/*; data/baseline_cache/{gt.csv, autoware_dets.csv,
         autoware_dets_down_f*.csv}; M03 results/calibration/detect_model_nuscenes.json (check only).
Outputs: M06 results/detect_model_m06.json (same keys as M03's detect_model_*.json: a, b, pmax, h50, h90, n per
         curve); printed table with the M03 curve for comparison.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_detect_curves.py   (CPU, under 1 min)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo_analyse import AW, RES, ST, TILE_W, YN, configs, cross_tile_nms, hits, lab, load   # noqa: E402
from autoware_yolox_nuscenes import CACHE as BASE_CACHE, cm                                 # noqa: E402  (M03 common)

MAIN = ["n1", "n2", "n3_o50", "t116"]                    # M03 nuscenes_detectors_analyse.py MAIN
AW_SCALE = 0.6


def node_points(persons, d, size, til):
    """(h in network px, hit) for fully visible persons that fit in the node view (M03 rule)."""
    h = hits(persons, d, 0.3)
    s = size / TILE_W[til]
    view_h = 144 * size / 256 if til == "n1" else size                   # n1: whole image letterboxed (16:9)
    full = (persons.vis == 4).to_numpy()
    fits = full & (persons.h.to_numpy() * s <= 0.6 * view_h) & (persons.w.to_numpy() * s <= 0.5 * size)
    return persons.h.to_numpy()[fits] * s, h[fits]


def conv_points(persons, d, scale):
    h = hits(persons, d, 0.3)
    full = (persons.vis == 4).to_numpy()
    fits = full & (persons.h.to_numpy() <= 0.6 * 900) & (persons.w.to_numpy() <= 0.5 * 1600)   # image-relative rule
    return persons.h.to_numpy()[fits] * scale, h[fits]


def fit(points):
    hs, ys = zip(*points)
    return cm.fit_logistic(np.concatenate(hs), np.concatenate(ys))


def main():
    persons, aw, zoo, yn, _, _ = load()
    S = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    S = S[S.score != 0.5].set_index(["model", "size", "tiling"])
    pts = {k: [] for k in ("node_y11n_fixed025", "node_y11n_eqfp", "node_st_eqfp", "conv_autoware", "conv_autoware_full")}
    for model, size, til, d in configs(aw, zoo, yn):
        if model == AW or til not in MAIN:
            continue
        thr = float(S.loc[(model, size, til), "threshold_at_autoware_fp"])
        nms = (lambda x: x) if til == "n1" else cross_tile_nms
        if model == YN:
            pts["node_y11n_fixed025"].append(node_points(persons, d[d.score >= 0.25], size, til))  # M03: pooled, no NMS
            pts["node_y11n_eqfp"].append(node_points(persons, nms(d[d.score >= thr]), size, til))
        elif model == ST and size == 256:
            pts["node_st_eqfp"].append(node_points(persons, nms(d[d.score >= thr]), size, til))
    full = conv_points(persons, aw[aw.score > 0.35], AW_SCALE)
    pts["conv_autoware_full"].append(full)
    pts["conv_autoware"].append(full)
    for path in sorted(glob.glob(os.path.join(BASE_CACHE, "autoware_dets_down_f*.csv"))):
        f = float(os.path.basename(path)[len("autoware_dets_down_f"):-4])
        d = pd.read_csv(path)
        pts["conv_autoware"].append(conv_points(persons, d[(d.cls == lab.PEDESTRIAN) & (d.score > 0.35)], f))

    out = {k: {"person": fit(v)} for k, v in pts.items()}
    out["note"] = ("M06 curves for M03's layout models. nuScenes mini, persons with visibility 80 to 100 %, IoU 0.3, "
                   "M03 fit rule and fitter. eqfp = equal-FP thresholds of M06 step 2 (chosen on the evaluation frames, "
                   "P5). conv_autoware = Autoware YOLOX-s+ 960 px at > 0.35 on the full and downscaled images. "
                   "P = pmax * sigmoid(a + b ln h), h = box height in network pixels; h50 and h90 at 50 and 90 % of pmax.")
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "detect_model_m06.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    m03 = json.load(open(os.path.join(cm.ROOT, "results", "calibration", "detect_model_nuscenes.json")))
    for k in ("a", "b", "pmax", "n"):                                      # the reproduction check
        assert np.isclose(out["node_y11n_fixed025"]["person"][k], m03["person"][k], rtol=1e-6), f"M03 curve not reproduced: {k}"
    print("check: node_y11n_fixed025 reproduces M03's node curve (a, b, pmax, n)")
    rows = [dict(curve="M03 node (YOLO11n int8, 0.25)", **m03["person"]),
            dict(curve="M03 conv (YOLO11n fp32 1280)", **m03["conv"]["person"])]
    rows += [dict(curve=k, **v["person"]) for k, v in out.items() if k != "note"]
    T = pd.DataFrame(rows)
    for p in (0.5, 0.6):                                                   # absolute recall reached at which height
        T[f"h_abs_{p}"] = [np.exp((np.log(p / (r.pmax - p)) - r.a) / r.b) if r.pmax > p else np.nan
                           for r in T.itertuples()]
    pd.set_option("display.width", 200)
    print(T[["curve", "n", "pmax", "h50", "h90", "h_abs_0.5", "h_abs_0.6"]].round(2).to_string(index=False))
    print(f"written: {RES}/detect_model_m06.json")


if __name__ == "__main__":
    main()
