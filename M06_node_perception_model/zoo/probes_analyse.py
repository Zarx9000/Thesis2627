#!/usr/bin/env python3
"""
probes_analyse.py -- splits the node "model" gap into network input size, capacity and training, and quantisation.

Purpose: step 2 rule (pedestrians 0 to 50 m, visibility >= 2, IoU 0.3; each detector at the lowest threshold whose FP
         per camera image after cross-tile NMS does not exceed Autoware's at 0.35), on the tilings n1, n3_o50, t116 at
         256 px. Chain for each tiling, from Autoware to the node:
           Autoware full image (960 px input)
           -> Autoware on the image downscaled to the node's pixel scale (960 px input, upsampled): pixel information
              (n3_o50 0.48, n1 0.16; t116 has scale 1.0, so the full image is its reference)
           -> Autoware on the 256 px node tiles at native size (probes_nuscenes.py --autoware-tiles): network input
           -> YOLO11n FP32 on the same tiles (--y11n-fp32): capacity and training data of a nano COCO model
           -> YOLO11n int8 (step 2 cache): quantisation.
         The network-input link also carries the FP cost of tiling: on several tiles per camera the equal-FP rule
         forces a stricter threshold. For t116 (tile scale 1.0, no downscaled run) the first link runs from the full
         image straight to the tiles and mixes tiling, input size and more pixels.
         Each link is a paired difference with a scene-bootstrap 95 % interval (zoo_analyse.scene_bootstrap, 2,000
         draws, thresholds fixed). Thresholds chosen on the evaluation frames (P5); nuScenes mini; Autoware on tiles
         runs in a 3 x 3 mosaic (see probes_nuscenes.py); Autoware is a different architecture and training set, so
         "input size" and "capacity and training" are the parts this chain attributes, not pure causes.
Inputs:  M06 data/zoo_cache/{aw_tiles_dets.csv, y11n_fp32_dets.csv, y11n_int8_dets.csv}, data/baseline_cache/{gt.csv,
         autoware_dets.csv, autoware_dets_down_f*.csv}, results/zoo_summary.csv.
Outputs: M06 results/probes_summary.csv (detector, tiling, threshold, FP reached, recall) and
         results/probes_chain.csv (link, value, 95 % interval). Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/probes_analyse.py   (CPU, about 25 s, MEASURED)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json                                                                                  # noqa: E402

from zoo_analyse import (AW, RES, TILING_NAMES, cross_tile_nms, curve, hits, lab, load,     # noqa: E402
                         scene_bootstrap)
from zoo_fp_budget import at_fp_strict                                                       # noqa: E402
from zoo_nuscenes import CACHE                                                               # noqa: E402
from autoware_yolox_nuscenes import CACHE as BASE_CACHE                                      # noqa: E402

TILS = ["n1", "n3_o50", "t116"]
DOWN = {"n3_o50": "0.480", "n1": "0.160", "t116": None}                    # image factor equal to the tile scale


def main():
    persons, aw, _, _, _, n_img = load()
    S = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    aw_fp = float(S[S.model == AW].fp_per_image.iloc[0])
    near = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    log = json.load(open(os.path.join(CACHE, "probes_run_log.json")))
    for f in ("aw_tiles_dets.csv", "y11n_fp32_dets.csv"):
        if log.get(f, {}).get("images") != n_img:
            raise SystemExit(f"{f}: run log covers {log.get(f, {}).get('images')} images, the baseline {n_img}")
    tiles = {"Autoware on 256 px tiles": pd.read_csv(os.path.join(CACHE, "aw_tiles_dets.csv")),
             "YOLO11n FP32": pd.read_csv(os.path.join(CACHE, "y11n_fp32_dets.csv")),
             "YOLO11n int8": pd.read_csv(os.path.join(CACHE, "y11n_int8_dets.csv"))}

    rows, hit_sets = [], {}

    def add(name, til, d, nms):
        dn = cross_tile_nms(d) if nms else d
        sc, rec, fp, _ = curve(persons, dn, n_img)
        r, thr, fp_eq = at_fp_strict(sc, rec, fp, aw_fp)
        h = hits(persons, dn[dn.score >= thr] if thr is not None else dn.iloc[:0], 0.3)[near]
        hit_sets[f"{name}|{til}"] = h
        rows.append(dict(detector=name, tiling=til, threshold=thr, fp_per_image=fp_eq, recall_0_50=float(h.mean())))

    aw_full = aw[aw.score > 0.35]
    hit_sets["Autoware full|full"] = hits(persons, aw_full, 0.3)[near]
    rows.append(dict(detector="Autoware full", tiling="full", threshold=0.35, fp_per_image=aw_fp,
                     recall_0_50=float(hit_sets["Autoware full|full"].mean())))
    for til in TILS:
        if DOWN[til]:
            d = pd.read_csv(os.path.join(BASE_CACHE, f"autoware_dets_down_f{DOWN[til]}.csv"))
            add("Autoware downscaled", til, d[d.cls == lab.PEDESTRIAN][["img", "x", "y", "w", "h", "score"]], False)
        for name, cache in tiles.items():
            d = cache[(cache["size"] == 256) & (cache.til == TILING_NAMES.index(til))]
            add(name, til, d, til != "n1")
    R = pd.DataFrame(rows)

    links, chains = [], []
    for til in TILS:
        start = f"Autoware downscaled|{til}" if DOWN[til] else "Autoware full|full"
        first = ("network input (960 upsampled -> 256 native)" if DOWN[til] else
                 "tiling and network input (full image -> 256 px native tiles; tiles have more pixels than 0.6 x)")
        chain = ([("pixel information", "Autoware full|full", start)] if DOWN[til] else []) + [
            (first, start, f"Autoware on 256 px tiles|{til}"),
            ("capacity and training (Autoware -> YOLO11n FP32)", f"Autoware on 256 px tiles|{til}", f"YOLO11n FP32|{til}"),
            ("quantisation (FP32 -> int8)", f"YOLO11n FP32|{til}", f"YOLO11n int8|{til}"),
            ("total (Autoware full -> YOLO11n int8)", "Autoware full|full", f"YOLO11n int8|{til}")]
        chains += [(til, label, a, b) for label, a, b in chain]
    B, _ = scene_bootstrap(persons, hit_sets, [(a, b) for _, _, a, b in chains])   # one call: tables loaded once
    for til, label, a, b in chains:
        q = B[B.quantity == f"difference {a} minus {b}"].iloc[0]
        links.append(dict(tiling=til, link=label, from_=a, to=b, recall_drop=q.value, ci95_low=q.ci95_low,
                          ci95_high=q.ci95_high))
    L = pd.DataFrame(links).rename(columns={"from_": "from"})
    os.makedirs(RES, exist_ok=True)
    R.round(4).to_csv(os.path.join(RES, "probes_summary.csv"), index=False)
    L.round(4).to_csv(os.path.join(RES, "probes_chain.csv"), index=False)
    pd.set_option("display.width", 220)
    print("Recall 0 to 50 m at Autoware's FP per camera image (MEASURED):")
    print(R.round(3).to_string(index=False))
    print("\nChain of recall drops (positive = recall lost on that link; scene bootstrap 95 %):")
    print(L[["tiling", "link", "recall_drop", "ci95_low", "ci95_high"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
