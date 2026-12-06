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
Outputs: M06 results/downscaled_by_group.csv (group, setup, factor, threshold, fp_per_image, recall; MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/downscaled_by_group.py
         CPU, under 1 min.
"""
import json
import os
import sys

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


if __name__ == "__main__":
    main()
