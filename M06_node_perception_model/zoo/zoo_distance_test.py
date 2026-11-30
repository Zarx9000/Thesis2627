#!/usr/bin/env python3
"""
zoo_distance_test.py -- at the same pixel height, are far pedestrians detected less often? Distance separated from tiling.

Purpose: the pixel-height analysis (zoo_pixel_height.py) found that, at one fixed score, YOLO11n recall in the same
         pixel-height bin is lower on tilings whose pedestrians are farther away (n1 vs t116), but tiling, thresholds
         and distance changed together. Two tests hold everything but distance fixed:
           A. One pipeline, one threshold, no tiles: Autoware's YOLOX-s+ on the full image at four scales (1.0 and the
              downscaled 0.48, 0.32, 0.16), all at its deployed score 0.35. In one pixel-height bin a smaller scale
              means a nearer pedestrian. Per bin: recall and median distance per scale, and the paired scene-bootstrap
              difference of recall between the largest scale (farthest pedestrians) and every smaller scale.
              Confound: the letterbox always scales to 960 px, so at a smaller image scale the same pixel information
              reaches the network as a larger, blurred object (network height 0.6 h at every scale). A is therefore
              distance mixed with object size inside the network; very near pedestrians are also more often cut off
              at the image edge.
           B. Within one configuration: for each YOLO11n int8 tiling at the fixed score 0.25 and for Autoware full,
              each pixel-height bin with at least 60 pedestrians is split at its median distance; the far half minus
              the near half, averaged over bins (weighted by bin size), with a scene-bootstrap 95 % interval. The
              split leaves pixel height nearly equal (reported: median px of both halves), so a negative difference
              is a distance effect at equal pixel height, within one tiling and threshold. Residual confounds: the
              far half is slightly smaller in pixels, and at equal pixels the far half holds physically taller
              people. The configurations share the same pedestrians, so their results are not independent.
         Pedestrians with visibility >= 2 that lie fully inside one tile; matching greedy at IoU 0.3 (step 2).
         nuScenes mini (9 scenes with pedestrians): intervals are wide.
Inputs:  M06 data/baseline_cache/{gt.csv, autoware_dets.csv, autoware_dets_down_f*.csv}, data/zoo_cache/y11n_int8_dets.csv;
         helpers from zoo_analyse.py and zoo_pixel_height.py (imported, not copied).
Outputs: M06 results/zoo_distance_test_scales.csv (A), results/zoo_distance_test_within.csv (B). Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_distance_test.py   (CPU, about 1 min)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo_analyse import AW, RES, TILE_W, YN, configs, cross_tile_nms, hits, lab, load   # noqa: E402
from zoo_pixel_height import AW_SCALE, BASE_CACHE, EDGES, MIN_N, N_BOOT, SEED, covered, scene_index  # noqa: E402

SCORE_AW, SCORE_YN = 0.35, 0.25          # Autoware's deployed threshold (strict >), step 2's fixed YOLO11n score
MIN_SPLIT = 60                           # persons per bin needed for a near / far split


def main():
    persons, aw, zoo, yn, _, n_img = load()
    scene, cy = scene_index(persons)
    tgt = (persons.vis >= 2).to_numpy()
    h_img, dist = persons.h.to_numpy(), persons.dist_m.to_numpy()
    rng = np.random.default_rng(SEED)
    n_s = scene.max() + 1
    W = rng.multinomial(n_s, np.full(n_s, 1 / n_s), size=N_BOOT)

    # ---- A. Autoware at four image scales, fixed score 0.35 ----
    scales = {AW_SCALE: hits(persons, aw[aw.score > SCORE_AW], 0.3)}
    for path in sorted(glob.glob(os.path.join(BASE_CACHE, "autoware_dets_down_f*.csv"))):
        f = float(os.path.basename(path)[len("autoware_dets_down_f"):-4])
        d = pd.read_csv(path)
        d = d[(d.cls == lab.PEDESTRIAN) & (d.score > SCORE_AW)]
        scales[f] = hits(persons, d, 0.3)
    top = max(scales)                                                      # 0.6: the farthest pedestrians per bin
    rows = []
    for k in range(len(EDGES) - 1):
        for s, h in sorted(scales.items(), reverse=True):
            px = h_img * s
            m = tgt & (px >= EDGES[k]) & (px < EDGES[k + 1])
            if m.sum() < MIN_N:
                continue
            r = dict(bin=f"{EDGES[k]}-{EDGES[k + 1]}", bin_lo=EDGES[k], scale=s, n=int(m.sum()),
                     dist_median_m=float(np.median(dist[m])), px_median=float(np.median(px[m])),
                     recall=float(h[m].mean()))
            if s != top:                       # unpaired persons: a person is in this bin at only one scale,
                mt = tgt & (h_img * top >= EDGES[k]) & (h_img * top < EDGES[k + 1])   # so compare bin recalls
                if mt.sum() >= MIN_N:
                    est_top = (W @ np.bincount(scene[mt], weights=scales[top][mt].astype(float), minlength=n_s)) / \
                        np.maximum(W @ np.bincount(scene[mt], minlength=n_s), 1)
                    est_s = (W @ np.bincount(scene[m], weights=h[m].astype(float), minlength=n_s)) / \
                        np.maximum(W @ np.bincount(scene[m], minlength=n_s), 1)
                    ok = (W @ np.bincount(scene[mt], minlength=n_s) > 0) & (W @ np.bincount(scene[m], minlength=n_s) > 0)
                    dlt = (est_top - est_s)[ok]
                    r["far_scale_minus_this"] = float(scales[top][mt].mean() - h[m].mean())
                    r["ci95_low"], r["ci95_high"] = (round(float(x), 4) for x in np.percentile(dlt, [2.5, 97.5]))
            rows.append(r)
    A = pd.DataFrame(rows)

    # ---- B. within one configuration: far half minus near half per pixel bin ----
    cfg = [(YN, size, til, d[d.score >= SCORE_YN]) for model, size, til, d in configs(aw, zoo, yn) if model == YN]
    out = []
    for model, size, til, d in cfg + [(AW, 960, "full", aw[aw.score > SCORE_AW])]:
        dsel = cross_tile_nms(d) if til not in ("full", "n1") else d
        h = hits(persons, dsel, 0.3)
        scale = AW_SCALE if model == AW else min(size / TILE_W[til], 1.0)
        px = h_img * scale
        cov = covered(persons, til, cy)
        diff = np.zeros(len(persons))                                      # per person: +hit (far) / -hit (near)
        use = np.zeros(len(persons), bool)
        w_far = np.zeros(len(persons))
        n_bins, px_near, px_far, d_near, d_far, n_used = 0, [], [], [], [], 0
        for k in range(len(EDGES) - 1):
            m = np.where(tgt & cov & (px >= EDGES[k]) & (px < EDGES[k + 1]))[0]
            if len(m) < MIN_SPLIT:
                continue
            med = np.median(dist[m])
            far, near = m[dist[m] > med], m[dist[m] <= med]
            if not len(far) or not len(near):
                continue
            n_bins += 1; n_used += len(m)
            px_near.append(np.median(px[near])); px_far.append(np.median(px[far]))
            d_near.append(np.median(dist[near])); d_far.append(np.median(dist[far]))
            # bin-size-weighted mean of (far recall - near recall): weight each person so a bin sums to its size
            w_far[far] = len(m) / len(far); w_far[near] = -len(m) / len(near)
            use[m] = True
        if not n_bins:
            continue
        val = np.where(use, w_far * h, 0.0)
        est = float(val[use].sum() / use.sum())
        num = W @ np.bincount(scene[use], weights=val[use], minlength=n_s)
        den = W @ np.bincount(scene[use], minlength=n_s)
        bs = num[den > 0] / den[den > 0]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append(dict(model=model, size=size, tiling=til, score=SCORE_AW if model == AW else SCORE_YN,
                        bins=n_bins, persons=n_used, far_minus_near_recall=est, ci95_low=float(lo), ci95_high=float(hi),
                        px_median_near=float(np.median(px_near)), px_median_far=float(np.median(px_far)),
                        dist_median_near_m=float(np.median(d_near)), dist_median_far_m=float(np.median(d_far))))
    B = pd.DataFrame(out)

    os.makedirs(RES, exist_ok=True)
    A.round(4).to_csv(os.path.join(RES, "zoo_distance_test_scales.csv"), index=False)
    B.round(4).to_csv(os.path.join(RES, "zoo_distance_test_within.csv"), index=False)
    pd.set_option("display.width", 250)
    print("A. Autoware at four image scales, score > 0.35, recall per pixel-height bin (MEASURED):")
    print(A.round(3).to_string(index=False))
    print("\nB. Within one configuration, far half minus near half of each pixel bin (MEASURED, scene bootstrap):")
    print(B.round(3).to_string(index=False))
    print(f"written: {RES}/zoo_distance_test_scales.csv, zoo_distance_test_within.csv")


if __name__ == "__main__":
    main()
