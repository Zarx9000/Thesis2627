#!/usr/bin/env python3
"""
zoo_distance_test.py -- at the same pixel height, are far pedestrians detected less often? Distance separated from tiling.

Purpose: the pixel-height analysis (zoo_pixel_height.py) found that, at one fixed score, YOLO11n recall in the same
         pixel-height bin is lower on tilings whose pedestrians are farther away (n1 vs t116), but tiling, thresholds
         and distance changed together. Two tests hold everything but distance fixed:
           A. One pipeline, one threshold, no tiles: Autoware's YOLOX-s+ on the full image at four scales (1.0 and the
              downscaled 0.48, 0.32, 0.16), all at its deployed score 0.35. In one pixel-height bin a smaller scale
              means a nearer pedestrian. Per bin: recall and median distance per scale, and the scene-bootstrap
              difference of bin recalls between the largest scale (farthest pedestrians) and every smaller scale
              (same resamples, different persons: not paired).
              Confound: the letterbox always scales to 960 px, so at a smaller image scale the same pixel information
              reaches the network as a larger, blurred object (network height 0.6 h at every scale). A is therefore
              distance mixed with object size inside the network; very near pedestrians are also more often cut off
              at the image edge (positive differences at about 5 m).
           B. Within one configuration: for each YOLO11n int8 tiling at the fixed score 0.25 and for Autoware full,
              each pixel-height bin with at least 60 pedestrians is split at its median distance; the far half minus
              the near half, averaged over bins (weighted by bin size). Primary variant: bins up to 48 px only (the
              wider bins above put the far half at clearly fewer pixels); "all bins" is kept for comparison. Scene
              bootstrap: each resample recomputes far and near recall per bin and the bin sizes; the median split is
              fixed from the full data (not redrawn per resample), and a resample skips a bin whose far or near half
              drew no persons. Intervals of rows with few bins or scenes are lopsided and unreliable. Reported per
              row: the median over bins of the far / near pixel ratio and of the distance gap (DERIVED; the CSV
              columns px_ratio_far_near_median and dist_gap_median_m).
              Residual confounds: the far half is slightly smaller in pixels; at equal pixels it holds physically
              taller people; occlusion and crowding vary within visibility >= 2 and probably grow with distance;
              label-box looseness may change with distance; near and far pedestrians come partly from different
              scenes. The configurations share the same pedestrians, so their results are not independent.
         Pedestrians with visibility >= 2 at all distances (no 50 m cap, unlike step 2's 0 to 50 m recall, so that far
         pedestrians are included); B also requires the box to lie fully inside one tile. Matching greedy at IoU 0.3;
         YOLO11n score >= 0.25 and Autoware score > 0.35, as in step 2. One dataset, nuScenes mini (9 scenes with
         pedestrians, persons in one image correlated): intervals are wide.
Inputs:  M06 data/baseline_cache/{gt.csv, autoware_dets.csv, autoware_dets_down_f*.csv}, data/zoo_cache/y11n_int8_dets.csv;
         helpers from zoo_analyse.py and zoo_pixel_height.py (imported, not copied).
Outputs: M06 results/zoo_distance_test_scales.csv (A), results/zoo_distance_test_within.csv (B). Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_distance_test.py   (CPU, about 11 s, MEASURED)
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
        cov = covered(persons, til, cy)                # A needs no such filter: full images, no tiles
        for variant, max_hi in (("bins up to 48 px", 48), ("all bins", np.inf)):
            parts = []                                                     # per bin: far / near person indices
            for k in range(len(EDGES) - 1):
                if EDGES[k + 1] > max_hi:
                    continue
                m = np.where(tgt & cov & (px >= EDGES[k]) & (px < EDGES[k + 1]))[0]
                if len(m) < MIN_SPLIT:
                    continue
                med = np.median(dist[m])
                far, near = m[dist[m] > med], m[dist[m] <= med]
                if len(far) and len(near):
                    parts.append((far, near))
            if not parts:
                continue
            # point estimate: bin-size-weighted mean of (far recall - near recall)
            size_b = np.array([len(f) + len(n) for f, n in parts], float)
            diff_b = np.array([h[f].mean() - h[n].mean() for f, n in parts])
            est = float((size_b * diff_b).sum() / size_b.sum())
            # scene bootstrap: per resample, recompute both recalls per bin and the resampled bin sizes
            cnt = lambda idx, w=None: W @ np.bincount(scene[idx], weights=w, minlength=n_s)   # noqa: E731
            num_b, den_b = np.zeros(N_BOOT), np.zeros(N_BOOT)
            for f, n in parts:
                nf, nn = cnt(f), cnt(n)
                ok = (nf > 0) & (nn > 0)
                d_r = np.where(ok, cnt(f, h[f].astype(float)) / np.maximum(nf, 1)
                               - cnt(n, h[n].astype(float)) / np.maximum(nn, 1), 0.0)
                num_b += np.where(ok, (nf + nn) * d_r, 0.0); den_b += np.where(ok, nf + nn, 0.0)
            bs = num_b[den_b > 0] / den_b[den_b > 0]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append(dict(model=model, size=size, tiling=til, score=SCORE_AW if model == AW else SCORE_YN,
                            variant=variant, bins=len(parts), persons=int(size_b.sum()), far_minus_near_recall=est,
                            ci95_low=float(lo), ci95_high=float(hi),
                            px_ratio_far_near_median=float(np.median([np.median(px[f]) / np.median(px[n])
                                                                      for f, n in parts])),
                            dist_gap_median_m=float(np.median([np.median(dist[f]) - np.median(dist[n])
                                                               for f, n in parts]))))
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
