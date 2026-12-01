#!/usr/bin/env python3
"""
zoo_fp_budget_inview.py -- sensitivity of the FP-budget layout check to people that lie outside the node tiles.

Purpose: zoo_fp_budget.py refits the node curve with M03's selection rule (zoo_detect_curves.node_points): fully
         visible persons (visibility 4) whose box is small enough for the node view. That rule checks the box SIZE
         only. The tilings n2, n3_o50 and t116 cover a horizontal strip of the camera image (square crops, M03
         nuscenes_detectors.tile_rects), so a person above, below or cut by the strip is counted as a node miss, while
         the rig's reference curve sees the full image. This script repeats the FP-budget fit (same thresholds, read
         from results/zoo_fp_budget.csv) on three person sets:
             all            the committed rule (check: reproduces zoo_fp_budget_plateau.csv)
             in_tile_0.5    plus: at least 50 % of the person box inside one tile of that tiling
             in_tile_0.9    plus: at least 90 % inside one tile
         The cut-offs 0.5 and 0.9 are ASSUMED. n1 (whole image, letterboxed) keeps every person. For each set and each
         N, it runs M03's layout solver as p2_curve_swap.py does (urban_50, full-image target, X = 0 and 0.05,
         overlap 1 and 2) and reports whether the layout is consistent (nodes needed <= N); the "all" rows must
         reproduce M03 results/analytic/p2_fp_budget_layout.csv (check).
         Limits as zoo_fp_budget.py. Removing people outside the tiles favours the node: it assumes the layout covers
         the vertical extent where pedestrians appear, which the solver does not check.
Inputs:  M06 results/zoo_fp_budget.csv, zoo_fp_budget_plateau.csv; the caches read by zoo_analyse.load(); nuScenes mini
         calibration (camera centre row, via M03); M06 results/detect_model_m06.json (rig target, as p2_curve_swap.py);
         M03 configs/sensor_configs.yaml, results/analytic/p2_fp_budget_layout.csv (check).
Outputs: M06 results/zoo_fp_budget_inview.csv (model, N, person set, plateau, n, a, b, margin X, overlap, nodes needed,
         consistent) and results/zoo_fp_budget_inview_share.csv (per model, N, tiling: persons in the fit set, persons
         below each cut-off and their recall). Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_fp_budget_inview.py
         (after zoo_fp_budget.py and M03 analytic/p2_curve_swap.py; CPU, about 2 min)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo_analyse import RES, ST, TILE_W, YN, configs, hits, load            # noqa: E402
from zoo_detect_curves import MAIN, fit                                      # noqa: E402
from autoware_yolox_nuscenes import cm, images                               # noqa: E402  (M03 common)
from nuscenes_node_emulation import load_tables                              # noqa: E402  (M03)
from nuscenes_detectors import tile_rects                                    # noqa: E402  (M03)

sys.path.insert(0, os.path.join(cm.ROOT, "analytic"))
from p2_curve_swap import M06_CURVES, RIG, h_for, per_sector_solve, sector_range   # noqa: E402  (M03)

W_IMG, H_IMG = 1600, 900                     # nuScenes camera image size (all six cameras)
SIZE = 256                                   # node network input (zoo_fp_budget.py)
CUTS = (0.5, 0.9)                            # share of the person box inside one tile (ASSUMED)


def inside_share(persons, cy, til):
    """Per person row: the largest share of its box that falls inside a single tile of this tiling."""
    if til == "n1":
        return np.ones(len(persons))
    x0, y0, w, h = (persons[c].to_numpy() for c in ("x", "y", "w", "h"))
    out = np.zeros(len(persons))
    for img, g in persons.groupby("img"):
        i = g.index.to_numpy()
        for tx, ty, tw in tile_rects(til, W_IMG, H_IMG, cy[img]):
            iw = np.clip(np.minimum(x0[i] + w[i], tx + tw) - np.maximum(x0[i], tx), 0, None)
            ih = np.clip(np.minimum(y0[i] + h[i], ty + tw) - np.maximum(y0[i], ty), 0, None)
            out[i] = np.maximum(out[i], iw * ih / (w[i] * h[i]))
    return out


def main():
    persons, aw, zoo, yn, _, _ = load()
    t = load_tables(cm.NUSC_ROOT)
    cy = {i: t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2] for i, _, _, sd in images(t)}
    share = {til: inside_share(persons, cy, til) for til in MAIN}

    B = pd.read_csv(os.path.join(RES, "zoo_fp_budget.csv"))
    P_ref = pd.read_csv(os.path.join(RES, "zoo_fp_budget_plateau.csv"))
    out_m03 = os.path.join(cm.ROOT, "results", "analytic")
    L_ref = pd.read_csv(os.path.join(out_m03, "p2_fp_budget_layout.csv"))
    cfg = cm.load()
    req, lenses = cfg["requirements"]["urban_50"], cfg["lens_catalogue_deg"]
    # rig target per sector, computed as p2_curve_swap.py does (its p2_rig_recall.csv is rounded to 3 decimals, and
    # the plateaus sit a few thousandths above the target, so the rounded file changes the node counts)
    ref = json.load(open(M06_CURVES))["conv_autoware_full"]["person"]
    tgt = {s["name"]: float(cm.p_detect(cm.C("ped_height_m") * cm.focal_px(960, RIG[s["name"]][0]) / sector_range(req, s),
                                        ref, ceiling=True)) for s in req["sectors"]}
    print("rig target per sector (urban_50, Autoware full images):", {k: round(v, 4) for k, v in tgt.items()})

    cfgs = {(m, til): d for m, size, til, d in configs(aw, zoo, yn)
            if til in MAIN and (m == YN or (m == ST and size == SIZE))}
    full = (persons.vis == 4).to_numpy()
    h_img, w_img = persons.h.to_numpy(), persons.w.to_numpy()
    sets = ["all"] + [f"in_tile_{c}" for c in CUTS]
    rows, shares = [], []
    for model in (YN, ST):
        for N in sorted(B.nodes.unique()):
            pts = {k: [] for k in sets}
            for til in MAIN:
                d = cfgs[(model, til)]
                thr = B[(B.model == model) & (B.nodes == N) & (B.tiling == til)].threshold.iloc[0]
                hit = hits(persons, d[d.score >= thr] if not np.isnan(thr) else d.iloc[:0], 0.3)
                s = SIZE / TILE_W[til]
                view_h = 144 * SIZE / 256 if til == "n1" else SIZE              # as zoo_detect_curves.node_points
                fits = full & (h_img * s <= 0.6 * view_h) & (w_img * s <= 0.5 * SIZE)
                pts["all"].append((h_img[fits] * s, hit[fits]))
                srow = dict(model=model, nodes=int(N), tiling=til, persons_fit=int(fits.sum()))
                for c in CUTS:
                    keep = fits & (share[til] >= c)
                    out = fits & ~keep
                    pts[f"in_tile_{c}"].append((h_img[keep] * s, hit[keep]))
                    srow[f"below_{c}"] = int(out.sum())
                    srow[f"recall_below_{c}"] = float(hit[out].mean()) if out.any() else None
                    srow[f"recall_at_or_above_{c}"] = float(hit[keep].mean()) if keep.any() else None
                shares.append(srow)
            for pop in sets:
                m = fit(pts[pop])
                assert m["b"] > 0, f"degenerate fit (b <= 0) for {model}, N = {N}, {pop}"
                if pop == "all":                                                   # check against zoo_fp_budget.py
                    ref = P_ref[(P_ref.model == model) & (P_ref.nodes == N)].iloc[0]
                    assert np.isclose(m["pmax"], ref.plateau, atol=1e-5), f"plateau not reproduced: {model}, N = {N}"
                for x in (0.0, 0.05):
                    for overlap in (1, 2):
                        n, _, failed = per_sector_solve(req, {k: h_for(v - x, m) for k, v in tgt.items()}, overlap, lenses)
                        need = None if failed else n
                        rows.append(dict(model=model, nodes=int(N), person_set=pop, plateau=m["pmax"], n=m["n"],
                                         a=m["a"], b=m["b"], margin_x=x, overlap=overlap, nodes_needed=need,
                                         failed_sectors=", ".join(failed), consistent=(not failed) and n <= N))

    R, S = pd.DataFrame(rows), pd.DataFrame(shares)
    chk = R[R.person_set == "all"].merge(L_ref, left_on=["model", "nodes", "margin_x", "overlap"],
                                         right_on=["model", "budget_nodes", "margin_x", "overlap"], suffixes=("", "_ref"))
    assert len(chk) == len(R[R.person_set == "all"]), "M03 p2_fp_budget_layout.csv does not cover the same grid"
    same = (chk.nodes_needed.fillna(-1) == chk.nodes_needed_ref.fillna(-1)) & (chk.consistent == chk.consistent_ref)
    cols = ["model", "nodes", "margin_x", "overlap", "plateau", "plateau_ref", "nodes_needed", "nodes_needed_ref"]
    assert same.all(), f"M03 layout check not reproduced:\n{chk.loc[~same, cols].to_string()}"
    print("check: the 'all' set reproduces zoo_fp_budget_plateau.csv and M03 p2_fp_budget_layout.csv")

    os.makedirs(RES, exist_ok=True)
    R.to_csv(os.path.join(RES, "zoo_fp_budget_inview.csv"), index=False, float_format="%.6f")
    S.round(4).to_csv(os.path.join(RES, "zoo_fp_budget_inview_share.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\nPersons in the fit set below each in-tile cut-off, YOLO11n, N = 18 (MEASURED):")
    print(S[(S.model == YN) & (S.nodes == 18)].round(3).to_string(index=False))
    print("\nOverlap 1, urban_50, full-image target: nodes needed per person set (DERIVED from MEASURED fits):")
    W = R[R.overlap == 1].pivot_table(index=["model", "nodes"], columns=["margin_x", "person_set"],
                                      values="nodes_needed", aggfunc="first")
    print(W.to_string())
    print("\nSmallest consistent N per person set:")
    for (model, x, ov, pop), g in R.groupby(["model", "margin_x", "overlap", "person_set"]):
        ok = g[g.consistent].nodes
        print(f"  {model:26s} X = {x:.2f} overlap {ov} {pop:12s}: {int(ok.min()) if len(ok) else 'none'}")


if __name__ == "__main__":
    main()
