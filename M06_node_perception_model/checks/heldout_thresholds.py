#!/usr/bin/env python3
"""
heldout_thresholds.py -- check A for interim report 4.2: equal-FP thresholds chosen on one half of the scenes and
scored on the other half, instead of on the evaluation frames themselves (M03 test P5 caveat).

Purpose: probes_analyse.py and downscaled_by_group.py pick each detector's equal-FP threshold (lowest score whose FP
         per camera image does not exceed Autoware's at > 0.35) on all 2,424 images and report recall on the same
         images. Here the 10 nuScenes mini scenes are split into two fixed halves of 5 (SPLIT below: scene names
         sorted, alternating positions, so each half has Boston, Singapore and night scenes; fixed before any result
         was computed). For each fold (fit on one half, score the other, then swapped):
           - Autoware's target FP per image is measured on the fit half (Autoware stays at its deployed > 0.35);
           - the detector's threshold is chosen on the fit half with the same function as the committed script
             (probes rows: zoo_fp_budget.at_fp_strict; downscaled rows: zoo_analyse.at_fp);
           - recall 0 to 50 m (IoU 0.3, visibility >= 2) and FP per image are measured on the other half.
         Reported per row: in-sample recall (all data, reproduces the committed CSV, asserted), held-out recall as the
         mean of the two folds, and held-out recall pooled over all target objects (each half scored with the
         threshold from the other half). The pooled value scores the same objects as the in-sample value, so the
         pooled difference shows only the threshold effect. The fold mean weights the two halves equally (half A has
         about twice the pedestrians of half B), so its difference to the all-data value also carries the half
         imbalance (Autoware at its fixed 0.35 moves from 0.666 to 0.691 this way); it is therefore also compared with
         the in-sample fold mean (each half scored with a threshold chosen on that same half).
         The n3_o50 gap chain of probes_analyse.py is recomputed with the held-out recalls: fold-mean differences,
         and pooled differences with a scene-bootstrap 95 % interval (zoo_analyse.scene_bootstrap, 2,000 draws,
         held-out thresholds fixed).
         Matching, cross-tile NMS, curves and thresholds are imported from zoo_analyse.py, zoo_fp_budget.py,
         probes_analyse.py and downscaled_by_group.py; nothing is re-implemented.
Inputs:  M06 data/baseline_cache/{gt.csv, run_log.json, autoware_dets.csv, autoware_dets_down_f*.csv},
         data/zoo_cache/{aw_tiles_dets.csv, y11n_fp32_dets.csv, y11n_int8_dets.csv}, results/{zoo_summary.csv,
         probes_summary.csv, probes_chain.csv, downscaled_by_group.csv} (read only, for the in-sample check);
         nuScenes mini tables (scene names).
Outputs: M06 results/checks_heldout_split.csv (scene, half, images, target pedestrians and vehicles),
         results/checks_heldout_thresholds.csv (one row per probes/downscaled row),
         results/checks_heldout_folds.csv (one row per row and fold: thresholds, FP and recall per half),
         results/checks_heldout_chain.csv (n3_o50 gap chain, in-sample vs held-out). Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/heldout_thresholds.py   (CPU)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "zoo"))
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from zoo_analyse import (AW, RES, TILING_NAMES, at_fp, cross_tile_nms, curve, hits, lab,     # noqa: E402
                         load, precision_fp, scene_bootstrap)
from zoo_fp_budget import at_fp_strict                                                       # noqa: E402
from zoo_nuscenes import CACHE                                                               # noqa: E402
from probes_analyse import DOWN                                                              # noqa: E402
from downscaled_by_group import SETUPS, grouped                                              # noqa: E402
from autoware_yolox_nuscenes import CACHE as BASE_CACHE, cm, images, load_tables             # noqa: E402

SPLIT = {"A": ["scene-0061", "scene-0553", "scene-0757", "scene-0916", "scene-1094"],
         "B": ["scene-0103", "scene-0655", "scene-0796", "scene-1077", "scene-1100"]}
TILS = ["n3_o50", "n1"]                                         # the probes_summary.csv rows asked for
TILE_DETECTORS = ["Autoware on 256 px tiles", "YOLO11n FP32", "YOLO11n int8"]


def image_halves():
    """Half ("A" or "B") of every image index, from the scene of its sample; and the split table."""
    t = load_tables(cm.NUSC_ROOT)
    with open(os.path.join(cm.NUSC_ROOT, "v1.0-mini", "scene.json")) as f:
        names = {s["token"]: s["name"] for s in json.load(f)}
    img = pd.DataFrame([(i, names[t["sample"][s]["scene_token"]]) for i, s, _, _ in images(t)], columns=["img", "scene"])
    half_of = {sc: h for h, scs in SPLIT.items() for sc in scs}
    assert sorted(half_of) == sorted(img.scene.unique()), "SPLIT must name the 10 mini scenes exactly once"
    img["half"] = img.scene.map(half_of)
    return img


def score_row(labels, dets, aw_ref, half, pick):
    """In-sample and held-out results for one detector configuration.
    labels: target class rows (all visibilities, index 0..n-1); dets: boxes (after cross-tile NMS where it applies);
    aw_ref: Autoware boxes of the same class at > 0.35 (sets the FP target); half: Series img -> "A"/"B";
    pick: at_fp or at_fp_strict. Returns (summary dict, fold rows, pooled held-out hit vector over target rows)."""
    near = ((labels.vis >= 2) & (labels.dist_m <= 50)).to_numpy()
    n_img = len(half)
    # in-sample, as the committed scripts: target and threshold on all images
    aw_fp_all = precision_fp(labels, aw_ref, n_img)[1]
    sc, rec, fp, _ = curve(labels, dets, n_img)
    _, thr_all, fp_all = pick(sc, rec, fp, aw_fp_all)
    keep = lambda d, thr: d[d.score >= thr] if thr is not None else d.iloc[:0]     # noqa: E731
    rec_all = float(hits(labels, keep(dets, thr_all), 0.3)[near].mean())

    lab_half = labels.img.map(half).to_numpy()
    pooled = np.zeros(len(labels), bool)
    folds = []
    for fit, ev in (("A", "B"), ("B", "A")):
        parts = {}
        for h in (fit, ev):
            imgs = half.index[half == h]
            L = labels[lab_half == h].reset_index(drop=True)
            parts[h] = dict(L=L, pos=np.where(lab_half == h)[0], n_img=len(imgs),
                            d=dets[dets.img.isin(imgs)], aw=aw_ref[aw_ref.img.isin(imgs)],
                            near=((L.vis >= 2) & (L.dist_m <= 50)).to_numpy())
        F, E = parts[fit], parts[ev]
        aw_fp_fit = precision_fp(F["L"], F["aw"], F["n_img"])[1]
        sc, rec, fp, _ = curve(F["L"], F["d"], F["n_img"])
        r_fit, thr, fp_fit = pick(sc, rec, fp, aw_fp_fit)
        h_ev = hits(E["L"], keep(E["d"], thr), 0.3)
        pooled[E["pos"]] = h_ev
        folds.append(dict(fit_half=fit, eval_half=ev, autoware_fp_fit=aw_fp_fit, threshold_fit=thr, fp_fit=fp_fit,
                          recall_fit=r_fit, recall_eval=float(h_ev[E["near"]].mean()),
                          fp_eval=precision_fp(E["L"], keep(E["d"], thr), E["n_img"])[1],
                          autoware_fp_eval=precision_fp(E["L"], E["aw"], E["n_img"])[1],
                          n_target_eval=int(E["near"].sum())))
    s = dict(threshold_in_sample=thr_all, fp_in_sample=fp_all, recall_in_sample=rec_all,
             threshold_fit_A=folds[0]["threshold_fit"], threshold_fit_B=folds[1]["threshold_fit"],
             recall_in_sample_half_mean=float(np.mean([f["recall_fit"] for f in folds])),
             recall_heldout_mean=float(np.mean([f["recall_eval"] for f in folds])),
             recall_heldout_pooled=float(pooled[near].mean()),
             fp_heldout_mean=float(np.mean([f["fp_eval"] for f in folds])),
             autoware_fp_half_mean=float(np.mean([f["autoware_fp_eval"] for f in folds])))
    s["diff_heldout_mean_minus_in_sample"] = s["recall_heldout_mean"] - rec_all
    s["diff_heldout_mean_minus_in_sample_half_mean"] = s["recall_heldout_mean"] - s["recall_in_sample_half_mean"]
    s["diff_heldout_pooled_minus_in_sample"] = s["recall_heldout_pooled"] - rec_all
    return s, folds, pooled[near]


def main():
    persons, aw, _, _, _, n_img = load()
    img = image_halves()
    assert len(img) == n_img, f"{len(img)} images in the split, {n_img} in the baseline"
    half = img.set_index("img").half
    gt = pd.read_csv(os.path.join(BASE_CACHE, "gt.csv"))
    split = img.groupby(["scene", "half"]).size().rename("images").reset_index()
    for gid, name in ((0, "pedestrians"), (1, "vehicles")):
        g = gt[(gt.group == gid) & (gt.vis >= 2) & (gt.dist_m <= 50)]
        split[f"target_{name}_0_50m"] = split.scene.map(g.img.map(img.set_index("img").scene).value_counts()).fillna(0).astype(int)

    rows, fold_rows, hit_sets = [], [], {}

    def add(source, group, detector, tiling, labels, dets, aw_ref, pick, committed):
        s, folds, pooled = score_row(labels, dets, aw_ref, half, pick)
        assert abs(s["recall_in_sample"] - committed) < 1e-3, \
            f"{source} {group} {detector} {tiling}: in-sample {s['recall_in_sample']:.4f}, committed {committed:.4f}"
        key = dict(source=source, group=group, detector=detector, tiling=tiling)
        rows.append({**key, **s})
        fold_rows.extend({**key, **f} for f in folds)
        if source == "probes_summary":                          # pedestrian hit sets for the chain bootstrap
            hit_sets[f"{detector}|{tiling}"] = pooled

    # 1. probes_summary.csv rows (pedestrians), as probes_analyse.py builds them
    P = pd.read_csv(os.path.join(RES, "probes_summary.csv"))
    committed = lambda det, til: float(P[(P.detector == det) & (P.tiling == til)].recall_0_50.iloc[0])   # noqa: E731
    aw_full = aw[aw.score > 0.35]
    near = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    h_full = hits(persons, aw_full, 0.3)[near]
    assert abs(h_full.mean() - committed("Autoware full", "full")) < 1e-3
    hit_sets["Autoware full|full"] = h_full                     # fixed threshold: in-sample = held-out
    aw_half_mean = float(np.mean([h_full[persons.img.map(half).to_numpy()[near] == h].mean() for h in "AB"]))
    aw_fp_half = float(np.mean([precision_fp(persons[persons.img.map(half) == h].reset_index(drop=True),
                                             aw_full[aw_full.img.map(half) == h], int((half == h).sum()))[1]
                                for h in "AB"]))
    rows.append(dict(source="probes_summary", group="person", detector="Autoware full", tiling="full",
                     threshold_in_sample=0.35, recall_in_sample=float(h_full.mean()),
                     recall_in_sample_half_mean=aw_half_mean, recall_heldout_mean=aw_half_mean,
                     recall_heldout_pooled=float(h_full.mean()), fp_heldout_mean=aw_fp_half,
                     autoware_fp_half_mean=aw_fp_half, diff_heldout_mean_minus_in_sample=aw_half_mean - h_full.mean(),
                     diff_heldout_mean_minus_in_sample_half_mean=0.0,
                     diff_heldout_pooled_minus_in_sample=0.0))
    tiles = {"Autoware on 256 px tiles": pd.read_csv(os.path.join(CACHE, "aw_tiles_dets.csv")),
             "YOLO11n FP32": pd.read_csv(os.path.join(CACHE, "y11n_fp32_dets.csv")),
             "YOLO11n int8": pd.read_csv(os.path.join(CACHE, "y11n_int8_dets.csv"))}
    for til in TILS:
        d = pd.read_csv(os.path.join(BASE_CACHE, f"autoware_dets_down_f{DOWN[til]}.csv"))
        d = d[d.cls == lab.PEDESTRIAN][["img", "x", "y", "w", "h", "score"]]
        add("probes_summary", "person", "Autoware downscaled", til, persons, d, aw_full, at_fp_strict,
            committed("Autoware downscaled", til))
        for name in TILE_DETECTORS:
            c = tiles[name]
            d = c[(c["size"] == 256) & (c.til == TILING_NAMES.index(til))]
            add("probes_summary", "person", name, til, persons, cross_tile_nms(d) if til != "n1" else d, aw_full,
                at_fp_strict, committed(name, til))

    # 2. downscaled_by_group.csv rows (pedestrians and vehicles), as downscaled_by_group.py builds them
    D = pd.read_csv(os.path.join(RES, "downscaled_by_group.csv"))
    full_g = grouped(pd.read_csv(os.path.join(BASE_CACHE, "autoware_dets.csv")))
    down_g = {s: grouped(pd.read_csv(os.path.join(BASE_CACHE, f"autoware_dets_down_f{f}.csv"))) for s, f in SETUPS}
    for gid, gname in ((0, "person"), (1, "vehicle")):
        labels = gt[gt.group == gid].reset_index(drop=True)
        ref = full_g[(full_g.group == gid) & (full_g.score > 0.35)]
        for s, _ in SETUPS:
            add("downscaled_by_group", gname, "Autoware downscaled", s, labels, down_g[s][down_g[s].group == gid], ref,
                at_fp, float(D[(D.group == gname) & (D.setup == s)].recall.iloc[0]))
    R = pd.DataFrame(rows)
    Fo = pd.DataFrame(fold_rows)

    # 3. n3_o50 gap chain (links as probes_analyse.py)
    til = "n3_o50"
    chain = [("pixel information", "Autoware full|full", f"Autoware downscaled|{til}"),
             ("network input (960 upsampled -> 256 native)", f"Autoware downscaled|{til}", f"Autoware on 256 px tiles|{til}"),
             ("capacity and training (Autoware -> YOLO11n FP32)", f"Autoware on 256 px tiles|{til}", f"YOLO11n FP32|{til}"),
             ("quantisation (FP32 -> int8)", f"YOLO11n FP32|{til}", f"YOLO11n int8|{til}"),
             ("total (Autoware full -> YOLO11n int8)", "Autoware full|full", f"YOLO11n int8|{til}")]
    B, _ = scene_bootstrap(persons, hit_sets, [(a, b) for _, a, b in chain])
    C0 = pd.read_csv(os.path.join(RES, "probes_chain.csv"))
    C0 = C0[C0.tiling == til].set_index("link")
    Rp = R[R.source == "probes_summary"]
    mean_of = lambda k: float(Rp[(Rp.detector + "|" + Rp.tiling) == k].recall_heldout_mean.iloc[0])   # noqa: E731
    links = []
    for label, a, b in chain:
        q = B[B.quantity == f"difference {a} minus {b}"].iloc[0]
        links.append(dict(tiling=til, link=label, in_sample_drop=C0.loc[label].recall_drop,
                          in_sample_ci95_low=C0.loc[label].ci95_low, in_sample_ci95_high=C0.loc[label].ci95_high,
                          heldout_mean_drop=mean_of(a) - mean_of(b), heldout_pooled_drop=q.value,
                          heldout_pooled_ci95_low=q.ci95_low, heldout_pooled_ci95_high=q.ci95_high))
    L = pd.DataFrame(links)
    L["diff_heldout_pooled_minus_in_sample"] = L.heldout_pooled_drop - L.in_sample_drop

    os.makedirs(RES, exist_ok=True)
    split.to_csv(os.path.join(RES, "checks_heldout_split.csv"), index=False)
    R.round(4).to_csv(os.path.join(RES, "checks_heldout_thresholds.csv"), index=False)
    Fo.round(4).to_csv(os.path.join(RES, "checks_heldout_folds.csv"), index=False)
    L.round(4).to_csv(os.path.join(RES, "checks_heldout_chain.csv"), index=False)
    pd.set_option("display.width", 250)
    print("Split (fixed by scene name):"); print(split.to_string(index=False))
    print("\nIn-sample vs held-out recall 0 to 50 m at Autoware's FP per camera image (MEASURED):")
    cols = ["source", "group", "detector", "tiling", "recall_in_sample", "recall_heldout_mean",
            "diff_heldout_mean_minus_in_sample", "recall_in_sample_half_mean",
            "diff_heldout_mean_minus_in_sample_half_mean", "recall_heldout_pooled",
            "diff_heldout_pooled_minus_in_sample", "fp_heldout_mean", "autoware_fp_half_mean"]
    print(R[cols].round(3).to_string(index=False))
    print("\nPer fold:"); print(Fo.round(3).to_string(index=False))
    print("\nn3_o50 gap chain, in-sample vs held-out:"); print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
