#!/usr/bin/env python3
"""
reference_detectors_analyse.py -- Autoware's YOLOX-s+ next to Autoware's YOLOX-tiny and YOLO11x / YOLO11n (COCO) on the
full images: is Autoware's lead over the node models about automotive training or about model size?

Purpose: same images, labels and matching as step 1 (projected nuScenes labels, visibility >= 2, IoU 0.3, greedy
         matching within the person or vehicle group). For each detector and group:
           - recall 0 to 50 m and false positives (FP) per image at the detector's own default threshold (YOLOX-s+
             > 0.35 as deployed; YOLOX-tiny > 0.3, the threshold inside its ONNX NMS plugin; YOLO11 >= 0.25 as M03);
           - recall 0 to 50 m at an equal-FP point: the lowest threshold whose FP per image does not exceed
             YOLOX-s+'s at 0.35 (step 2 rule, zoo_analyse.at_fp; threshold chosen on the evaluation frames, P5);
             pedestrians also 0 to 40 m (nuScenes benchmark range) at the same threshold;
           - 95 % scene-bootstrap interval of the equal-FP difference to YOLOX-s+ (zoo_analyse.scene_bootstrap,
             thresholds fixed).
         A detection is a false positive if it overlaps no label of its group at IoU >= 0.3 (any visibility).
         Model size: YOLOX-s+ detection part 14.82 M params / 51.07 GMACs and YOLOX-tiny 5.21 M / 10.73 GMACs
         (MEASURED in M03 model_comparison); YOLO11 params MEASURED in the run log.
Inputs:  M06 data/baseline_cache/{gt.csv, autoware_dets.csv, tiny_dets.csv, yolo_full_dets.csv,
         reference_run_log.json} (reference_detectors.py).
Outputs: M06 results/reference_detectors.csv, results/reference_detectors_bootstrap.csv,
         figures/reference_detectors.png. Printed table.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/reference_detectors_analyse.py
         CPU, about 1 min.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(STUDY, "zoo"))
from autoware_yolox_nuscenes import CACHE, DET_GROUP, GROUP_ID       # noqa: E402  (step 1; sets M03 paths)
from zoo_analyse import XYWH, at_fp, curve, det_table, hits, scene_bootstrap   # noqa: E402  (step 2)

RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
GNAME = {0: "person", 1: "vehicle"}
AWS, AWT, Y11X, Y11N = "Autoware YOLOX-s+", "Autoware YOLOX-tiny", "YOLO11x (COCO)", "YOLO11n (COCO)"
DEFAULT = {AWS: (0.35, True), AWT: (0.3, True), Y11X: (0.25, False), Y11N: (0.25, False)}   # (thr, strictly above)
SIZE = {AWS: "14.8 M params, 51 GMACs\n960 px", AWT: "5.2 M params, 10.7 GMACs\n960 x 608 px"}
# Training data per the Autoware model card (Hugging Face AutowareFoundation/tensorrt_yolox, read 2026-12-05): "T4
# finetuned variants" have undocumented training data; nothing is stated for yolox-tiny. Both output Autoware's 8 classes.
TRAINING = {AWS: "Autoware 8 classes, T4 fine-tuned\n(data not public)", AWT: "Autoware 8 classes\n(data not documented)",
            Y11X: "COCO", Y11N: "COCO"}


def autoware_group(df):
    d = df[df.cls.isin(list(DET_GROUP))].copy()
    d["group"] = d.cls.map(lambda c: GROUP_ID[DET_GROUP[c]])
    return d


def main():
    gt = pd.read_csv(os.path.join(CACHE, "gt.csv"))
    with open(os.path.join(CACHE, "run_log.json")) as f:
        n_img = int(json.load(f)["images"])                            # step 1 image count (gt.csv and YOLOX-s+)
    with open(os.path.join(CACHE, "reference_run_log.json")) as f:
        log = json.load(f)
    for k in ("tiny", "yolo"):
        if log[k]["images"] != n_img:
            raise SystemExit(f"reference run '{k}' covers {log[k]['images']} images, step 1 {n_img}: rerun it")
    yolo = pd.read_csv(os.path.join(CACHE, "yolo_full_dets.csv"))
    dets = {AWS: autoware_group(pd.read_csv(os.path.join(CACHE, "autoware_dets.csv"))),
            AWT: autoware_group(pd.read_csv(os.path.join(CACHE, "tiny_dets.csv"))),
            Y11X: yolo[yolo.model == "yolo11x"], Y11N: yolo[yolo.model == "yolo11n"]}
    for k in ("yolo11x", "yolo11n"):
        SIZE[Y11X if k == "yolo11x" else Y11N] = f"{log['yolo']['models'][k]['params'] / 1e6:.1f} M params\n1280 px"

    rows, boots = [], []
    for gid, gname in GNAME.items():
        labels = gt[gt.group == gid].reset_index(drop=True)
        target = ((labels.vis >= 2) & (labels.dist_m <= 50)).to_numpy()
        t40 = ((labels.vis >= 2) & (labels.dist_m <= 40)).to_numpy()
        aw_default = dets[AWS][(dets[AWS].group == gid) & (dets[AWS].score > 0.35)]
        t, _ = det_table(labels, aw_default)
        fp_target = float((1 - t[:, 2]).sum() / n_img)
        hit_eq = {}
        for name, d in dets.items():
            d = d[d.group == gid]
            thr, strict = DEFAULT[name]
            dd = d[d.score > thr] if strict else d[d.score >= thr]
            h = hits(labels, dd, 0.3)
            td, _ = det_table(labels, dd)
            fp_def = float((1 - td[:, 2]).sum() / n_img)
            sc, rec, fp, _ = curve(labels, d, n_img)
            r_eq, thr_eq, fp_eq = at_fp(sc, rec, fp, fp_target)
            if name == AWS:
                he = h
            elif thr_eq is None or fp_eq == 0.0 and r_eq == 0.0:     # no detections, or none within the FP target
                he = np.zeros(len(labels), bool)
            else:
                he = hits(labels, d[d.score >= thr_eq], 0.3)
            if name != AWS:
                assert abs(he[target].mean() - r_eq) < 1e-9, f"{name} {gname}: curve and direct matching differ"
            hit_eq[name] = he[target]
            rows.append(dict(group=gname, detector=name, training=TRAINING[name], size=SIZE[name],
                             default_threshold=thr, recall_default=h[target].mean(), fp_per_image_default=fp_def,
                             threshold_equal_fp=0.35 if name == AWS else thr_eq,
                             fp_per_image_equal_fp=fp_target if name == AWS else fp_eq,
                             recall_equal_fp=he[target].mean(), recall_equal_fp_0_40m=he[t40].mean()))
        b, n_s = scene_bootstrap(labels, hit_eq, [(AWS, k) for k in dets if k != AWS])
        boots.append(b.assign(group=gname, scenes=n_s))
    R = pd.DataFrame(rows)
    B = pd.concat(boots)
    aw_check = R[(R.detector == AWS)].set_index("group").recall_default
    assert abs(aw_check["person"] - 0.666) < 5e-4 and abs(aw_check["vehicle"] - 0.8806) < 5e-4, "step 1 not reproduced"
    R.to_csv(os.path.join(RES, "reference_detectors.csv"), index=False, float_format="%.4f")
    B.to_csv(os.path.join(RES, "reference_detectors_bootstrap.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print(R[["group", "detector", "recall_default", "fp_per_image_default", "threshold_equal_fp", "fp_per_image_equal_fp",
             "recall_equal_fp", "recall_equal_fp_0_40m"]].round(3).to_string(index=False))
    print(B.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(dets)
    cols = {AWS: "black", AWT: "0.45", Y11X: "#2a7ab9", Y11N: "#8fbbe0"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    for ax, gname in zip(axes, ("person", "vehicle")):
        r = R[R.group == gname].set_index("detector")
        b = B[B.group == gname].set_index("quantity")
        x = np.arange(len(names))
        vals = [r.loc[n, "recall_equal_fp"] for n in names]
        lo = [b.loc[f"recall {n}", "ci95_low"] for n in names]
        hi = [b.loc[f"recall {n}", "ci95_high"] for n in names]
        ax.bar(x, vals, color=[cols[n] for n in names], yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=4)
        for i, n in enumerate(names):
            ax.text(i, vals[i] / 2, f"{vals[i]:.2f}", ha="center", color="white", fontsize=11, fontweight="bold")
        ax.set_xticks(x, [f"{n}\n{TRAINING[n]}\n{SIZE[n]}" for n in names], fontsize=8)
        ax.set_title(f"{'pedestrians' if gname == 'person' else 'vehicles'}, 0 to 50 m, at {r.loc[AWS, 'fp_per_image_equal_fp']:.2f}"
                     " false positives per image", fontsize=11)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("recall (IoU 0.3, visibility >= 40 %)")
    fig.suptitle("Full-image detectors on nuScenes mini at Autoware YOLOX-s+'s false-positive rate (MEASURED)", fontsize=13)
    fig.text(0.01, 0.01, "Error bars: 95 % scene bootstrap (thresholds fixed, chosen on the evaluation frames). FP32 on "
             "CPU (YOLOX) and GPU (YOLO11). Source: M06 baseline/reference_detectors_analyse.py", fontsize=7.5, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(FIG, "reference_detectors.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
