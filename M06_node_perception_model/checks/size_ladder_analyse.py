#!/usr/bin/env python3
"""
size_ladder_analyse.py -- check B for interim report 4.2: pedestrian recall of COCO YOLO11n, s and m (FP32) and
Autoware on the n3_o50 256 px node tiles, at Autoware's FP per camera image, with model size.

Purpose: the n3_o50 gap chain (probes_analyse.py) puts the largest step between Autoware on the tiles and YOLO11n
         FP32 ("capacity and training"). A size ladder of the same COCO family on the same tiles shows how much of that
         step model size buys. Scoring is the probes_analyse.py rule, with its functions: cross-tile NMS
         (zoo_analyse.cross_tile_nms), score curve (zoo_analyse.curve), lowest threshold whose FP per camera image
         does not exceed Autoware's at > 0.35 (zoo_fp_budget.at_fp_strict, target from results/zoo_summary.csv),
         pedestrians 0 to 50 m, visibility >= 2, IoU 0.3 (zoo_analyse.hits). The YOLO11n FP32 and Autoware-on-tiles
         rows are asserted to reproduce results/probes_summary.csv. 95 % intervals: scene bootstrap
         (zoo_analyse.scene_bootstrap, 2,000 draws, thresholds fixed), for recall and paired differences.
         Params and GMACs at 256 x 256: M03 model_comparison/scripts/onnx_profile.py (imported, profile()) on the
         ONNX exports of size_ladder_dets.py --export-onnx; M03's own yolo11n.onnx is profiled at 256 as a check of
         the export (read only; GMACs must match, params may differ by the anchor and stride grids that the static
         export stores as constants, 0.007 M for n); Autoware's ONNX at 256 split into detection only (shared + detection head) and
         total (with the segmentation head). The committed M03 onnx_profile.csv is not touched.
         Thresholds chosen on the evaluation frames (P5; see heldout_thresholds.py); nuScenes mini.
Inputs:  M06 data/zoo_cache/{aw_tiles_dets.csv, y11n_fp32_dets.csv, y11s_fp32_dets.csv, y11m_fp32_dets.csv,
         probes_run_log.json, size_ladder_run_log.json}, data/baseline_cache/{gt.csv, autoware_dets.csv},
         results/{zoo_summary.csv, probes_summary.csv}; data/models/yolo11/yolo11{n,s,m}.onnx;
         M03 data/weights/yolo11n.onnx; Autoware's ONNX (baseline/autoware_yolox_nuscenes.py MODEL).
Outputs: M06 results/checks_size_ladder.csv (detector, threshold, FP reached, recall, 95 % interval, params, GMACs),
         results/checks_size_ladder_differences.csv (paired differences with 95 % intervals),
         results/checks_size_ladder_profile.csv (onnx_profile.py rows per model and branch). Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_analyse.py   (CPU)
"""
import datetime
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "zoo"))
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from zoo_analyse import AW, RES, TILING_NAMES, cross_tile_nms, curve, hits, load, scene_bootstrap   # noqa: E402
from zoo_fp_budget import at_fp_strict                                                              # noqa: E402
from zoo_nuscenes import CACHE                                                                      # noqa: E402
from autoware_yolox_nuscenes import MODEL as AW_ONNX, cm                                            # noqa: E402
sys.path.insert(0, os.path.join(cm.ROOT, "model_comparison", "scripts"))
from onnx_profile import profile                                                                    # noqa: E402

TIL = "n3_o50"
WDIR = os.path.join(STUDY, "data", "models", "yolo11")
DETECTORS = [("Autoware on 256 px tiles", "aw_tiles_dets.csv", "probes_run_log.json"),
             ("YOLO11n FP32", "y11n_fp32_dets.csv", "probes_run_log.json"),
             ("YOLO11s FP32", "y11s_fp32_dets.csv", "size_ladder_run_log.json"),
             ("YOLO11m FP32", "y11m_fp32_dets.csv", "size_ladder_run_log.json")]


def profile_rows():
    """onnx_profile.profile() rows in the format of its own --csv output."""
    jobs = [("YOLO11n FP32", os.path.join(WDIR, "yolo11n.onnx"), None),
            ("YOLO11s FP32", os.path.join(WDIR, "yolo11s.onnx"), None),
            ("YOLO11m FP32", os.path.join(WDIR, "yolo11m.onnx"), None),
            ("check: M03 yolo11n.onnx", os.path.join(cm.ROOT, "data", "weights", "yolo11n.onnx"), 256),
            ("Autoware on 256 px tiles", AW_ONNX, 256)]
    rows = []
    for name, path, size in jobs:
        r = profile(path, size)
        for b in sorted(set(r["macs"]) | set(r["params"])) + ["TOTAL"]:
            p = sum(r["params"].values()) if b == "TOTAL" else r["params"].get(b, 0)
            m = sum(r["macs"].values()) if b == "TOTAL" else r["macs"].get(b, 0)
            rows.append(dict(date=datetime.date.today().isoformat(), detector=name, model=r["model"],
                             input_hw=f"{r['input'][2]}x{r['input'][3]}", branch=b, params_M=round(p / 1e6, 4),
                             GMACs=round(m / 1e9, 4), label="MEASURED (ONNX graph count)"))
    return pd.DataFrame(rows)


def main():
    persons, aw, _, _, _, n_img = load()
    S = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    aw_fp = float(S[S.model == AW].fp_per_image.iloc[0])
    near = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    P = pd.read_csv(os.path.join(RES, "probes_summary.csv"))

    rows, hit_sets = [], {}
    hit_sets["Autoware full"] = hits(persons, aw[aw.score > 0.35], 0.3)[near]
    rows.append(dict(detector="Autoware full", tiling="full", threshold=0.35, fp_per_image=aw_fp))
    for name, f, logf in DETECTORS:
        log = json.load(open(os.path.join(CACHE, logf)))
        if log.get(f, {}).get("images") != n_img:
            raise SystemExit(f"{f}: run log covers {log.get(f, {}).get('images')} images, the baseline {n_img}")
        c = pd.read_csv(os.path.join(CACHE, f))
        dn = cross_tile_nms(c[(c["size"] == 256) & (c.til == TILING_NAMES.index(TIL))])    # as probes_analyse.add
        sc, rec, fp, _ = curve(persons, dn, n_img)
        _, thr, fp_eq = at_fp_strict(sc, rec, fp, aw_fp)
        h = hits(persons, dn[dn.score >= thr] if thr is not None else dn.iloc[:0], 0.3)[near]
        hit_sets[name] = h
        rows.append(dict(detector=name, tiling=TIL, threshold=thr, fp_per_image=fp_eq))
        ref = P[(P.detector == name) & (P.tiling == TIL)]
        if len(ref):
            assert abs(h.mean() - ref.recall_0_50.iloc[0]) < 1e-3, f"{name}: {h.mean():.4f} vs probes_summary.csv"
    names = [d[0] for d in DETECTORS]
    pairs = ([("Autoware on 256 px tiles", n) for n in names[1:]]
             + [("YOLO11s FP32", "YOLO11n FP32"), ("YOLO11m FP32", "YOLO11n FP32"), ("YOLO11m FP32", "YOLO11s FP32")])
    B, n_s = scene_bootstrap(persons, hit_sets, pairs)
    R = pd.DataFrame(rows)
    rec = B[B.quantity.str.startswith("recall ")].assign(detector=lambda d: d.quantity.str[len("recall "):])
    R = R.merge(rec[["detector", "value", "ci95_low", "ci95_high"]].rename(columns={"value": "recall_0_50"}),
                on="detector")

    Pr = profile_rows()
    chk = Pr[(Pr.detector == "check: M03 yolo11n.onnx") & (Pr.branch == "TOTAL")].iloc[0]
    own = Pr[(Pr.detector == "YOLO11n FP32") & (Pr.branch == "TOTAL")].iloc[0]
    # the static 256 px export stores the anchor and stride grids (6,720 values for n) as constants, which
    # onnx_profile counts as params; M03's dynamic export computes them at run time. MACs must match exactly.
    assert abs(chk.GMACs - own.GMACs) < 1e-3 and abs(chk.params_M - own.params_M) < 0.01, "export differs from M03 yolo11n.onnx"
    tot = Pr[Pr.branch == "TOTAL"].set_index("detector")
    awp = Pr[Pr.detector == "Autoware on 256 px tiles"]
    det_only = awp[awp.branch.isin(["shared", "output"])][["params_M", "GMACs"]].sum()
    R["params_M_256"] = R.detector.map(tot.params_M)
    R["GMACs_256"] = R.detector.map(tot.GMACs)
    R.loc[R.detector == "Autoware on 256 px tiles", ["params_M_256", "GMACs_256"]] = det_only.round(4).to_list()
    R["profile_note"] = R.detector.map({"Autoware on 256 px tiles": "detection only (shared + detection head) at 256 px; "
                                        "the probe ran it in a 3 x 3 mosaic on its 960 px input"})

    D = B[B.quantity.str.startswith("difference")].copy()
    os.makedirs(RES, exist_ok=True)
    R.round(4).to_csv(os.path.join(RES, "checks_size_ladder.csv"), index=False)
    D.round(4).to_csv(os.path.join(RES, "checks_size_ladder_differences.csv"), index=False)
    Pr.to_csv(os.path.join(RES, "checks_size_ladder_profile.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"n3_o50 tiles at 256 px, pedestrians 0 to 50 m, at Autoware's {aw_fp:.4f} FP per camera image "
          f"(MEASURED; scene bootstrap over {n_s} scenes):")
    print(R.round(3).to_string(index=False))
    print("\nPaired differences:"); print(D.round(3).to_string(index=False))
    print("\nProfile (onnx_profile.py):"); print(Pr.to_string(index=False))


if __name__ == "__main__":
    main()
