#!/usr/bin/env python3
"""
p2_curve_swap.py -- interim tests P2 and P4: the requirement-driven layout (r1) with M06's curves and Autoware's
detector as the conventional reference, under the relative and an absolute recall criterion.

Purpose: r1_requirement_layout.py sizes node layouts from a recall-vs-pixels curve of YOLO11n int8 at score 0.25
         (P2: not the operating point of a deployable node) and checks the 6-camera rig with YOLO11n float32 at
         1280 px (P4: not Autoware's detector). Its criterion is relative: a detector must reach 90 % (h90) or 50 %
         (h50) of ITS OWN plateau pmax, so a weaker model with a lower plateau is not penalised. This script reruns
         r1's solver (imported, not copied) with:
           curves   M03 original (check: must reproduce r1_requirement_layout.csv), and M06's
                    (M06 zoo/zoo_detect_curves.py): node YOLO11n int8 and ST YOLOX-nano at equal FP, reference
                    Autoware YOLOX-s+ 960 px at its deployed 0.35;
           criteria relative h90 / h50 (as r1), and absolute: in every sector the node must reach the per-frame
                    recall T of fully visible pedestrians that the conventional 6-camera rig reaches there with
                    Autoware's detector, minus a margin X (decision D4): X = 0, 0.05, 0.10, 0.20. The rig's recall
                    comes from Autoware's curve on full images (primary: the rig sees full images) and, as a
                    sensitivity, from the curve pooled with the downscaled images (more small-pixel data). A node
                    curve whose plateau is below T cannot meet the sector with any lens.
         Equal FP per vehicle (M06 zoo_fp_budget.py): for each N on a grid, the node curve refitted at a threshold
         that gives each node rig FP / N; the layout is consistent when the solver, with that curve, needs at most N
         nodes (urban_50, X = 0 and 0.05, full-image target).
         Caveats: the main node curves are at an equal-FP threshold per camera image, so N nodes give about N / 6
         times the rig's false positives (the per-vehicle check above addresses this); thresholds chosen on the
         evaluation frames (P5); single-frame recall,
         no tracking; pedestrians only, nuScenes mini, fully visible (80 to 100 %) persons.
         Requirement sets, lens catalogue, pedestrian height (1.75 m) and overlap as in r1 (all ASSUMED there).
Inputs:  configs/sensor_configs.yaml (requirements, lens catalogue); results/calibration/detect_model_nuscenes.json
         (M03 curves); ../M06_node_perception_model/results/detect_model_m06.json (M06 curves) and
         zoo_fp_budget_plateau.csv (curves at an equal FP budget per vehicle; optional).
Outputs: results/analytic/p2_curve_swap.csv (one row per curve, criterion, requirement, overlap: nodes or
         "infeasible", sectors that fail), results/analytic/p2_rig_recall.csv (per sector: the rig's range and
         absolute recall under each reference curve), results/analytic/p2_fp_budget_layout.csv (the per-vehicle
         consistency check). Printed tables. r1's own outputs are not touched.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M03_offline_analysis/analytic/p2_curve_swap.py
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import common as cm                                                         # noqa: E402
from r1_requirement_layout import solve                                    # noqa: E402

M06_CURVES = os.path.join(os.path.dirname(cm.ROOT), "M06_node_perception_model", "results", "detect_model_m06.json")
M06_FP_BUDGET = os.path.join(os.path.dirname(cm.ROOT), "M06_node_perception_model", "results", "zoo_fp_budget_plateau.csv")
RIG = {"forward": (64.6,), "front-left": (64.6,), "front-right": (64.6,), "rear": (89.3,)}   # nuScenes camera HFOV
MARGINS = (0.0, 0.05, 0.10, 0.20)


def h_for(p, m):
    """Network pixels at which the curve reaches ABSOLUTE recall p (None if p >= plateau)."""
    if p >= m["pmax"] or not m["b"] > 0:                                  # unreachable, or a degenerate fit
        return None
    return math.exp((math.log(p / (m["pmax"] - p)) - m["a"]) / m["b"])


def sector_range(req, s):
    v = req["speed_kmh"] / 3.6
    stop = cm.stopping_distance(v) + v * cm.C("confirm_frames") / cm.C("node_fps")
    return stop if s["range"] == "stopping" else float(s["range"])


def per_sector_solve(req, h_req_by_sector, overlap, lenses):
    """r1's solver per sector (its node count is a per-sector sum, so this equals one call with equal h_req)."""
    total, mix, failed = 0, {}, []
    for s in req["sectors"]:
        h = h_req_by_sector[s["name"]]
        if h is None:
            failed.append(s["name"]); continue
        res = solve({**req, "sectors": [s]}, h, overlap, lenses)
        if res is None:
            failed.append(s["name"]); continue
        for lens, (c, _) in res[0].items():
            mix[lens] = mix.get(lens, 0) + c
            total += c
    return total, mix, failed


def main():
    cfg = cm.load()
    lenses, H = cfg["lens_catalogue_deg"], cm.C("ped_height_m")
    m03 = json.load(open(os.path.join(cm.ROOT, "results", "calibration", "detect_model_nuscenes.json")))
    m06 = json.load(open(M06_CURVES))
    nodes = {"M03 YOLO11n int8 @0.25 (original)": m03["person"],
             "M06 YOLO11n int8 equal FP": m06["node_y11n_eqfp"]["person"],
             "M06 ST YOLOX-nano equal FP (deployable)": m06["node_st_eqfp"]["person"]}
    refs = {"M03 YOLO11n fp32 1280 (original)": (m03["conv"]["person"], 1280),
            "Autoware YOLOX-s+ 960 @0.35, full images": (m06["conv_autoware_full"]["person"], 960),
            "Autoware YOLOX-s+ 960 @0.35, pooled scales": (m06["conv_autoware"]["person"], 960)}
    targets = {"full": "Autoware YOLOX-s+ 960 @0.35, full images",       # primary: the rig sees full images
               "pooled": "Autoware YOLOX-s+ 960 @0.35, pooled scales"}   # sensitivity: more small-pixel data

    # the conventional rig: range and absolute recall per sector under each reference
    rig = []
    for rname, req in cfg["requirements"].items():
        for s in req["sectors"]:
            R = sector_range(req, s)
            for ref, (m, w) in refs.items():
                h = H * cm.focal_px(w, RIG[s["name"]][0]) / R
                rig.append(dict(requirement=rname, sector=s["name"], range_m=R, reference=ref, h_px=h,
                                recall_abs=float(cm.p_detect(h, m, ceiling=True)),
                                meets_h90=h >= m["h90"], meets_h50=h >= m["h50"]))
    RG = pd.DataFrame(rig)

    rows = []
    for rname, req in cfg["requirements"].items():
        for node_name, m in nodes.items():
            crits = [("relative h90", {s["name"]: m["h90"] for s in req["sectors"]}),
                     ("relative h50", {s["name"]: m["h50"] for s in req["sectors"]})]
            for tname, tref in targets.items():                             # absolute: rig recall under Autoware - X
                for x in MARGINS:
                    T = {s["name"]: float(RG[(RG.requirement == rname) & (RG.sector == s["name"]) &
                                             (RG.reference == tref)].recall_abs.iloc[0]) - x
                         for s in req["sectors"]}
                    crits.append((f"absolute ({tname}), rig recall - {x:.2f}", {k: h_for(t, m) for k, t in T.items()}))
            for crit, hreq in crits:
                for overlap in (1, 2):
                    n, mix, failed = per_sector_solve(req, hreq, overlap, lenses)
                    rows.append(dict(requirement=rname, node_curve=node_name, criterion=crit, overlap=overlap,
                                     nodes=n if not failed else None, failed_sectors=", ".join(failed),
                                     mix=", ".join(f"{c} x {l:g} deg" for l, c in sorted(mix.items())) if not failed else ""))
    D = pd.DataFrame(rows)
    out = cm.out_dir("analytic")
    D.to_csv(os.path.join(out, "p2_curve_swap.csv"), index=False)
    RG.round(3).to_csv(os.path.join(out, "p2_rig_recall.csv"), index=False)

    # check: the M03 original curve under the relative criteria reproduces r1
    r1 = pd.read_csv(os.path.join(out, "r1_requirement_layout.csv"))
    chk = D[D.node_curve.str.startswith("M03") & D.criterion.str.startswith("relative")]
    for r in chk.itertuples():
        ref = r1[(r1.requirement == r.requirement) & (r1.criterion == r.criterion.split()[-1]) & (r1.overlap == r.overlap)]
        assert len(ref) == 1 and int(ref.nodes.iloc[0]) == int(r.nodes), f"r1 not reproduced: {r}"
    print("check: the M03 curve under r1's relative criteria reproduces r1_requirement_layout.csv")

    # equal FP budget per VEHICLE (M06 zoo_fp_budget.py): node curve fitted at a per-node budget of rig FP / N; a
    # layout is consistent when the solver needs at most N nodes with that curve (urban_50, absolute X = 0 and 0.05,
    # full-image target)
    fb = pd.read_csv(M06_FP_BUDGET) if os.path.exists(M06_FP_BUDGET) else None
    if fb is None:
        print(f"note: {M06_FP_BUDGET} not found; per-vehicle check skipped (p2_fp_budget_layout.csv not refreshed)")
    cons = []
    if fb is not None:
        req = cfg["requirements"]["urban_50"]
        tgt = {s["name"]: float(RG[(RG.requirement == "urban_50") & (RG.sector == s["name"]) &
                                   (RG.reference == targets["full"])].recall_abs.iloc[0]) for s in req["sectors"]}
        for r in fb.itertuples():
            m = dict(a=r.a, b=r.b, pmax=r.plateau)
            for x in (0.0, 0.05):
                for overlap in (1, 2):
                    n, mix, failed = per_sector_solve(req, {k: h_for(t - x, m) for k, t in tgt.items()}, overlap, lenses)
                    cons.append(dict(model=r.model, budget_nodes=r.nodes, plateau=r.plateau, margin_x=x, overlap=overlap,
                                     nodes_needed=n if not failed else None, failed_sectors=", ".join(failed),
                                     consistent=(not failed) and n <= r.nodes,
                                     mix=", ".join(f"{c} x {l:g} deg" for l, c in sorted(mix.items())) if not failed else ""))
        C = pd.DataFrame(cons)
        C.to_csv(os.path.join(out, "p2_fp_budget_layout.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    if cons:
        print("\nEqual FP per vehicle: node count needed with the curve fitted at a budget of rig FP / N (urban_50):")
        print(C.drop(columns="mix").round(3).to_string(index=False))
    print("\nConventional 6-camera rig per sector (range ASSUMED in r1; recall MEASURED curves):")
    print(RG.round(2).to_string(index=False))
    print("\nNode counts (None = some sector cannot be met by any lens):")
    print(D.drop(columns="mix").to_string(index=False))
    print(f"written: {out}/p2_curve_swap.csv, p2_rig_recall.csv" + (", p2_fp_budget_layout.csv" if cons else ""))


if __name__ == "__main__":
    main()
