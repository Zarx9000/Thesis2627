#!/usr/bin/env python3
"""
fit_curves.py -- Recall-vs-pixels curves of the node and REF detectors fitted on the CARLA Tier 1 data (MEASURED).

Every image in which a target is visible (metrics.score_arm rule) gives one observation (visible box height in
network pixels, detected yes / no). The parent study's maximum-likelihood logistic fit (common.fit_logistic:
P = pmax / (1 + exp(-(a + b ln h)))) is applied per detector (node arms: YOLO11n at the node input; REF: 1280 px)
and class (person, vehicle). Box noise: relative edge residuals of matched detections vs the GT box (std).
False positives per image from the same episodes. Output: carla_checks/perception_model.json (replaces the
nuScenes placeholder) and carla_checks/runs/<run>/curves.json; the old file is kept as perception_model_nuscenes.json.

    python carla_checks/fit_curves.py carla_checks/runs/pilot
"""
import glob
import json
import os
import shutil
import sys

import numpy as np

import cc
import metrics as M

from paths import MANY_NODES  # noqa: E402
sys.path.insert(0, MANY_NODES)
import common as cm                                            # noqa: E402


def collect(run):
    data = {("node", "person"): [], ("node", "vehicle"): [], ("conv", "person"): [], ("conv", "vehicle"): []}
    resid = {"node": [], "conv": []}
    fp = {"node": [0, 0], "conv": [0, 0]}
    for mpath in sorted(glob.glob(os.path.join(run, "S*_*", "*", "meta.json"))):
        d = os.path.dirname(mpath)
        meta = json.load(open(mpath))
        if meta["scenario"] == "S0":
            continue
        kind = "conv" if meta["arm"].startswith("REF") else "node"
        st = "det1280" if kind == "conv" else "det"
        if not os.path.exists(os.path.join(d, f"detections_{st}.jsonl")):
            continue
        cls = {t: ("person" if meta["scenario"] in ("S1", "S6", "S7") else "vehicle") for t in meta["targets"]}
        meta, poses, gt, det, mounts = M.load_arm(d, st)
        tids = {k: str(v) for k, v in meta["target_carla_ids"].items() if k in meta["targets"]}
        for g in gt:
            dets = det.get((g["camera"], g["frame"]), [])
            fp[kind][1] += 1
            fp[kind][0] += sum(1 for b in dets if not any(M.iou(b[:4], bx[:4]) >= 0.3 for bx in g["boxes"].values()))
            for name, tid in tids.items():
                box = g["boxes"].get(tid)
                if box is None or box[3] - box[1] < 4:
                    continue
                h = box[3] - box[1]
                if kind == "conv":
                    h *= 1280 / 1600                           # REF masks are in 1600 px sensor pixels; the detector sees 1280 px
                hits = [b for b in dets if M.iou(b[:4], box[:4]) >= 0.3]
                data[(kind, cls[name])].append((h, 1 if hits else 0))
                if hits:
                    b = max(hits, key=lambda b: M.iou(b[:4], box[:4]))
                    w_, h_ = box[2] - box[0], box[3] - box[1]
                    resid[kind] += [(b[0] - box[0]) / w_, (b[2] - box[2]) / w_, (b[1] - box[1]) / h_, (b[3] - box[3]) / h_]
    return data, resid, fp


def main():
    run = sys.argv[1]
    data, resid, fp = collect(run)
    out = dict(source=f"CARLA Tier 1 fit (MEASURED) on {run}", node={}, conv={})
    for (kind, cls), obs in data.items():
        if len(obs) < 20 or len({o[1] for o in obs}) < 2:
            out[kind][cls] = dict(note=f"too few observations ({len(obs)})")
            continue
        h, hit = np.array(obs, float).T
        f = cm.fit_logistic(h, hit)
        out[kind][cls] = dict(a=f["a"], b=f["b"], pmax=f["pmax"], h50=f["h50"], h90=f["h90"], n=f["n"])
    for kind in ("node", "conv"):
        out[f"box_sigma_frac_{kind}"] = float(np.std(resid[kind])) if resid[kind] else None
        out[f"fp_per_image_{kind}"] = fp[kind][0] / max(fp[kind][1], 1)
    out["box_sigma_frac"] = out["box_sigma_frac_node"] or 0.05
    json.dump(out, open(os.path.join(run, "curves.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    # sanity gate: enough observations and a plausible slope (the parent nuScenes fits have b = 2 to 5); otherwise keep
    # the previous model (the pilot's REF fit gave b = 1189 from 262 observations: a step, not a curve)
    ok = all("a" in out[k].get(c, {}) and out[k][c]["n"] >= 500 and 0.5 <= out[k][c]["b"] <= 15
             for k in ("node", "conv") for c in ("person", "vehicle"))
    target = os.path.join(cc.ROOT, "carla_checks", "perception_model.json")
    if ok:
        if not os.path.exists(target.replace(".json", "_nuscenes.json")):
            shutil.copy(target, target.replace(".json", "_nuscenes.json"))
        json.dump(out, open(target, "w"), indent=1)
        print("perception_model.json updated")
    else:
        print("not all four curves fitted: perception_model.json left unchanged")


if __name__ == "__main__":
    main()
