#!/usr/bin/env python3
"""
other_obstacles.py -- Does each architecture still report obstacles OUTSIDE the trained classes?

The main evaluation scores vehicles and pedestrians only; bicycles, motorcycles, barriers, traffic cones,
debris and other movable objects were 'ignore' regions. Autoware planning must still stop for them
(obstacle stop, AEB), so here they are the targets: an architecture 'sees' such an object when ANY of its
output objects (any class, UNKNOWN included) lies within 2 m + 5 % of range of it (Hungarian, as
evaluate.match_within). Within 50 m, all 404 keyframes. MEASURED.

    python many_nodes_study/fusion/other_obstacles.py  -> results/fusion/other_obstacles.csv
"""

import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402
import data as D                                              # noqa: E402
import edge_camera as EC                                      # noqa: E402
import evaluate as EV                                         # noqa: E402
import run_fusion as RF                                       # noqa: E402

ARCHS = ["C[full1280]", "C[t116]", "L", "R", "CL_late[t116]", "CL_roidepth[t116]", "CL_paint[t116]",
         "CLR_autoware[full1280]", "CLR_late[t116]"]


def kind(cat):
    for k in ("bicycle", "motorcycle", "barrier", "trafficcone", "debris", "pushable_pullable", "bicycle_rack"):
        if k in cat:
            return k
    return "other"


def obstacle_hits(fr, dets):
    """(kinds, hit flags) for the non-target obstacles of one keyframe within 50 m."""
    obs = [g for g in fr.gt if g["group"] == "ignore" and math.hypot(g["x"], g["y"]) <= D.MAX_RANGE]
    if not obs:
        return [], np.zeros(0, bool)
    gx = np.array([[g["x"], g["y"]] for g in obs])
    gate = EV.gate_default(np.hypot(gx[:, 0], gx[:, 1]))
    hit = np.zeros(len(obs), bool)
    if dets:
        dx = np.array([[d["x"], d["y"]] for d in dets])
        for gi, _ in EV.match_within(np.linalg.norm(gx[:, None] - dx[None], axis=2), gate):
            hit[gi] = True
    return [kind(g["category"]) for g in obs], hit


def main():
    frames = D.frames()
    tables = {s: EC.rois(s) for s in RF.CAM_SOURCES}
    P = RF.pipelines()
    rows = []
    for i, fr in enumerate(frames):
        e = RF.edge_outputs(fr, tables, RF.Timer(), index=i)
        obs = [g for g in fr.gt if g["group"] == "ignore" and math.hypot(g["x"], g["y"]) <= D.MAX_RANGE]
        if not obs:
            continue
        gx = np.array([[g["x"], g["y"]] for g in obs])
        gate = EV.gate_default(np.hypot(gx[:, 0], gx[:, 1]))
        for a in ARCHS:
            dets = P[a][1](e)
            hit = np.zeros(len(obs), bool)
            if dets:
                dx = np.array([[d["x"], d["y"]] for d in dets])
                for gi, _ in EV.match_within(np.linalg.norm(gx[:, None] - dx[None], axis=2), gate):
                    hit[gi] = True
            rows += [dict(arch=a, kind=kind(g["category"]), hit=h) for g, h in zip(obs, hit)]
        if (i + 1) % 100 == 0:
            print(f"frame {i + 1}/{len(frames)}")
    df = pd.DataFrame(rows)
    tab = df.pivot_table(index="arch", columns="kind", values="hit", aggfunc="mean").reindex(ARCHS)
    tab["all"] = df.groupby("arch").hit.mean().reindex(ARCHS)
    n = df[df.arch == ARCHS[0]].kind.value_counts()
    out = cm.out_dir("fusion")
    tab.to_csv(os.path.join(out, "other_obstacles.csv"), float_format="%.4f")
    print("objects per kind:", n.to_dict())
    print("share seen by any output object (MEASURED):")
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main()
