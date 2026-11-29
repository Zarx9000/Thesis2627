#!/usr/bin/env python3
"""
export_model.py -- Compact per-architecture performance model for the Monte Carlo simulator (sim/).

From results/fusion/gt_records.csv.gz (baseline run) per architecture and class (vehicle, pedestrian):
    p_detect   recall per 5 m range bin (0 to 50 m), class-agnostic match at 2 m + 5 % of range, with the
               number of GT objects per bin (bins with fewer than 20 objects are marked unreliable)
    p_class    the same with the class-aware match
    sigma      mean |radial| and |lateral| position error of the matched pairs per 10 m bin
A table, not a fitted curve: LiDAR recall is not monotonic in range (near objects merge into large
clusters), which a logistic in range would hide.

    python M03_offline_analysis/fusion/export_model.py   -> results/fusion/fusion_model.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402

EDGES = np.arange(0, 55, 5)
SIGMA_EDGES = np.arange(0, 60, 10)


def _clean(a):
    return [None if not np.isfinite(x) else round(float(x), 4) for x in a]


def main():
    out = cm.out_dir("fusion")
    g = pd.read_csv(os.path.join(out, "gt_records.csv.gz"))
    for c in ("hit_default", "hit_cls"):
        g[c] = g[c].fillna(False).astype(bool)
    model = {"_about": "MEASURED on nuScenes mini (404 keyframes) by fusion/run_fusion.py; relative use only, see "
                       "the representativeness notes in report.md. Bins are [lo, hi) metres from the ego origin.",
             "range_edges_m": EDGES.tolist(), "sigma_edges_m": SIGMA_EDGES.tolist(), "architectures": {}}
    for arch, ga in g.groupby("arch", sort=False):
        entry = {}
        for grp, gg in ga.groupby("group"):
            b = np.digitize(gg.range, EDGES) - 1
            n = np.bincount(b, minlength=len(EDGES) - 1)[:len(EDGES) - 1]
            hit = np.bincount(b, weights=gg.hit_default, minlength=len(EDGES) - 1)[:len(EDGES) - 1]
            cls = np.bincount(b, weights=gg.hit_cls, minlength=len(EDGES) - 1)[:len(EDGES) - 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                entry[grp] = {"p_detect": _clean(hit / n), "p_class": _clean(cls / n),
                              "n": n.tolist(), "reliable": (n >= 20).tolist()}
            m = gg[gg.hit_default]
            sb = np.digitize(m.range, SIGMA_EDGES) - 1
            entry[grp]["sigma_radial_m"] = [round(float(m.err_radial[sb == k].abs().mean()), 3) if (sb == k).any() else None
                                            for k in range(len(SIGMA_EDGES) - 1)]
            entry[grp]["sigma_lateral_m"] = [round(float(m.err_lateral[sb == k].abs().mean()), 3) if (sb == k).any() else None
                                             for k in range(len(SIGMA_EDGES) - 1)]
        model["architectures"][arch] = entry
    path = os.path.join(out, "fusion_model.json")
    with open(path, "w") as f:
        json.dump(model, f, indent=1, allow_nan=False, default=lambda x: None)
    print(f"{len(model['architectures'])} architectures written to {path}")


if __name__ == "__main__":
    main()
