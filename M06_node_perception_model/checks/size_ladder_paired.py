#!/usr/bin/env python3
"""
size_ladder_paired.py -- paired scene-bootstrap intervals for the recall differences of the size ladder (check B).

Purpose: from the check B detections on the n3_o50 256 px tiles, the paired 95 % intervals of the recall differences
         YOLO11s - n, YOLO11m - n, YOLO11m - s, and Autoware on the tiles minus each of n, s, m. Rule of
         probes_analyse.py: cross-tile NMS (zoo_analyse.cross_tile_nms), each detector at the lowest threshold whose FP
         per camera image does not exceed Autoware's at > 0.35 (zoo_fp_budget.at_fp_strict), pedestrians 0 to 50 m,
         visibility >= 2, IoU 0.3 (zoo_analyse.hits). Bootstrap: zoo_analyse.scene_bootstrap with its defaults
         (2,000 draws, seed 0, scenes with target pedestrians), the same draws as probes_analyse.py; thresholds fixed.
         "Paired" means each draw resamples the same scenes for both detectors of a pair, so scene difficulty cancels.
         size_ladder_analyse.py already writes these differences (checks_size_ladder_differences.csv, same function
         and draws); this script gives them as one table with both recalls and asserts the two files agree.
Inputs:  M06 data/zoo_cache/{aw_tiles_dets.csv, y11n_fp32_dets.csv, y11s_fp32_dets.csv, y11m_fp32_dets.csv},
         data/baseline_cache/{gt.csv, autoware_dets.csv}, results/{zoo_summary.csv,
         checks_size_ladder_differences.csv (check)}.
Outputs: M06 results/checks_size_ladder_paired.csv (a, b, recall a, recall b, difference a - b, 95 % interval,
         scenes, draws). Printed table.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_paired.py   (CPU, about 30 s)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "zoo"))
from zoo_analyse import AW, RES, TILING_NAMES, cross_tile_nms, curve, hits, load, scene_bootstrap   # noqa: E402
from zoo_fp_budget import at_fp_strict                                                              # noqa: E402
from zoo_nuscenes import CACHE                                                                      # noqa: E402

TIL = "n3_o50"
N_BOOT = 2000                                                       # scene_bootstrap default, as probes_analyse.py
CACHES = {"Autoware on 256 px tiles": "aw_tiles_dets.csv", "YOLO11n FP32": "y11n_fp32_dets.csv",
          "YOLO11s FP32": "y11s_fp32_dets.csv", "YOLO11m FP32": "y11m_fp32_dets.csv"}
PAIRS = [("YOLO11s FP32", "YOLO11n FP32"), ("YOLO11m FP32", "YOLO11n FP32"), ("YOLO11m FP32", "YOLO11s FP32"),
         ("Autoware on 256 px tiles", "YOLO11n FP32"), ("Autoware on 256 px tiles", "YOLO11s FP32"),
         ("Autoware on 256 px tiles", "YOLO11m FP32")]


def main():
    persons, _, _, _, _, n_img = load()
    S = pd.read_csv(os.path.join(RES, "zoo_summary.csv"))
    aw_fp = float(S[S.model == AW].fp_per_image.iloc[0])
    near = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    hit_sets = {}
    for name, f in CACHES.items():
        c = pd.read_csv(os.path.join(CACHE, f))
        dn = cross_tile_nms(c[(c["size"] == 256) & (c.til == TILING_NAMES.index(TIL))])
        sc, rec, fp, _ = curve(persons, dn, n_img)
        _, thr, _ = at_fp_strict(sc, rec, fp, aw_fp)
        hit_sets[name] = hits(persons, dn[dn.score >= thr] if thr is not None else dn.iloc[:0], 0.3)[near]
    B, n_s = scene_bootstrap(persons, hit_sets, PAIRS, n_boot=N_BOOT)
    B = B.set_index("quantity")
    rows = []
    for a, b in PAIRS:
        q = B.loc[f"difference {a} minus {b}"]
        rows.append(dict(a=a, b=b, recall_a=float(hit_sets[a].mean()), recall_b=float(hit_sets[b].mean()),
                         difference_a_minus_b=q.value, ci95_low=q.ci95_low, ci95_high=q.ci95_high, scenes=n_s,
                         draws=N_BOOT))
    R = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(RES, "checks_size_ladder_differences.csv")).set_index("quantity")
    for r in rows:                                                   # same function and draws: must agree
        o = old.loc[f"difference {r['a']} minus {r['b']}"]
        assert all(abs(r[k] - o[v]) < 1e-3 for k, v in (("difference_a_minus_b", "value"), ("ci95_low", "ci95_low"),
                                                         ("ci95_high", "ci95_high"))), f"{r['a']} - {r['b']}: differs"
    R.round(4).to_csv(os.path.join(RES, "checks_size_ladder_paired.csv"), index=False)
    pd.set_option("display.width", 200)
    print(f"n3_o50, pedestrians 0 to 50 m at Autoware's {aw_fp:.4f} FP per camera image; paired scene bootstrap "
          f"({n_s} scenes, {N_BOOT} draws) (MEASURED):")
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
