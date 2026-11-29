#!/usr/bin/env python3
"""
sensitivity.py -- How each fusion level reacts to imperfections (runs run_fusion.py once per condition).

Conditions (each changes ONE thing against the baseline run, summary.csv):
    yaw0.2 / yaw0.5 / yaw1.0   camera extrinsic yaw error of +-0.2 / 0.5 / 1.0 deg per camera (ASSUMED range;
                               0.2 deg is the study's nominal extrinsic error, constants.yaml)
    beams16 / beams8           every 2nd / 4th LiDAR beam kept: a cheaper 16- or 8-beam LiDAR (emulated)
    radar3                     3 radar sweeps accumulated instead of 1
    fail_lidar / fail_radar / fail_cameras   that sensor delivers nothing (graceful degradation)

Output: results/fusion/summary_<condition>.csv per run and results/fusion/sensitivity.csv
(recall, class-aware recall, mAP per architecture and condition, and the change against the baseline).
CPU only, about 4 min per condition.

    python M03_offline_analysis/fusion/sensitivity.py [--collect-only]
"""

import argparse
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402

CONDITIONS = {"yaw0.2": ["--cam-yaw-err", "0.2"], "yaw0.5": ["--cam-yaw-err", "0.5"], "yaw1.0": ["--cam-yaw-err", "1.0"],
              "beams16": ["--ring-step", "2"], "beams8": ["--ring-step", "4"], "radar3": ["--radar-sweeps", "3"],
              "fail_lidar": ["--fail", "lidar"], "fail_radar": ["--fail", "radar"], "fail_cameras": ["--fail", "cameras"]}
METRICS = ["recall", "recall_cls", "precision_cls", "mAP", "err_mean"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect-only", action="store_true")
    a = p.parse_args()
    out = cm.out_dir("fusion")
    if not a.collect_only:
        for tag, args in CONDITIONS.items():
            print(f"--- {tag}: {' '.join(args)}", flush=True)
            r = subprocess.run([sys.executable, os.path.join(HERE, "run_fusion.py"), "--tag", tag, *args],
                               capture_output=True, text=True)
            print(r.stdout.splitlines()[-1] if r.returncode == 0 else r.stderr[-2000:], flush=True)
    base = pd.read_csv(os.path.join(out, "summary.csv")).set_index("arch")[METRICS]
    rows = []
    for tag in CONDITIONS:
        path = os.path.join(out, f"summary_{tag}.csv")
        if not os.path.exists(path):
            continue
        s = pd.read_csv(path).set_index("arch")[METRICS]
        for arch in s.index:
            row = {"condition": tag, "arch": arch}
            for m in METRICS:
                row[m] = s.at[arch, m]
                row[f"d_{m}"] = s.at[arch, m] - base.at[arch, m] if arch in base.index else float("nan")
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "sensitivity.csv"), index=False, float_format="%.4f")
    piv = df.pivot(index="arch", columns="condition", values="d_mAP").round(3)
    print("change in mAP against the baseline (MEASURED):")
    print(piv.to_string())


if __name__ == "__main__":
    main()
