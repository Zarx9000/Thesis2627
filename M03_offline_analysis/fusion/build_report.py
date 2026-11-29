#!/usr/bin/env python3
"""
build_report.py -- Builds the visual report page from the result files (no number typed by hand).

Reads results/fusion/{summary,costs,bundles,sensitivity,other_obstacles,traffic_lights,scaling}.csv and
scaling_model.json, injects them as one JSON block into fusion/report_template.html and writes
figures/fusion_report.html (the file that is published as the web report).

    python M03_offline_analysis/fusion/build_report.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402


def records(df):
    return json.loads(df.replace({np.nan: None}).to_json(orient="records"))


def main():
    out = cm.out_dir("fusion")
    rd = lambda n: pd.read_csv(os.path.join(out, n))             # noqa: E731
    summary = rd("summary.csv").merge(rd("costs.csv"), on="arch")
    keep = ["arch", "description", "recall", "recall_ci_lo", "recall_ci_hi", "recall_cls", "precision_cls", "recall_gate_1m",
            "mAP", "recall_0_10", "recall_10_20", "recall_20_30", "recall_30_50", "total_mbit_s", "camera_mbit_s",
            "lidar_mbit_s", "radar_mbit_s", "edge_dnn_gflops_s", "central_dnn_gflops_s", "camera_level", "lidar_level",
            "radar_level"]
    sens = rd("sensitivity.csv")[["condition", "arch", "mAP", "d_mAP", "recall"]]
    other = rd("other_obstacles.csv")
    data = {
        "archs": records(summary[keep]),
        "bundles": records(rd("bundles.csv")),
        "sensitivity": records(sens),
        "other": records(other.rename(columns={other.columns[0]: "arch"})),
        "tl": records(rd("traffic_lights.csv")),
        "scaling": records(rd("scaling.csv")),
        "model": json.load(open(os.path.join(out, "scaling_model.json"))),
        "refs": {str(k): v for k, v in cm.references().items()},
        "consts": {k: {"value": cm.C(k), "label": cm.label(k)} for k in
                   ("orin_int8_tops", "orin_mem_bw_gb_s", "dnn_utilisation", "modern_cameras", "modern_cam_mpx",
                    "node_power_w", "tl_head_width_m", "tl_min_px", "nusc_cam_fps", "lidar_fps")},
    }
    tpl = open(os.path.join(HERE, "report_template.html"), encoding="utf-8").read()
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    if "—" in html:
        sys.exit("em dash found in the report")
    path = os.path.join(cm.ROOT, "figures", "fusion_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"{path} ({len(html) / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
