#!/usr/bin/env python3
"""
interfaces.py -- What every architecture costs: link bandwidth, edge compute, central compute.

Each architecture needs, per sensor, the MOST ABSTRACT interface level that still allows its central
operator (any lower level would also work, at more bandwidth):

    level   camera                          LiDAR                         radar
    L0      JPEG image (central detector)   full sweep
    L1                                      obstacle points               radar point cloud
    L2      2D ROIs from the node(s)        clusters as point sets
    L3      3D objects lifted on the node   fitted boxes                  clustered objects

Bytes per message = header + count x item size (layouts ASSUMED in configs/constants.yaml; counts
MEASURED per keyframe by run_fusion.py, ROI counts before cross-node NMS because each node sends its own).
JPEG size = mean of the nuScenes keyframe files (MEASURED). Rates: camera 12 Hz, LiDAR 20 Hz, radar 13 Hz,
the nuScenes rates [1]; nodes running at 30 Hz scale their camera rows by 30 / 12.

Compute
    DNN GFLOPs per second, edge and central (YOLO11n per 256 px node inference or per 1280 px image,
    MEASURED via h3), and CPU ms per keyframe of the non-DNN stages (MEASURED on the laptop by
    run_fusion.py, Python; relative cost only), split into edge and central by where the stage runs.

    python M03_offline_analysis/fusion/interfaces.py      -> results/fusion/costs.csv
"""

import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402
import data as D                                              # noqa: E402
import edge_camera as EC                                      # noqa: E402

RATE = {"camera": cm.C("nusc_cam_fps"), "lidar": cm.C("lidar_fps"), "radar": cm.C("radar_fps")}
NODES_PER_CAM = {"n1": 1, "t116": 12}
LIDAR_STAGES = ["lidar L1 ground removal", "lidar L2 clustering", "lidar L3 box fit + class"]
LIDAR_EDGE_UPTO = {"L0": 0, "L1": 1, "L2": 2, "L3": 3}


def required_levels(arch):
    """(camera level, LiDAR level, radar level, camera source) for an architecture name; None = unused."""
    src = re.search(r"\[(\w+)\]", arch)
    src = src.group(1) if src else None
    base = arch.split("[")[0]
    table = {"C": ("L3", None, None), "L": (None, "L3", None), "R": (None, None, "L3"),
             "LR_late": (None, "L3", "L3"), "LR_attach": (None, "L3", "L1"),
             "CL_late": ("L3", "L3", None), "CL_roiobj": ("L2", "L3", None), "CL_roicluster": ("L2", "L2", None),
             "CL_roidepth": ("L2", "L1", None), "CL_paint": ("L2mask", "L1", None),
             "CR_late": ("L3", None, "L3"), "CR_roi": ("L2", None, "L1"),
             "CLR_late": ("L3", "L3", "L3"), "CLR_autoware": ("L2", "L2", "L1"), "CLR_mid": ("L2", "L1", "L1"),
             "CLR_paint": ("L2mask", "L1", "L1")}
    c, l, r = table[base]
    if c and src == "full1280":
        c = "L0"                                              # the detector runs centrally on the image
    return c, l, r, src


def jpeg_bytes():
    frames = D.frames()
    sizes = [os.path.getsize(os.path.join(cm.NUSC_ROOT, c.file)) for f in frames for c in f.cams.values()]
    return float(np.mean(sizes))


def roi_counts():
    """Mean ROIs per camera image before cross-node NMS (score >= 0.35), per camera source."""
    from nuscenes_detectors import DETECTORS, TILING_NAMES
    p = EC._load_preds()
    out = {}
    n_img = len(D.frames()) * len(D.CAMS)
    for s, (det, til) in EC.SOURCES.items():
        q = p[(p[:, 1] == DETECTORS.index(det)) & (p[:, 2] == TILING_NAMES.index(til)) & (p[:, 8] >= 0.35)]
        out[s] = len(q) / n_img
    return out


def mask_bytes():
    """Mean compressed mask bytes per node message, per source (MEASURED by edge_seg.py)."""
    path = os.path.join(cm.ROOT, "results", "fusion", "mask_bytes.csv")
    return pd.read_csv(path).groupby("source").bytes.mean().to_dict() if os.path.exists(path) else {}


def seg_gflops():
    import json
    path = os.path.join(cm.ROOT, "results", "fusion", "seg_gflops.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def costs(summary, counts, timing):
    H, roi, obj = cm.C("msg_header_bytes"), cm.C("roi_bytes"), cm.C("obj3d_bytes")
    lp, rp, ch = cm.C("lidar_bytes_per_point"), cm.C("radar_point_bytes"), cm.C("cluster_header_bytes")
    jpg, rois, mb, sg = jpeg_bytes(), roi_counts(), mask_bytes(), seg_gflops()
    ms = timing.set_index("stage").ms_mean
    n = counts.mean(numeric_only=True)
    ncam = len(D.CAMS)
    rows = []
    for arch in summary.arch:
        c, l, r, src = required_levels(arch)
        cam_b = lid_b = rad_b = 0.0
        edge_gf = central_gf = edge_ms = central_ms = 0.0
        if c:
            nodes = NODES_PER_CAM.get(src, 1)
            per_cam = rois[src]
            if c == "L0":
                cam_b = ncam * (jpg + H)
                central_gf = ncam * cm.C("yolo11n_gflops_1280") * RATE["camera"]
            elif c == "L2mask":                               # masks only, SegFormer-B0 instead of YOLO on the node
                cam_b = ncam * nodes * (H + mb.get(src, np.nan))
                edge_gf = ncam * nodes * sg.get(src, np.nan) * RATE["camera"]
            else:
                item = obj if c == "L3" else roi
                cam_b = ncam * (nodes * H + per_cam * item)
                edge_gf = ncam * nodes * cm.C("yolo11n_gflops_256") * RATE["camera"]
            lift = ms.get(f"camera lift ({src})", 0.0) if c != "L2mask" else 0.0
            if c == "L3":
                edge_ms += lift
            else:
                central_ms += lift
        if l:
            lid_b = H + {"L0": n.lidar_L0_points * lp, "L1": n.lidar_L1_points * lp,
                         "L2": n.lidar_L2_points * lp + n.lidar_L2_clusters * ch, "L3": n.lidar_L3_objects * obj}[l]
            k = LIDAR_EDGE_UPTO[l]
            edge_ms += sum(ms[s] for s in LIDAR_STAGES[:k])
            central_ms += sum(ms[s] for s in LIDAR_STAGES[k:])
        if r:
            rad_b = 5 * H + (n.radar_L1_points * rp if r == "L1" else n.radar_L3_objects * obj)
            if r == "L3":                                     # clustering on the radar; with L1 the central
                edge_ms += ms["radar L3 clustering"]          # operators use the points directly
        central_ms += ms.get(f"central: {arch}", 0.0)
        mbit = {k: b * 8 * RATE[s] / 1e6 for k, b, s in (("camera", cam_b, "camera"), ("lidar", lid_b, "lidar"),
                                                        ("radar", rad_b, "radar"))}
        rows.append(dict(arch=arch, camera_level=c, lidar_level=l, radar_level=r,
                         camera_mbit_s=mbit["camera"], lidar_mbit_s=mbit["lidar"], radar_mbit_s=mbit["radar"],
                         total_mbit_s=sum(mbit.values()), edge_dnn_gflops_s=edge_gf, central_dnn_gflops_s=central_gf,
                         edge_cpu_ms=edge_ms, central_cpu_ms=central_ms))
    return pd.DataFrame(rows)


def main():
    out = cm.out_dir("fusion")
    summary = pd.read_csv(os.path.join(out, "summary.csv"))
    counts = pd.read_csv(os.path.join(out, "counts.csv"))
    timing = pd.read_csv(os.path.join(out, "timing.csv"))
    c = costs(summary, counts, timing)
    c.to_csv(os.path.join(out, "costs.csv"), index=False, float_format="%.4f")
    n = counts.mean(numeric_only=True)
    print(f"mean per keyframe (MEASURED): JPEG {jpeg_bytes() / 1e3:.0f} kB per camera image; ROIs per image "
          f"{', '.join(f'{k} {v:.1f}' for k, v in roi_counts().items())}")
    print("LiDAR " + ", ".join(f"{k} {v:.0f}" for k, v in n.items() if k.startswith("lidar")) +
          "; radar " + ", ".join(f"{k} {v:.0f}" for k, v in n.items() if k.startswith("radar")))
    print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
