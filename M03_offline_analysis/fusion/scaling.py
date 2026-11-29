#!/usr/bin/env python3
"""
scaling.py -- How central compute, memory traffic and links scale with the sensor set, per preprocessing level.

Levels (what the cameras / LiDARs send):
    L0  central  : raw camera pixels and raw LiDAR sweeps; the central unit runs the detector (at the camera's
                   native resolution, so pixels on target equal the nodes'); free space from the LiDAR
    L2  mid      : node ROIs; LiDAR obstacle points (free space from the LiDAR)            ~ bundle B1
    L2m mask     : node SegFormer masks + free-space columns; LiDAR obstacle points (paint)
    L3  late     : node objects; LiDAR boxes + polar free space                           ~ bundle B2
    L3c camera   : camera nodes only: objects + SegFormer free-space columns + unknowns, no LiDAR ~ bundle B3

Per rig (nuScenes rig MEASURED/SOURCED; modern rig = NVIDIA DRIVE Hyperion 9 sensor COUNTS [19] with ASSUMED
resolution and rates), the model gives:
    central DNN GFLOPs/s   L0: cameras x Mpx x fps x YOLO11n GFLOPs per Mpx (MEASURED, 14.96 GFLOPs per
                           1280x720 input); other levels: 0 (DNNs run on the nodes)
    share of a central SoC central DNN load / (Jetson AGX Orin 64GB INT8 TOPS [18] x ASSUMED utilisation)
    raw ingest GB/s        L0: cameras x Mpx x 1.5 B (YUV420) x fps x 2 (write + read, ASSUMED)
    links Mbit/s           camera: L0 raw YUV420 (serializer link) and JPEG (MEASURED 0.124 B/px on nuScenes);
                           other levels: per-node messages with MEASURED item counts (counts depend on the scene,
                           not on the resolution); LiDAR: points x 16 B or objects x 16 B
    edge DNN GFLOPs/s      the same detector work at equal pixels on target, moved to the nodes
                           (+ SegFormer-B0 for masks / free-space columns, MEASURED GFLOPs)
    nodes at equal px/deg  camera pixels / (256 x 256) per node (the t116 design)
    central CPU (relative) MEASURED Python stage times scaled linearly with points / objects (ASSUMED linear)

    python M03_offline_analysis/fusion/scaling.py  -> results/fusion/scaling.csv, scaling_model.json,
                                                  figures/fusion_scaling.png
"""

import functools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402

GFLOP_PER_MPX = cm.C("yolo11n_gflops_1280") / (1280 * 720 / 1e6)          # central detector, per input Mpx
GFLOP_PER_MPX_NODE = cm.C("yolo11n_gflops_256") / (256 * 256 / 1e6)       # node detector, per input Mpx
JPEG_B_PER_PX = 178e3 / (1600 * 900)                                       # MEASURED mean nuScenes JPEG
TILE_PX = 256 * 256


@functools.lru_cache(maxsize=None)
def rois_per_camera():
    """Mean ROIs per camera image of the 12-node tiling before cross-node NMS (MEASURED, interfaces.roi_counts)."""
    import interfaces
    return interfaces.roi_counts()["t116"]


def load_measured():
    out = cm.out_dir("fusion")
    counts = pd.read_csv(os.path.join(out, "counts.csv")).mean(numeric_only=True)
    timing = pd.read_csv(os.path.join(out, "timing.csv")).set_index("stage").ms_mean
    seg = json.load(open(os.path.join(out, "seg_gflops.json")))
    return counts, timing, seg


def rig(name, cams, mpx, cam_fps, lidars, lidar_pts, lidar_fps, radars):
    return dict(rig=name, cams=cams, mpx=mpx, cam_fps=cam_fps, lidars=lidars, lidar_pts=lidar_pts, lidar_fps=lidar_fps,
                radars=radars)


RIGS = [rig("nuScenes rig (6 x 1.44 Mpx, 1 LiDAR)", 6, 1.44, cm.C("nusc_cam_fps"), 1, 25737, cm.C("lidar_fps"), 5),
        rig("modern rig (14 x 8 Mpx, 3 LiDARs)", cm.C("modern_cameras"), cm.C("modern_cam_mpx"), cm.C("modern_cam_fps"),
            cm.C("modern_lidars"), cm.C("modern_lidar_points"), cm.C("modern_lidar_fps"), cm.C("modern_radars"))]


def evaluate(r, level, counts, timing, seg):
    H, roi_b, obj_b, pt_b = cm.C("msg_header_bytes"), cm.C("roi_bytes"), cm.C("obj3d_bytes"), cm.C("lidar_bytes_per_point")
    px = r["mpx"] * 1e6
    nodes_per_cam = px / TILE_PX
    nodes = r["cams"] * nodes_per_cam
    obst_frac = counts.lidar_L1_points / counts.lidar_L0_points            # MEASURED share of obstacle points
    obj_per_lidar = counts.lidar_L3_objects
    cam_rate, lid_rate = r["cam_fps"], r["lidar_fps"]
    out = dict(rig=r["rig"], level=level, nodes_equal_px=nodes if level != "L0" else 0.0)
    det_work = r["cams"] * r["mpx"] * cam_rate                              # Mpx/s through a detector
    seg_per_tile = seg["t116"]
    if level == "L0":
        out["central_dnn_gflops_s"] = det_work * GFLOP_PER_MPX
        out["edge_dnn_gflops_s"] = 0.0
        out["ingest_gb_s"] = r["cams"] * px * 1.5 * cam_rate * 2 / 1e9
        out["camera_link_mbit_s"] = r["cams"] * px * 1.5 * cam_rate * 8 / 1e6
        out["camera_link_jpeg_mbit_s"] = r["cams"] * px * JPEG_B_PER_PX * cam_rate * 8 / 1e6
        out["lidar_link_mbit_s"] = r["lidars"] * r["lidar_pts"] * pt_b * lid_rate * 8 / 1e6
        cpu = timing["lidar L1 ground removal"] + timing["lidar L2 clustering"] + timing["lidar L3 box fit + class"]
        out["central_cpu_rel"] = r["lidars"] * cpu * r["lidar_pts"] / counts.lidar_L0_points * lid_rate
    else:
        out["central_dnn_gflops_s"] = 0.0
        out["ingest_gb_s"] = 0.0
        edge = det_work * GFLOP_PER_MPX_NODE if level in ("L2", "L3", "L3c") else 0.0
        if level in ("L2m", "L3c"):
            edge += nodes * seg_per_tile * cam_rate                          # SegFormer on every node for masks / columns
        out["edge_dnn_gflops_s"] = edge
        per_node = H + (64 if level in ("L2m", "L3c") else 0)                # free-space columns where needed
        n_roi = rois_per_camera()
        per_cam_items = {"L2": n_roi * roi_b, "L3": n_roi * obj_b, "L2m": 0.0, "L3c": n_roi * obj_b}[level]
        mask_b = 65.0 if level == "L2m" else 0.0                             # MEASURED mean t116 mask message
        out["camera_link_mbit_s"] = (nodes * (per_node + mask_b) + r["cams"] * per_cam_items) * 8 * cam_rate / 1e6
        out["camera_link_jpeg_mbit_s"] = np.nan
        if level == "L3c":
            out["lidar_link_mbit_s"] = 0.0
            out["central_cpu_rel"] = 0.0
        elif level == "L3":
            out["lidar_link_mbit_s"] = r["lidars"] * (obj_per_lidar * obj_b + 720 + H) * lid_rate * 8 / 1e6
            out["central_cpu_rel"] = 0.0
        else:
            pts = r["lidar_pts"] * obst_frac
            out["lidar_link_mbit_s"] = r["lidars"] * pts * pt_b * lid_rate * 8 / 1e6
            cpu = timing["lidar L2 clustering"] + timing["lidar L3 box fit + class"]
            out["central_cpu_rel"] = r["lidars"] * cpu * r["lidar_pts"] / counts.lidar_L0_points * lid_rate
    eff_tops = cm.C("orin_int8_tops") * cm.C("dnn_utilisation") * 1e3       # GOPS
    out["central_dnn_share_of_orin"] = out["central_dnn_gflops_s"] / eff_tops
    out["ingest_share_of_orin_bw"] = out["ingest_gb_s"] / cm.C("orin_mem_bw_gb_s")
    out["node_power_w"] = out["nodes_equal_px"] * cm.C("node_power_w")
    return out


def main():
    counts, timing, seg = load_measured()
    rows = [evaluate(r, lv, counts, timing, seg) for r in RIGS for lv in ("L0", "L2", "L2m", "L3", "L3c")]
    df = pd.DataFrame(rows)
    out = cm.out_dir("fusion")
    base = df.central_cpu_rel[df.central_cpu_rel > 0].min()
    df["central_cpu_rel"] = df.central_cpu_rel / base                     # 1.0 = the cheapest non-zero case
    df.to_csv(os.path.join(out, "scaling.csv"), index=False, float_format="%.4f")
    model = {"_about": "Coefficients for the interactive scaling chart; see fusion/scaling.py for labels.",
             "gflop_per_mpx_central": GFLOP_PER_MPX, "gflop_per_mpx_node": GFLOP_PER_MPX_NODE,
             "seg_gflop_per_tile": seg["t116"], "jpeg_b_per_px": JPEG_B_PER_PX, "tile_px": TILE_PX,
             "orin_effective_gops": cm.C("orin_int8_tops") * cm.C("dnn_utilisation") * 1e3,
             "orin_mem_bw_gb_s": cm.C("orin_mem_bw_gb_s"), "node_power_w": cm.C("node_power_w"),
             "lidar_obstacle_fraction": float(counts.lidar_L1_points / counts.lidar_L0_points),
             "lidar_objects_per_sweep": float(counts.lidar_L3_objects), "rois_per_camera": rois_per_camera(),
             "bytes": {"header": cm.C("msg_header_bytes"), "roi": cm.C("roi_bytes"), "obj": cm.C("obj3d_bytes"),
                       "lidar_point": cm.C("lidar_bytes_per_point"), "columns": 64, "mask": 65, "polar": 720}}
    with open(os.path.join(out, "scaling_model.json"), "w") as f:
        json.dump(model, f, indent=1)
    with pd.option_context("display.width", 250):
        print(df.round(2).to_string(index=False))
    figure(df)


def figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts, timing, seg = load_measured()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    cams = np.arange(1, 21)
    colors = {"L0": "#2a78d6", "L2": "#eb6834", "L3": "#1baf7a"}
    names = {"L0": "raw to central", "L2": "node ROIs + LiDAR points", "L3": "node objects (late)"}
    for mpx, ls in ((2.0, "--"), (8.0, "-")):
        for lv in ("L0", "L2", "L3"):
            vals = []
            for n in cams:
                r = rig("x", n, mpx, 30.0, 1, 240000, 10.0, 5)
                vals.append(evaluate(r, lv, counts, timing, seg))
            axes[0].plot(cams, [v["central_dnn_share_of_orin"] * 100 for v in vals], ls=ls, color=colors[lv], lw=2,
                         label=f"{names[lv]}, {mpx:g} Mpx")
            axes[1].plot(cams, [v["camera_link_mbit_s"] for v in vals], ls=ls, color=colors[lv], lw=2)
            axes[2].plot(cams, [(v["edge_dnn_gflops_s"] + v["central_dnn_gflops_s"]) / 1e3 for v in vals], ls=ls,
                         color=colors[lv], lw=2)
    axes[0].set_ylabel("central DNN load [% of one Jetson AGX Orin, 30 % utilisation]", fontsize=8)
    axes[1].set_ylabel("camera link total [Mbit/s, log]", fontsize=8)
    axes[1].set_yscale("log")
    axes[2].set_ylabel("total DNN work, edge + central [TFLOPs/s]", fontsize=8)
    for ax in axes:
        ax.set_xlabel("number of cameras (30 Hz)", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(True, color="#e4e3df", lw=0.6)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Central compute scales with pixels only when raw data goes central; the work itself moves, it does "
                 "not disappear (model: MEASURED GFLOPs, SOURCED Orin, ASSUMED utilisation)", fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    print(cm.savefig(fig, "fusion_scaling.png"))


if __name__ == "__main__":
    main()
