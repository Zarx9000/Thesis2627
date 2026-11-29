"""
ort_cpu_timing.py -- How fast do Autoware's own perception networks run on a CPU only?

Purpose: evidence for the central-unit question "can Autoware's perception run without a GPU?". Times the ONNX
         models Autoware ships (camera YOLOX-s+, LiDAR CenterPoint and CenterPoint tiny) with onnxruntime on the CPU,
         and the detection-only YOLOX-s+ cut to 256 px (bridge model, if built by make_bridge_onnx.py).
Inputs:  the ONNX files in M05_carla_node_layouts/carla_autoware/data/ml_models/ (git-ignored, see DATA.md) and
         models/yolox_splus_det_256.onnx (optional). Input tensors are random: the run time of these dense networks
         does not depend on the pixel or point values. CenterPoint input sizes come from its parameter file
         (grid 480 x 480 = 153.6 m / 0.32 m; at most 40,000 voxels). Points per voxel: 32 (ASSUMED, Autoware's
         default); the encoder is timed at the maximum voxel count, so it is a worst case for that stage.
Outputs: results/ort_cpu_timing.csv (one row per model: median and p90 ms over the timed runs, MEASURED) and a
         printed table. FP32 graphs as shipped; TensorRT on the GPU runs YOLOX in int8, so these CPU times are not a
         like-for-like comparison with the GPU, only an upper bound for an unoptimised CPU path.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M03_offline_analysis/model_comparison/scripts/ort_cpu_timing.py
         [--runs 10] [--warmup 2]
         CPU only; under 2 minutes on an 8-core laptop CPU.
"""
import argparse
import csv
import datetime
import os
import platform
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)                                   # M03_offline_analysis/model_comparison
REPO = os.path.dirname(os.path.dirname(STUDY))
ML = os.path.join(REPO, "M05_carla_node_layouts", "carla_autoware", "data", "ml_models")
OUT = os.path.join(STUDY, "results", "ort_cpu_timing.csv")

GRID = 480            # 153.6 m / 0.32 m, centerpoint_*_ml_package.param.yaml
MAX_VOXELS = 40000    # max_voxel_size, same file
POINTS_PER_VOXEL = 32 # ASSUMED (Autoware default)

MODELS = [
    ("YOLOX-s+ opt seg16cls (Autoware camera default)", os.path.join(ML, "tensorrt_yolox",
     "yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx"), {"*": (1, 3, 960, 960)}),
    ("YOLOX-s+ det-only 256 px (bridge)", os.path.join(STUDY, "models", "yolox_splus_det_256.onnx"),
     {"*": (1, 3, 256, 256)}),
    ("YOLO11n 256 px (zoo-size node detector)", os.path.join(REPO, "M03_offline_analysis", "data", "weights",
     "yolo11n.onnx"), {"*": (1, 3, 256, 256)}),
    ("CenterPoint voxel encoder (40,000 voxels)", os.path.join(ML, "lidar_centerpoint",
     "pts_voxel_encoder_centerpoint.onnx"), {"*": (MAX_VOXELS, POINTS_PER_VOXEL, 9)}),
    ("CenterPoint backbone + neck + head", os.path.join(ML, "lidar_centerpoint",
     "pts_backbone_neck_head_centerpoint.onnx"), {"*": (1, 32, GRID, GRID)}),
    ("CenterPoint tiny backbone + neck + head", os.path.join(ML, "lidar_centerpoint",
     "pts_backbone_neck_head_centerpoint_tiny.onnx"), {"*": (1, 32, GRID, GRID)}),
]


def time_model(path, shape, runs, warmup):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {inp.name: x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        t.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(t)), float(np.percentile(t, 90))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args()
    cpu = platform.processor() or platform.machine()
    rows = []
    for name, path, shp in MODELS:
        if not os.path.exists(path):
            print(f"skip (not found): {name}  {path}")
            continue
        med, p90 = time_model(path, shp["*"], a.runs, a.warmup)
        rows.append({"date": datetime.date.today().isoformat(), "model": name,
                     "input": "x".join(map(str, shp["*"])), "provider": "onnxruntime CPU (FP32)",
                     "ort_version": ort.__version__, "logical_cpus": os.cpu_count(), "cpu": cpu,
                     "runs": a.runs, "median_ms": round(med, 1), "p90_ms": round(p90, 1), "label": "MEASURED"})
        print(f"{name:48s} {rows[-1]['input']:>16s}  median {med:8.1f} ms  p90 {p90:8.1f} ms")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("written:", os.path.relpath(OUT, REPO))


if __name__ == "__main__":
    main()
