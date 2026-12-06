#!/usr/bin/env python3
"""
node_vehicle_dets.py -- M03's YOLO11n int8 on the node tiles for the vehicle classes, scores down to 0.05.

Purpose: the step 2 cache (y11n_int8_dets.csv, zoo_nuscenes.py --yolo11n) holds persons only, and M03's own cache
         stops at score 0.25. To compare the node setups with Autoware at equal false positives for vehicles too,
         this runs the same model the same way (Ultralytics predict on the M03 int8 ONNX, CPU, 256 px tiles from
         zoo_nuscenes.tiles_bgr) for the COCO classes M03 maps to vehicle (car, truck, bus, train), on the four
         setups n1, n2, n3_o50 and t116, storing scores down to 0.05. Ultralytics' NMS here is per class and the
         class is not stored, so one vehicle can keep a car and a truck box in one tile: readers must apply the
         class-agnostic cross-tile NMS of step 2 (zoo_analyse.cross_tile_nms), as the M06 scripts do.
Inputs:  M03 data/weights/yolo11n_256_int8.onnx; nuScenes mini.
Outputs: M06 data/zoo_cache/y11n_int8_vehicle_dets.csv (img, size, til, tile, x, y, w, h, score; boxes in 1600x900
         image px, as the step 2 cache) and y11n_vehicle_run_log.json (settings, minutes; MEASURED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/node_vehicle_dets.py
         CPU, about 5 to 10 min (ASSUMED from the 11 min of the eight-tiling person run).
"""
import json
import os
import sys
import time

import cv2
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zoo_nuscenes import CACHE, SCORE_STORE, cm, images, load_tables, tiles_bgr   # noqa: E402  (step 2)
from nuscenes_node_emulation import PRED_GROUP                                       # noqa: E402  (M03)

REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "M01_cv_kitti_playground", "smart_sensor_thesis"))
from representations.objects import COCO_NAMES                                       # noqa: E402  (M01, read only)

TILINGS = ["n1", "n2", "n3_o50", "t116"]
VEHICLE_IDS = [COCO_NAMES.index(c) for c, g in PRED_GROUP.items() if g == "vehicle"]


def main():
    from ultralytics import YOLO
    q_path = os.path.join(cm.ROOT, "data", "weights", "yolo11n_256_int8.onnx")
    model = YOLO(q_path, task="detect")
    t = load_tables(cm.NUSC_ROOT)
    todo = list(images(t))
    rows, t0 = [], time.perf_counter()
    for n, (idx, _, _, sd) in enumerate(todo, 1):
        bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
        cy = t["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"][1][2]
        batch, meta = tiles_bgr(bgr, cy, 256, TILINGS)
        for j in range(0, len(batch), 12):
            res = model.predict(batch[j:j + 12], imgsz=256, conf=SCORE_STORE, classes=VEHICLE_IDS, device="cpu",
                                verbose=False)
            for (til, k, x0, y0, s), r in zip(meta[j:j + 12], res):
                for (a_, b_, c_, d_), sc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    rows.append((idx, 256, til, k, x0 + a_ * s, y0 + b_ * s, (c_ - a_) * s, (d_ - b_) * s, float(sc)))
        print(f"image {n}/{len(todo)}  ETA {(time.perf_counter() - t0) / n * (len(todo) - n) / 60:5.1f} min", end="\r")
    print()
    det = pd.DataFrame(rows, columns=["img", "size", "til", "tile", "x", "y", "w", "h", "score"])
    det.to_csv(os.path.join(CACHE, "y11n_int8_vehicle_dets.csv"), index=False, float_format="%.3f")
    log = dict(date=time.strftime("%Y-%m-%d %H:%M"), model="M03_offline_analysis/data/weights/yolo11n_256_int8.onnx",
               runtime="Ultralytics predict on the M03 int8 ONNX, CPU (as M03)",
               classes=[COCO_NAMES[i] for i in VEHICLE_IDS], score_stored=SCORE_STORE, nms="Ultralytics predict default",
               tilings=TILINGS, images=len(todo), detections_stored=len(det),
               minutes_total=(time.perf_counter() - t0) / 60)
    with open(os.path.join(CACHE, "y11n_vehicle_run_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
