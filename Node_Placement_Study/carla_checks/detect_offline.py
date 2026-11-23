#!/usr/bin/env python3
"""
detect_offline.py -- Run the pre-registered detectors on the saved images of one or more episode arms.

Detector: the parent study's YOLO11n weights (Playground_ComputerVison_1/smart_sensor_thesis/weights/yolo11n.pt),
confidence 0.25, NMS IoU 0.7 (ultralytics defaults), identical for every arm.
    node arms: input size = the node's network input (256, or 320 for the 320 px tier; 256 x 144 letterboxed)
    REF: two detector settings on the same images, input 1280 (primary, 'det1280') and 1600 ('det1600')
Device: GPU only when CARLA is not running (GPU rule), otherwise CPU.

Output per arm folder: detections_<setting>.jsonl, one line per image:
    {camera, frame, boxes: [[x0, y0, x1, y1, conf, coco_class], ...]} in network-image pixels.

    python carla_checks/detect_offline.py <episode folder>/<arm> [...] [--device cpu]
"""
import argparse
import glob
import json
import os
import time

WEIGHTS = "D:/Uni/Thesis/Playground_ComputerVison_1/smart_sensor_thesis/weights/yolo11n.pt"
KEEP = {0, 1, 2, 3, 5, 7}                                     # person, bicycle, car, motorcycle, bus, truck


def run(arm_dir, model, device, batch=32):
    meta = json.load(open(os.path.join(arm_dir, "meta.json")))
    ref = meta["arm"].startswith("REF")
    settings = [("det1280", 1280), ("det1600", 1600)] if ref else [("det", None)]
    t0 = time.time()
    n = 0
    for name, size in settings:
        out = open(os.path.join(arm_dir, f"detections_{name}.jsonl"), "w")
        for cam in meta["cameras"]:
            files = sorted(glob.glob(os.path.join(arm_dir, "img", cam["name"], "*.jpg")), key=lambda f: int(os.path.basename(f)[:-4]))
            imgsz = size or max(cam["net"])
            for i in range(0, len(files), batch):
                chunk = files[i:i + batch]
                res = model.predict(chunk, imgsz=imgsz, conf=0.25, iou=0.7, device=device, verbose=False)
                for f, r in zip(chunk, res):
                    b = r.boxes
                    boxes = [[round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1), round(float(c), 3), int(k)]
                             for (x0, y0, x1, y1), c, k in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()) if int(k) in KEEP]
                    out.write(json.dumps(dict(camera=cam["name"], frame=int(os.path.basename(f)[:-4]), boxes=boxes)) + "\n")
                    n += 1
        out.close()
    return n, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    for d in a.arms:
        n, dt = run(d, model, a.device)
        print(f"{d}: {n} images in {dt:.0f} s ({a.device})")


if __name__ == "__main__":
    main()
