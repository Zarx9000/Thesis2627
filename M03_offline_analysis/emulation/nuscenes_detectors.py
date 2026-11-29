#!/usr/bin/env python3
"""
nuscenes_detectors.py -- Node emulation on nuScenes mini with three detectors, storing raw detections.

Detectors, all fed the same 256x256 node tiles:
    y11x       YOLO11x float32   "resolution upper bound": what a strong detector gets from these pixels
    y11n       YOLO11n float32
    y11n_int8  YOLO11n with int8 convolutions (ONNX Runtime static quantisation, per-channel weights,
               8-bit activations, calibrated on 300 KITTI crops; box decoding and NMS stay float, as
               they do on the MCU). This is the node-realistic detector. It emulates the deployment
               quantisation; it is not the output of the ST Edge AI toolchain.

Tilings of one 1600x900 camera image (HFOV about 65 deg):
    n1        whole image at 256x144, padded to 256x256               4.0 px/deg
    n2        800 px tiles, 50 % overlap (3 tiles)                    7.9 px/deg
    n3_o0     533 px tiles, no overlap (3 tiles)                     11.9 px/deg
    n3_o10    3 tiles widened to 571 px so they overlap 10 %         11.1 px/deg  (overlap paid with resolution)
    n3_o20    3 tiles widened to 615 px so they overlap 20 %         10.3 px/deg
    n3_o33    533 px tiles, 4 tiles, 33 % overlap                    11.9 px/deg  (overlap paid with nodes)
    n3_o50    533 px tiles, 5 tiles, 50 % overlap                    11.9 px/deg
    t116      256 px tiles at native resolution = the 11.6 deg node, 50 % overlap (12 tiles)   24.8 px/deg

References (YOLO11n float32 on the whole image): full1280 (the reference all results are reported
against) and full1600 (sensor resolution).

Raw detections and ground truth are cached in data/emulation_cache/ so that all analysis
(matching criteria, tile-boundary recall, duplicates) runs offline: nuscenes_detectors_analyse.py.

GPU: YOLO11x at 256x256 in batches of at most 12 tiles (estimated < 1.5 GB VRAM); int8 runs on CPU.

    python M03_offline_analysis/emulation/nuscenes_detectors.py [--max-samples N]
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

sys.path.insert(0, cm.SST)                                    # earlier work, imported not copied
sys.path.insert(0, cm.NUSC_SIM)
from representations.objects import COCO_NAMES                # noqa: E402
import geometry as geo                                        # noqa: E402
import labels as lab                                          # noqa: E402
from nuscenes_node_emulation import CAMS, GT_GROUP, PRED_GROUP, load_tables   # noqa: E402

NET = 256
CONF = 0.25
GROUP_ID = {"person": 0, "vehicle": 1}
# name -> (tile width in image px, number of tiles); n1 and the references are handled separately
TILINGS = {"n2": (800.0, 3), "n3_o0": (1600 / 3, 3), "n3_o10": (1600 / 2.8, 3), "n3_o20": (1600 / 2.6, 3),
           "n3_o33": (1600 / 3, 4), "n3_o50": (1600 / 3, 5), "t116": (256.0, 12)}
TILING_NAMES = ["n1"] + list(TILINGS) + ["full1280", "full1600"]
DETECTORS = ["y11x", "y11n", "y11n_int8"]
CACHE = os.path.join(cm.ROOT, "data", "emulation_cache")
WEIGHTS = os.path.join(cm.ROOT, "data", "weights")


def tile_rects(name, W, H, cy):
    """Square crops (x0, y0, size) for a tiling: evenly spread across the image, 25 % above the horizon row."""
    w, n = TILINGS[name]
    y0 = float(np.clip(cy - 0.25 * w, 0, H - w))
    return [((W - w) * k / (n - 1), y0, w) for k in range(n)]


def build_int8():
    """Export YOLO11n to ONNX (256x256, dynamic batch) and quantise its convolutions to int8."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from ultralytics import YOLO
    os.makedirs(WEIGHTS, exist_ok=True)
    q_path = os.path.join(WEIGHTS, "yolo11n_256_int8.onnx")
    if os.path.exists(q_path):
        return q_path
    pt = os.path.join(WEIGHTS, "yolo11n.pt")                  # fresh download: export writes next to the weights,
    onnx_path = YOLO(pt).export(format="onnx", imgsz=NET, dynamic=True, simplify=True)   # so not in the read-only tree
    pre = os.path.join(WEIGHTS, "yolo11n_256_pre.onnx")
    try:
        quant_pre_process(onnx_path, pre)                     # optional graph clean-up before quantisation
    except Exception:
        try:
            quant_pre_process(onnx_path, pre, skip_symbolic_shape=True)
        except Exception:
            pre = onnx_path

    class Reader(CalibrationDataReader):                      # 300 crops from the KITTI drive (not nuScenes: no leakage)
        def __init__(self):
            files = sorted(glob.glob(os.path.join(cm.REPO, "M01_cv_kitti_playground", "data", "kitti_raw", "*", "*_sync",
                                                  "image_02", "data", "*.png")))
            rng = np.random.default_rng(0)
            self.items = []
            for f in files[:150]:
                img = cv2.imread(f)
                for _ in range(2):
                    x = int(rng.integers(0, img.shape[1] - 375))
                    crop = cv2.resize(img[:, x:x + 375], (NET, NET), interpolation=cv2.INTER_AREA)
                    self.items.append(crop[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255)
            self.it = iter(self.items)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"images": x}

    quantize_static(pre, q_path, Reader(), quant_format=QuantFormat.QDQ, per_channel=True, op_types_to_quantize=["Conv"],
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    return q_path


def rows_from(result, img_idx, det_id, til_id, tile_idx, x0, y0, s):
    out = []
    for (a, b, c, d), k, p in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int),
                                  result.boxes.conf.cpu().numpy()):
        g = PRED_GROUP.get(COCO_NAMES[k])
        if g:
            out.append((img_idx, det_id, til_id, tile_idx, x0 + a * s, y0 + b * s, (c - a) * s, (d - b) * s, p, GROUP_ID[g]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-samples", type=int)
    a = p.parse_args()

    import torch
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_path = build_int8()
    models = {"y11x": (YOLO(os.path.join(cm.SST, "weights", "yolo11x.pt")), dev),
              "y11n": (YOLO(os.path.join(cm.SST, "weights", "yolo11n.pt")), dev),
              "y11n_int8": (YOLO(q_path, task="detect"), "cpu")}
    class_ids = [COCO_NAMES.index(c) for c in PRED_GROUP]

    t = load_tables(cm.NUSC_ROOT)
    key = {}
    for sd in t["sample_data"]:
        if sd["is_key_frame"]:
            ch = t["sensor"][t["calibrated_sensor"][sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
            if ch in CAMS:
                key.setdefault(sd["sample_token"], {})[ch] = sd
    samples = sorted(key)[:a.max_samples]
    print(f"nuScenes mini: {len(samples)} keyframes x {len(CAMS)} cameras; GPU detectors on {dev}, int8 on CPU")

    gt_rows, pred_rows, img_idx, t0 = [], [], -1, time.perf_counter()
    for si, stok in enumerate(samples):
        for ch in CAMS:
            sd = key[stok][ch]
            cs = t["calibrated_sensor"][sd["calibrated_sensor_token"]]
            ep = t["ego_pose"][sd["ego_pose_token"]]
            K = np.array(cs["camera_intrinsic"])
            T_cam_global = geo.invert_T(geo.make_T(ep["translation"], ep["rotation"]) @ geo.make_T(cs["translation"], cs["rotation"]))
            bgr = cv2.imread(os.path.join(cm.NUSC_ROOT, sd["filename"]))
            H, W = bgr.shape[:2]
            img_idx += 1
            for ann in t["anns"][stok]:
                cat = t["category"][t["instance"][ann["instance_token"]]["category_token"]]["name"]
                group = GT_GROUP.get(lab.nuscenes_to_autoware(cat))
                if group is None:
                    continue
                wid, length, height = ann["size"]
                box = geo.project_box_2d(K, T_cam_global, geo.make_T(ann["translation"], ann["rotation"]),
                                         (length, wid, height), (W, H))
                if box is None:
                    continue
                pc = T_cam_global @ np.array([*ann["translation"], 1.0])
                gt_rows.append((img_idx, stok, ch, GROUP_ID[group], float(np.hypot(pc[0], pc[2])), int(ann["visibility_token"]),
                                box[0], box[1], box[2] - box[0], box[3] - box[1]))

            # all node tiles of this image in one batch
            small = cv2.resize(bgr, (NET, 144), interpolation=cv2.INTER_AREA)
            pad = np.full((NET, NET, 3), 114, np.uint8)
            pad[56:200] = small
            batch, meta = [pad], [(0, 0, 0.0, -56 * W / NET, W / NET)]          # (tiling id, tile idx, x0, y0, scale)
            for name in TILINGS:
                for k, (x0, y0, w) in enumerate(tile_rects(name, W, H, K[1, 2])):
                    crop = bgr[int(round(y0)):int(round(y0 + w)), int(round(x0)):int(round(x0 + w))]
                    batch.append(cv2.resize(crop, (NET, NET), interpolation=cv2.INTER_AREA))
                    meta.append((TILING_NAMES.index(name), k, x0, y0, w / NET))
            for di, dname in enumerate(DETECTORS):
                model, device = models[dname]
                for j in range(0, len(batch), 12):
                    res = model.predict(batch[j:j + 12], imgsz=NET, conf=CONF, classes=class_ids, device=device, verbose=False)
                    for (til, k, x0, y0, s), r in zip(meta[j:j + 12], res):
                        pred_rows += rows_from(r, img_idx, di, til, k, x0, y0, s)
            for ref, size in (("full1280", 1280), ("full1600", 1600)):
                r = models["y11n"][0].predict(bgr, imgsz=size, conf=CONF, classes=class_ids, device=dev, verbose=False)[0]
                pred_rows += rows_from(r, img_idx, DETECTORS.index("y11n"), TILING_NAMES.index(ref), 0, 0.0, 0.0, 1.0)
        done = si + 1
        print(f"sample {done}/{len(samples)}  ETA {(time.perf_counter() - t0) / done * (len(samples) - done) / 60:5.1f} min", end="\r")
    print()

    os.makedirs(CACHE, exist_ok=True)
    pd.DataFrame(gt_rows, columns=["img", "sample", "cam", "group", "dist_m", "vis", "x", "y", "w", "h"]).to_csv(
        os.path.join(CACHE, "gt.csv"), index=False)
    np.save(os.path.join(CACHE, "preds.npy"), np.array(pred_rows, np.float32))
    print(f"{len(gt_rows)} ground-truth boxes, {len(pred_rows)} detections cached in {CACHE}")
    if dev == "cuda":
        print(f"peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (MEASURED)")


if __name__ == "__main__":
    main()
