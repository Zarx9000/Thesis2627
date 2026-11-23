#!/usr/bin/env python3
"""
compute_scaling.py -- B4 (A13): central compute and data rate per architecture, and how they scale with the number
of cameras.

Central architecture (REF): every camera streams video to the central computer, which runs the detector.
    central GPU load  = cameras x rate x (MEASURED GPU time per image at the detector input size)
    data rate         = cameras x rate x width x height x 2 bytes (YUV422 8-bit, ASSUMED camera output format)
Edge architecture (nodes): every node runs YOLO on its own NPU and sends boxes.
    central GPU load  = 0 for detection (boxes arrive; fusion cost is the same for both and not counted)
    node inference    = 23.84 ms per 256x256 YOLOv8n int8 inference on STM32N6570-DK (SOURCED [2]; 29 ms in [3]),
                        9.4 mJ per inference (SOURCED [3]); node power = rate x energy
    data rate         = detections per second x 16 bytes per box (ASSUMED: class, score, 4 x uint16, id, timestamp)
                        + 8 bytes header per frame (ASSUMED), with detections per image MEASURED from the Tier 1
                        detection files of the same arm
GPU times: --bench times YOLO11n (parent weights, float32, batch 1, the Tier 1 settings) on saved Tier 1 frames
(20 warm-up + 200 timed images per input size) on the RTX 3060 Laptop GPU (MEASURED; CARLA must not run).
Scaling table: central GPU-seconds per second and data rate for 6 to 48 cameras at each architecture's per-camera
cost. Output: carla_checks/runs/<run>/compute_scaling.json and .md.

    python carla_checks/compute_scaling.py carla_checks/runs/night1 --bench
"""
import argparse
import glob
import json
import os
import time

import cc

WEIGHTS = "D:/Uni/Thesis/Playground_ComputerVison_1/smart_sensor_thesis/weights/yolo11n.pt"
NODE_MS, NODE_MS_ALT, NODE_MJ = 23.84, 29.0, 9.4          # SOURCED [2], [3]
BOX_B, HDR_B = 16, 8                                      # ASSUMED
YUV_B = 2                                                 # ASSUMED (YUV422 8-bit)


def bench(frames, imgsz, n=200, warm=20):
    import cv2
    from ultralytics import YOLO
    m = YOLO(WEIGHTS)
    imgs = [cv2.imread(f) for f in frames[: n + warm]]
    imgs = [i for i in imgs if i is not None]
    for i in imgs[:warm]:
        m.predict(i, imgsz=imgsz, conf=0.25, iou=0.7, device=0, verbose=False)
    import torch
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    k = 0
    for i in imgs[warm:]:
        m.predict(i, imgsz=imgsz, conf=0.25, iou=0.7, device=0, verbose=False)
        k += 1
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / max(k, 1) * 1000.0


def det_per_image(arm_dir, setting):
    f = os.path.join(arm_dir, f"detections_{setting}.jsonl")
    if not os.path.exists(f):
        return None
    n = b = 0
    for line in open(f):
        r = json.loads(line)
        n += 1
        b += len(r["boxes"])
    return b / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    arms = {}
    for meta_f in glob.glob(os.path.join(a.run_dir, "S*", "*", "meta.json")):
        meta = json.load(open(meta_f))
        arms.setdefault(meta["arm"], []).append(os.path.dirname(meta_f))
    out = dict(sources=dict(node_ms=NODE_MS, node_ms_alt=NODE_MS_ALT, node_mj=NODE_MJ,
                            refs="[2] ST model zoo yolov8n model card; [3] Ultralytics/ST case study (parent report)"),
               assumed=dict(box_bytes=BOX_B, header_bytes=HDR_B, yuv_bytes_per_px=YUV_B), arms={})
    gpu_ms = {}
    if a.bench:
        for imgsz, arm in ((1280, "REF_nuscenes"), (1600, "REF_nuscenes"), (256, "C90_mixed_native_sides")):
            dirs = arms.get(arm, [])
            frames = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "img", "**", "*.jpg"), recursive=True))[:220]
            if frames:
                gpu_ms[imgsz] = round(bench(frames, imgsz), 2)
    out["gpu_ms_per_image_measured"] = gpu_ms
    for arm, dirs in sorted(arms.items()):
        specs = cc.camera_specs(arm)
        n_cam = len(specs)
        rate = sum(sp["rate"] for sp in specs) / n_cam
        ref = arm.startswith("REF")
        setting = "det1280" if ref else "det"
        dpi = [x for x in (det_per_image(d, setting) for d in dirs) if x is not None]
        dpi = sum(dpi) / len(dpi) if dpi else None
        img_s = sum(sp["rate"] for sp in specs)
        if ref:
            w, h = 1600, 900
            out["arms"][arm] = dict(cameras=n_cam, images_per_s=img_s, central_gpu_s_per_s=round(img_s * gpu_ms.get(1280, float("nan")) / 1000, 3) if gpu_ms else None,
                                    data_MB_per_s=round(img_s * w * h * YUV_B / 1e6, 1), detections_per_image=dpi)
        else:
            import re
            mod = {}
            for sp in specs:                                      # a module runs all crops named <module>_c<k>
                m = re.sub(r"_c\d+$", "", sp["name"])
                mod[m] = mod.get(m, 0.0) + sp["rate"]
            out["arms"][arm] = dict(cameras=n_cam, modules=len(mod), images_per_s=img_s, central_gpu_s_per_s=0.0,
                                    central_gpu_s_per_s_if_central=round(img_s * gpu_ms.get(256, float("nan")) / 1000, 3) if gpu_ms else None,
                                    node_busy_share=round(max(mod.values()) * NODE_MS / 1000, 2),      # busiest module
                                    nodes_inference_power_W_total=round(sum(mod.values()) * NODE_MJ / 1000, 2),
                                    data_MB_per_s=round(img_s * ((dpi or 0) * BOX_B + HDR_B) / 1e6, 4) if dpi is not None else None,
                                    detections_per_image=dpi)
    # scaling: central load and data rate vs camera count, per-camera cost of each architecture
    scal = []
    for n in (6, 12, 24, 35, 48):
        row = dict(cameras=n)
        if 1280 in gpu_ms:
            row["central_gpu_s_per_s_central_1600x900"] = round(n * 30 * gpu_ms[1280] / 1000, 2)
        row["data_MB_per_s_central_1600x900"] = round(n * 30 * 1600 * 900 * YUV_B / 1e6, 1)
        row["central_gpu_s_per_s_edge"] = 0.0
        row["data_MB_per_s_edge_5_boxes"] = round(n * 30 * (5 * BOX_B + HDR_B) / 1e6, 4)
        scal.append(row)
    out["scaling"] = scal
    json.dump(out, open(os.path.join(a.run_dir, "compute_scaling.json"), "w"), indent=1)
    L = ["# Central compute and data rate (B4)", "", f"GPU ms per image (MEASURED, YOLO11n fp32, RTX 3060 Laptop): {gpu_ms}", "",
         "| Arm | Cameras | Images/s | Central GPU s/s | Data MB/s | Detections/image | Busiest node busy share | All nodes inference W |", "|---|---|---|---|---|---|---|---|"]
    for arm, r in out["arms"].items():
        L.append(f"| {arm} | {r['cameras']} | {r['images_per_s']:.0f} | {r['central_gpu_s_per_s']} | {r['data_MB_per_s']} | "
                 f"{r['detections_per_image'] if r['detections_per_image'] is None else round(r['detections_per_image'], 2)} | {r.get('node_busy_share', '-')} | {r.get('nodes_inference_power_W_total', '-')} |")
    L += ["", "| Cameras | Central GPU s/s (central 1600x900) | Data MB/s central | Central GPU s/s edge | Data MB/s edge (5 boxes/frame) |", "|---|---|---|---|---|"]
    for r in scal:
        L.append(f"| {r['cameras']} | {r.get('central_gpu_s_per_s_central_1600x900')} | {r['data_MB_per_s_central_1600x900']} | 0 | {r['data_MB_per_s_edge_5_boxes']} |")
    open(os.path.join(a.run_dir, "compute_scaling.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
