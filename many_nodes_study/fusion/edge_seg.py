#!/usr/bin/env python3
"""
edge_seg.py -- Semantic masks computed ON THE NODE (camera interface level 'L2mask').

SegFormer-B0 (Cityscapes, 3.7 M parameters) through the Segmenter class of the earlier work
(Playground_ComputerVison_1/smart_sensor_thesis/representations/segmentation.py, imported), at the node
inputs only (no central full-resolution segmenter: the study's model-size rule allows inputs up to 256 px):
    n1     whole 1600x900 image resized to 256x128 (SegFormer input rounding), one node per camera
    t116   12 native-resolution 256x256 tiles per camera (the 11.6 deg nodes, tile_rects of the emulation)

Cached: the full 19-class Cityscapes argmax at 1/4 of the input (32x64 or 64x64), so free space can be
derived later (freespace.py). What the node sends for paint: that map reduced to 3 classes
(0 background, 1 vehicle = car / truck / bus / train, 2 pedestrian = person / rider), packed at 2 bits
per cell and zlib-compressed. Bytes per node message are MEASURED and written to mask_bytes.csv.

GPU: about 31,500 inferences of a 3.7 M-parameter network at <= 256x256, one image at a time.
Estimate before running: < 0.5 GB VRAM, about 5 to 10 min (JPEG decoding included). Peak VRAM is
measured and printed.

    python many_nodes_study/fusion/edge_seg.py [--max-samples N]
    -> data/fusion_cache/seg/<frame index>.npz, results/fusion/mask_bytes.csv, results/fusion/seg_gflops.json
"""

import argparse
import json
import os
import sys
import time
import zlib

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "emulation"))
import common as cm                                           # noqa: E402
import data as D                                              # noqa: E402

sys.path.insert(0, cm.SST)
from representations.segmentation import CLASSES, Segmenter   # noqa: E402
from nuscenes_detectors import tile_rects                     # noqa: E402

SEG_DIR = os.path.join(D.CACHE, "seg")
REDUCE = np.zeros(256, np.uint8)
for _name, _k in (("car", 1), ("truck", 1), ("bus", 1), ("train", 1), ("person", 2), ("rider", 2)):
    REDUCE[CLASSES.index(_name)] = _k


def packed_bytes(mask3):
    """2 bits per cell, zlib level 9: what the node would put on the link (plus the message header)."""
    flat = mask3.ravel()
    pad = (-len(flat)) % 4
    flat = np.concatenate([flat, np.zeros(pad, np.uint8)])
    q = flat.reshape(-1, 4)
    packed = (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).astype(np.uint8)
    return len(zlib.compress(packed.tobytes(), 9))


def seg_path(i):
    return os.path.join(SEG_DIR, f"{i:04d}.npz")


def load_raw(i):
    """19-class masks of keyframe i (None if not computed)."""
    p = seg_path(i)
    return dict(np.load(p)) if os.path.exists(p) else None


def load(i):
    """3-class masks (0 background, 1 vehicle, 2 pedestrian) of keyframe i, as used by paint."""
    m = load_raw(i)
    return None if m is None else {k: REDUCE[v] for k, v in m.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-samples", type=int)
    a = p.parse_args()
    import torch
    frames = D.frames(max_samples=a.max_samples)
    seg = Segmenter(input_width=256)
    os.makedirs(SEG_DIR, exist_ok=True)
    gfl = {"n1": seg.gflops((900, 1600)), "t116": seg.gflops((256, 256))}
    print(f"SegFormer-B0 on {seg.device}: {gfl['n1']:.2f} GFLOPs per 256x128 image, {gfl['t116']:.2f} per 256x256 tile "
          f"(MEASURED, torch FlopCounter)")
    rows, t0 = [], time.perf_counter()
    for i, fr in enumerate(frames):
        out = {}
        for ch, cam in fr.cams.items():
            rgb = cv2.imread(os.path.join(cm.NUSC_ROOT, cam.file))[:, :, ::-1]
            raw = seg.head(seg.encode(rgb)[0])[0]
            out[f"{ch}|n1"] = raw
            m = REDUCE[raw]
            rows.append(dict(frame=i, cam=ch, source="n1", bytes=packed_bytes(m), cells=m.size))
            for k, (x0, y0, w) in enumerate(tile_rects("t116", cam.W, cam.H, cam.K[1, 2])):
                crop = np.ascontiguousarray(rgb[int(round(y0)):int(round(y0 + w)), int(round(x0)):int(round(x0 + w))])
                raw = seg.head(seg.encode(crop)[0])[0]
                out[f"{ch}|t116|{k}"] = raw
                m = REDUCE[raw]
                rows.append(dict(frame=i, cam=ch, source="t116", bytes=packed_bytes(m), cells=m.size))
        np.savez_compressed(seg_path(i), **out)
        if (i + 1) % 25 == 0 or i + 1 == len(frames):
            el = time.perf_counter() - t0
            print(f"frame {i + 1}/{len(frames)}  {el / 60:5.1f} min, ETA {el / (i + 1) * (len(frames) - i - 1) / 60:5.1f} min")
    out_dir = cm.out_dir("fusion")
    df = pd.DataFrame(rows)
    if not a.max_samples:
        df.to_csv(os.path.join(out_dir, "mask_bytes.csv"), index=False)
        with open(os.path.join(out_dir, "seg_gflops.json"), "w") as f:
            json.dump(gfl, f, indent=1)
    print(df.groupby("source").bytes.describe().round(1).to_string())
    if seg.device == "cuda":
        print(f"peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (MEASURED)")


if __name__ == "__main__":
    main()
