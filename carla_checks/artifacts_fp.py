#!/usr/bin/env python3
"""
artifacts_fp.py -- Artifact 1 of the plan: flickering false positives (boxes on trees) on empty-road drives.

Input: S0 episodes (no actors) rendered per arm and quality level, with detections. Every detection is then a
false positive. Per arm:
    fp_per_image                  all detections / images
    vegetation_share              share of FP boxes with >= 50 % of their pixels on CARLA tag 9 (Vegetation)
    lifetime                      FP 'tracks' per camera (same camera, consecutive frames, IoU >= 0.3)
    short_lived_share             share of FP tracks living 1 or 2 frames (flicker)
    confirmed_fp_per_image        FP tracks living >= 3 frames, counted once per image they are confirmed in
Output: <run>/artifacts_fp.json and a printed table.

    python carla_checks/artifacts_fp.py carla_checks/runs/pilot_epic [carla_checks/runs/pilot_low]
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

from metrics import iou


def analyse(arm_dir, setting):
    meta = json.load(open(os.path.join(arm_dir, "meta.json")))
    det = [json.loads(l) for l in open(os.path.join(arm_dir, f"detections_{setting}.jsonl"))]
    by_cam = {}
    for r in det:
        by_cam.setdefault(r["camera"], []).append(r)
    n_img = len(det)
    n_fp = sum(len(r["boxes"]) for r in det)
    veg = 0
    tracks = []
    for cam, rows in by_cam.items():
        rows.sort(key=lambda r: r["frame"])
        open_tracks = []
        prev_frame = None
        for r in rows:
            sem = cv2.imread(os.path.join(arm_dir, "sem", cam, f"{r['frame']}.png"), cv2.IMREAD_UNCHANGED)
            for b in r["boxes"]:
                x0, y0, x1, y1 = [int(round(v)) for v in b[:4]]
                patch = sem[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)] if sem is not None else np.zeros((1, 1))
                if patch.size and np.mean(patch == 9) >= 0.5:
                    veg += 1
            # simple per-camera tracking of FP boxes over consecutive images
            new_open = []
            used = set()
            for tr in open_tracks:
                best, bj = 0.0, None
                for j, b in enumerate(r["boxes"]):
                    if j in used:
                        continue
                    v = iou(tr["box"], b[:4])
                    if v > best:
                        best, bj = v, j
                if bj is not None and best >= 0.3:
                    used.add(bj)
                    tr["box"], tr["len"] = r["boxes"][bj][:4], tr["len"] + 1
                    new_open.append(tr)
                else:
                    tracks.append(tr["len"])
            for j, b in enumerate(r["boxes"]):
                if j not in used:
                    new_open.append(dict(box=b[:4], len=1))
            open_tracks = new_open
            prev_frame = r["frame"]
        tracks += [t["len"] for t in open_tracks]
    tracks = np.array(tracks) if tracks else np.zeros(0)
    confirmed_images = int(sum(max(0, t - 2) for t in tracks))
    return dict(arm=meta["arm"], setting=setting, quality=meta.get("carla_quality"), images=n_img, fp_per_image=n_fp / max(n_img, 1),
                vegetation_share=veg / max(n_fp, 1), fp_tracks=int(len(tracks)),
                short_lived_share=float(np.mean(tracks <= 2)) if len(tracks) else 0.0,
                confirmed_fp_per_image=confirmed_images / max(n_img, 1))


def main():
    out = []
    for run in sys.argv[1:]:
        for d in sorted(glob.glob(os.path.join(run, "S0_*", "*"))):
            if not os.path.exists(os.path.join(d, "meta.json")):
                continue
            meta = json.load(open(os.path.join(d, "meta.json")))
            for st in (["det1280", "det1600"] if meta["arm"].startswith("REF") else ["det"]):
                if os.path.exists(os.path.join(d, f"detections_{st}.jsonl")):
                    out.append(analyse(d, st))
        json.dump(out, open(os.path.join(run, "artifacts_fp.json"), "w"), indent=1)
    for r in out:
        print(f"{r['quality']:5s} {r['arm']:26s} {r['setting']:8s} images {r['images']:5d}  FP/img {r['fp_per_image']:.3f}  "
              f"on vegetation {r['vegetation_share']:.2f}  tracks {r['fp_tracks']:4d}  short-lived {r['short_lived_share']:.2f}  "
              f"confirmed FP/img {r['confirmed_fp_per_image']:.3f}")


if __name__ == "__main__":
    main()
