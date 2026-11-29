#!/usr/bin/env python3
"""
run_fusion.py -- Runs every fusion architecture over the nuScenes mini keyframes and scores it.

Per keyframe the edge outputs are computed once (camera ROIs and lifted objects for three camera
sources, LiDAR L1/L2/L3, radar L1/L3); every architecture is then a function of those edge outputs
(see pipelines() below and central.py). Stage times are MEASURED on the laptop CPU (single thread, Python):
they show relative cost between stages, not what an embedded or production implementation would take.

Outputs (results/fusion/):
    summary.csv           one row per architecture: recall, precision, per-range recall, errors, mAP, ...
    gt_records.csv.gz     one row per (architecture, GT object): hit flags, errors
    timing.csv            CPU ms per stage per frame (MEASURED)
    counts.csv            points / clusters / objects per keyframe at each LiDAR and radar level (MEASURED)

    python M03_offline_analysis/fusion/run_fusion.py [--max-samples N] [--only REGEX] [--selftest]
    perturbations (used by sensitivity.py): --cam-yaw-err DEG, --ring-step N, --fail {lidar,radar,cameras},
    --radar-sweeps N, always with --tag NAME so the baseline files are not overwritten.
    --only without --tag prints results but writes nothing.
"""

import argparse
import math
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402
import data as D                                              # noqa: E402
import edge_camera as EC                                      # noqa: E402
import edge_lidar as EL                                       # noqa: E402
import edge_radar as ER                                       # noqa: E402
import evaluate as EV                                         # noqa: E402

CAM_SOURCES = ["full1280", "n1", "t116"]
CAM_LABEL = {"full1280": "central 1280 px", "n1": "1 node/cam", "t116": "12 nodes/cam"}
MIN_SCORE = 0.35                     # lifter default (camera_object_lifter min_score)


class Timer:
    def __init__(self):
        self.ms = defaultdict(list)

    def __call__(self, name, fn, *a, **k):
        t0 = time.perf_counter()
        out = fn(*a, **k)
        self.ms[name].append((time.perf_counter() - t0) * 1e3)
        return out


PERTURB = {"ring_step": 1, "fail": None}


def perturb_extrinsics(frames, yaw_deg, seed=0):
    """Camera mounting yaw error: every camera rotated about the vertical axis through its own centre by
    +-yaw_deg (sign drawn once per camera, fixed seed). The central unit keeps using the nominal calibration,
    so ROI projections and lifted bearings are off by that angle. Returns perturbed copies."""
    import copy
    rng = np.random.default_rng(seed)
    sign = {ch: rng.choice([-1.0, 1.0]) for ch in D.CAMS}
    out = []
    for fr in frames:
        f2 = copy.copy(fr)
        f2.cams = {}
        for ch, cam in fr.cams.items():
            a = math.radians(sign[ch] * yaw_deg)
            Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            T = cam.T_ref_cam.copy()
            T[:3, :3] = Rz @ T[:3, :3]
            f2.cams[ch] = copy.copy(cam)
            f2.cams[ch].T_ref_cam = T
        out.append(f2)
    return out


def edge_outputs(fr, tables, timer, lidar_sweeps=1, radar_sweeps=1, index=None):
    """Everything the sensors could send for one keyframe (PERTURB: beam decimation, sensor failure)."""
    import edge_seg
    e = {"frame": fr, "seg": edge_seg.load(index) if index is not None else None}
    if PERTURB["fail"] == "cameras" and e["seg"] is not None:
        e["seg"] = {k: np.zeros_like(v) for k, v in e["seg"].items()}     # failed nodes send no masks either
    for src in CAM_SOURCES:
        r = EC.frame_rois(fr, tables[src])
        if PERTURB["fail"] == "cameras":
            r = {ch: b[:0] for ch, b in r.items()}
        e[f"rois_{src}"] = {ch: b[b[:, 4] >= MIN_SCORE] for ch, b in r.items()}
        e[f"cam_{src}"] = timer(f"camera lift ({src})", EC.objects, fr, {fr.cams[ch].img_idx: b for ch, b in e[f"rois_{src}"].items()})
    raw = timer("lidar read", D.lidar_points, fr, sweeps=lidar_sweeps, ring_step=PERTURB["ring_step"])
    if PERTURB["fail"] == "lidar":
        raw = raw[:0]
    e["lidar_raw"] = raw
    e["lidar_obst"] = timer("lidar L1 ground removal", EL.preprocess, raw)
    e["lidar_clusters"] = timer("lidar L2 clustering", EL.cluster, e["lidar_obst"])
    e["lidar_objects"] = timer("lidar L3 box fit + class", EL.objects, e["lidar_obst"], e["lidar_clusters"])
    e["radar_pts"] = timer("radar read", D.radar_points, fr, sweeps=radar_sweeps)
    if PERTURB["fail"] == "radar":
        e["radar_pts"] = e["radar_pts"][:0]
    e["radar_objects"] = timer("radar L3 clustering", ER.objects, e["radar_pts"])
    e["counts"] = dict(sample=fr.sample, lidar_L0_points=len(raw), lidar_L1_points=len(e["lidar_obst"]),
                       lidar_L2_clusters=len(e["lidar_clusters"]),
                       lidar_L2_points=int(sum(len(c) for c in e["lidar_clusters"])),
                       lidar_L3_objects=len(e["lidar_objects"]), radar_L1_points=len(e["radar_pts"]),
                       radar_L3_objects=len(e["radar_objects"]))
    return e


def gt_oracle(e):
    tgt, _ = D.eval_gt(e["frame"])
    return [dict(g, score=1.0, src="gt") for g in tgt]


def pipelines():
    """name -> (description, function(edge outputs) -> object list). Extended by central.py in phase 2."""
    P = {}
    for s in CAM_SOURCES:
        P[f"C[{s}]"] = (f"camera only, {CAM_LABEL[s]}, flat-ground lift", lambda e, s=s: e[f"cam_{s}"])
    P["L"] = ("LiDAR only, classical clusters + boxes", lambda e: e["lidar_objects"])
    P["R"] = ("radar only, clustered points", lambda e: e["radar_objects"])
    try:
        import central
        P.update(central.pipelines(CAM_SOURCES, CAM_LABEL))
    except ImportError:
        pass
    return P


# ---------------------------------------------------------------------------------------------------
def selftest(frames, tables):
    """Consistency checks of the frame chain, the evaluator and the sensors."""
    ok = True
    # 1. evaluator: GT as detections
    s, _, _ = EV.evaluate(frames, [gt_oracle({"frame": f}) for f in frames])
    print(f"[1] GT as detections: recall {s['recall']:.3f}, precision {s['precision']:.3f}, mAP {s['mAP']:.3f}, "
          f"mean error {s['err_mean']:.3f} m")
    ok &= s["recall"] > 0.999 and s["precision"] > 0.999 and s["mAP"] > 0.999
    # 2. camera chain: GT projected through T_ref_cam vs the 2D GT boxes cached by the emulation
    sys.path.insert(0, cm.NUSC_SIM)
    import geometry as geo
    gt2d = pd.read_csv(os.path.join(EC.DET_CACHE, "gt.csv"))
    ious = []
    for fr in frames[:40]:
        for ch, cam in fr.cams.items():
            ref = gt2d[gt2d.img == cam.img_idx]
            T_cam_ref = geo.invert_T(cam.T_ref_cam)
            for g in fr.gt:
                b = geo.project_box_2d(cam.K, T_cam_ref, g["T_ref_obj"], (g["l"], g["w"], g["h"]), (cam.W, cam.H))
                if b is None or len(ref) == 0:
                    continue
                rb = ref[["x", "y", "w", "h"]].to_numpy()
                iou = geo.iou_matrix([b], np.column_stack([rb[:, :2], rb[:, :2] + rb[:, 2:]]))[0]
                if iou.max() > 0.5:
                    ious.append(iou.max())
    print(f"[2] camera chain: median IoU of re-projected GT vs cached GT boxes {np.median(ious):.3f} (n={len(ious)})")
    ok &= np.median(ious) > 0.95
    # 3. LiDAR chain: points inside GT boxes vs the annotation's own LiDAR point count
    ratios = []
    for fr in frames[:40]:
        p = D.lidar_points(fr)
        for g in fr.gt:
            if g["n_lidar"] < 20:
                continue
            q = (np.linalg.inv(g["T_ref_obj"]) @ np.column_stack([p[:, :3], np.ones(len(p))]).T)[:3]
            inside = (np.abs(q[0]) <= g["l"] / 2) & (np.abs(q[1]) <= g["w"] / 2) & (np.abs(q[2]) <= g["h"] / 2)
            ratios.append(inside.sum() / g["n_lidar"])
    print(f"[3] LiDAR chain: points in GT box / annotated count, median {np.median(ratios):.2f} (n={len(ratios)})")
    ok &= 0.8 < np.median(ratios) < 1.2
    # 4. radar: radial velocity of radar points inside moving GT boxes vs GT radial velocity
    errs = []
    for fr in frames:
        r = D.radar_points(fr)
        for g in fr.gt:
            if g["n_radar"] == 0 or not np.isfinite(g["vx"]) or math.hypot(g["vx"], g["vy"]) < 2:
                continue
            q = np.linalg.inv(g["T_ref_obj"]) @ np.column_stack([r[:, :3], np.ones(len(r))]).T
            inside = (np.abs(q[0]) <= g["l"] / 2 + 0.5) & (np.abs(q[1]) <= g["w"] / 2 + 0.5)
            for x, y, _, vx, vy, *_ in r[inside]:
                u = np.array([x, y]) / math.hypot(x, y)
                errs.append(abs((np.array([vx, vy]) - np.array([g["vx"], g["vy"]])) @ u))
    print(f"[4] radar: |radial velocity error| on moving objects, median {np.median(errs):.2f} m/s (n={len(errs)})")
    ok &= np.median(errs) < 1.0
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--only", help="regex on architecture names")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--lidar-sweeps", type=int, default=1)
    p.add_argument("--radar-sweeps", type=int, default=1)
    p.add_argument("--tag", default="", help="suffix for the output files (sensitivity runs)")
    p.add_argument("--cam-yaw-err", type=float, default=0.0, help="camera extrinsic yaw error [deg]")
    p.add_argument("--ring-step", type=int, default=1, help="keep every n-th LiDAR beam")
    p.add_argument("--fail", choices=["lidar", "radar", "cameras"], help="sensor that delivers nothing")
    a = p.parse_args()

    frames = D.frames(max_samples=a.max_samples)
    PERTURB.update(ring_step=a.ring_step, fail=a.fail)
    if a.cam_yaw_err:
        frames = perturb_extrinsics(frames, a.cam_yaw_err)
    tables = {s: EC.rois(s) for s in CAM_SOURCES}
    if a.selftest:
        sys.exit(0 if selftest(frames, tables) else 1)

    P = pipelines()
    names = [n for n in P if not a.only or re.search(a.only, n)]
    import edge_seg
    if edge_seg.load(len(frames) - 1) is None:
        names = [n for n in names if "paint" not in n]
        print("node masks not computed yet (fusion/edge_seg.py): paint architectures skipped")
    timer = Timer()
    dets = {n: [] for n in names}
    counts = []
    t0 = time.perf_counter()
    for i, fr in enumerate(frames):
        e = edge_outputs(fr, tables, timer, a.lidar_sweeps, a.radar_sweeps, index=i)
        counts.append(e["counts"])
        for n in names:
            dets[n].append(timer(f"central: {n}", P[n][1], e))
        if (i + 1) % 100 == 0 or i + 1 == len(frames):
            print(f"frame {i + 1}/{len(frames)}  {time.perf_counter() - t0:6.1f} s", flush=True)

    out = cm.out_dir("fusion")
    rows, recs = [], []
    for n in names:
        s, gdf, _ = EV.evaluate(frames, dets[n])
        rows.append({"arch": n, "description": P[n][0], **s})
        recs.append(gdf.assign(arch=n))
        print(f"{n:34s} recall {s['recall']:.3f} [{s['recall_ci_lo']:.3f}, {s['recall_ci_hi']:.3f}]  "
              f"prec {s['precision']:.3f}  recall_cls {s['recall_cls']:.3f}  mAP {s['mAP']:.3f}  "
              f"err {s.get('err_mean', np.nan):.2f} m  AVE_veh {s['AVE_vehicle']:.2f}")
    tag = f"_{a.tag}" if a.tag else ""
    if a.only and not a.tag:
        print("--only without --tag: results printed, not written (summary.csv must keep every architecture)")
    elif not a.max_samples:
        pd.DataFrame(rows).to_csv(os.path.join(out, f"summary{tag}.csv"), index=False, float_format="%.4f")
        pd.DataFrame(counts).to_csv(os.path.join(out, f"counts{tag}.csv"), index=False)
        pd.concat(recs).to_csv(os.path.join(out, f"gt_records{tag}.csv.gz"), index=False, float_format="%.3f")
        pd.DataFrame([{"stage": k, "ms_mean": np.mean(v), "ms_p95": np.percentile(v, 95), "n": len(v)}
                      for k, v in timer.ms.items()]).to_csv(os.path.join(out, f"timing{tag}.csv"), index=False,
                                                            float_format="%.3f")
        print(f"written to {out} (all numbers MEASURED on nuScenes mini, {len(frames)} keyframes)")


if __name__ == "__main__":
    main()
