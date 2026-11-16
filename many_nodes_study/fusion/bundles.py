#!/usr/bin/env python3
"""
bundles.py -- Autoware-complete edge interface bundles: every planning input scored, plus costs.

A bundle fixes what each sensor sends so that ALL of Autoware planning's perception inputs [13] can be
produced centrally (objects with velocity, obstacle information, occupancy / free space, traffic lights):

  B0[full1280]  conventional: JPEG to the central detector, raw LiDAR sweep, radar points.
                Objects: ROI depth + unknown LiDAR objects + radar velocity (the best central route here).
                Free space: LiDAR polar ray-cast on the raw sweep. Traffic lights: central crops.
  B1[s]         mid: node ROIs + node free-space columns, LiDAR obstacle points, radar points.
                Objects: as B0 with node ROIs (CLR_mid[s]). Free space: LiDAR polar on obstacle points + node
                columns; obstacle points block. Traffic lights: on-demand crop request to the forward node.
  B2[s]         late-complete: node 3D objects + node unknown obstacles + node free-space columns, LiDAR boxes
                + a 720 B polar free-space message, radar objects. Objects: late merge (CLR_late[s]) + unknowns.
                Traffic lights: a dedicated traffic-light node sends the state.
  B3[s]         camera nodes and radar only (no LiDAR): node objects + unknowns + columns, radar objects.
s = n1 (one 256 px node per camera) or t116 (twelve 11.6 deg nodes per camera).

Scored (all MEASURED on nuScenes mini):
  single frame at the 404 keyframes: recall, class-aware recall, mAP, recall within 1 m; recall of obstacles
      outside the trained classes (other_obstacles.obstacle_hits); free space (freespace.score)
  tracked at 12 Hz over all 2,342 CAM_FRONT steps (tracker.py), scored at the keyframes: mAP, ATE, AVE,
      velocity availability. Node masks exist only at keyframes, so camera unknown obstacles are not tracked.
Costs: link Mbit/s per sensor (interfaces.py layouts + the new messages), node DNN GFLOPs/s (YOLO + SegFormer
for the free-space columns), central DNN GFLOPs/s, central CPU ms per step (MEASURED, Python).

    python many_nodes_study/fusion/bundles.py [--max-steps N]   -> results/fusion/bundles.csv
"""

import argparse
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402
import central as CE                                          # noqa: E402
import data as D                                              # noqa: E402
import edge_camera as EC                                      # noqa: E402
import edge_seg as ES                                         # noqa: E402
import evaluate as EV                                         # noqa: E402
import freespace as FS                                        # noqa: E402
import interfaces as IF                                       # noqa: E402
import other_obstacles as OO                                  # noqa: E402
import run_fusion as RF                                       # noqa: E402
import tracker as TR                                          # noqa: E402

COL_BYTES = 64                       # one byte per mask column (range code), ASSUMED layout
POLAR_BYTES = 720                    # 360 x uint16 nearest-obstacle range, ASSUMED layout


def objects_fn(b, s):
    if b == "B0":
        return lambda e: CE.radar_attach(CE.late_merge(CE.roi_depth(e, "full1280"), CE._unknown(e["lidar_objects"])),
                                         e["radar_pts"])
    if b == "B1":
        return lambda e: CE.radar_attach(CE.late_merge(CE.roi_depth(e, s), CE._unknown(e["lidar_objects"])), e["radar_pts"])
    if b == "B2":
        return lambda e: CE.late_merge(CE.late_merge(e[f"cam_{s}"], e["lidar_objects"]), e["radar_objects"], "all", "moving")
    return lambda e: CE.late_merge(e[f"cam_{s}"], e["radar_objects"], "all", "moving")


BUNDLES = {"B0[full1280]": ("B0", "full1280"), **{f"{b}[{s}]": (b, s) for b in ("B1", "B2", "B3") for s in ("n1", "t116")}}
BASE_ARCH = {"B0": "CLR_mid[full1280]", "B1": "CLR_mid[{s}]", "B2": "CLR_late[{s}]", "B3": "CR_late[{s}]"}


def free_space(b, s, e, raw, seg, objs):
    if b == "B0":
        free, _ = FS.lidar_raycast(e["frame"], raw)
        return free & ~FS.object_cells(objs)
    free = FS.camera_free(e["frame"], seg, s)[0]
    if b in ("B1", "B2"):
        free |= FS.lidar_polar(e["lidar_obst"])
    occ = FS.object_cells(objs)
    if b == "B1":
        occ |= FS.obstacle_cells(e["lidar_obst"])
    return free & ~occ


def keyframe_part(frames, max_n=None):
    tables = {s: EC.rois(s) for s in RF.CAM_SOURCES}
    dets, fs_rows, obs_rows, unk_counts = defaultdict(list), [], [], defaultdict(list)
    for i, fr in enumerate(frames[:max_n]):
        e = RF.edge_outputs(fr, tables, RF.Timer(), index=i)
        raw = e["lidar_raw"]
        seg = ES.load_raw(i)
        ref, _ = FS.lidar_raycast(fr, raw)
        fp = FS.gt_footprint(fr)
        unk = {s: FS.camera_unknown(fr, seg, s) for s in ("n1", "t116")}
        for name, (b, s) in BUNDLES.items():
            objs = objects_fn(b, s)(e)
            if b in ("B2", "B3"):
                objs = CE.late_merge(objs, unk[s])
                unk_counts[name].append(len(unk[s]))
            dets[name].append(objs)
            fs_rows.append(dict(bundle=name, frame=i, **FS.score(free_space(b, s, e, raw, seg, objs), fp, ref)))
            kinds, hit = OO.obstacle_hits(fr, objs)
            obs_rows += [dict(bundle=name, kind=k, hit=h) for k, h in zip(kinds, hit)]
        if (i + 1) % 50 == 0:
            print(f"keyframe {i + 1}/{len(frames)}", flush=True)
    return dets, pd.DataFrame(fs_rows), pd.DataFrame(obs_rows), unk_counts


def tracking_part(steps, keyframes, max_n=None):
    preds = np.load(os.path.join(D.CACHE, "sweep_preds.npy"))
    tables = {s: EC.rois(s, preds) for s in RF.CAM_SOURCES}
    per_step, ms = defaultdict(list), defaultdict(list)
    steps = steps[:max_n] if max_n else steps
    t0 = time.perf_counter()
    for i, st in enumerate(steps):
        timer = RF.Timer()
        e = RF.edge_outputs(st, tables, timer)
        for name, (b, s) in BUNDLES.items():
            tc = time.perf_counter()
            per_step[name].append(objects_fn(b, s)(e))
            ms[name].append((time.perf_counter() - tc) * 1e3)
        if (i + 1) % 200 == 0:
            print(f"step {i + 1}/{len(steps)}  {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    tracked, track_ms = {}, {}
    for name in BUNDLES:
        tc = time.perf_counter()
        tracked[name] = TR.run(steps, keyframes, per_step[name])
        track_ms[name] = (time.perf_counter() - tc) * 1e3 / len(steps)
    return tracked, {k: float(np.mean(v)) for k, v in ms.items()}, track_ms


def costs(name, b, s, unk_per_frame):
    out = IF.cm.out_dir("fusion")
    base = BASE_ARCH[b].format(s=s)
    c = IF.costs(pd.DataFrame({"arch": [base]}), pd.read_csv(os.path.join(out, "counts.csv")),
                 pd.read_csv(os.path.join(out, "timing.csv"))).iloc[0]
    H, rate = cm.C("msg_header_bytes"), IF.RATE
    nodes = 0 if b == "B0" else 6 * IF.NODES_PER_CAM[s]
    cam = c.camera_mbit_s + (nodes * (COL_BYTES + H) * 8 * rate["camera"] / 1e6 if b != "B0" else 0.0)
    if b in ("B2", "B3"):
        cam += np.mean(unk_per_frame) * cm.C("obj3d_bytes") * 8 * rate["camera"] / 1e6
    lid = c.lidar_mbit_s + ((POLAR_BYTES + H) * 8 * rate["lidar"] / 1e6 if b == "B2" else 0.0)
    if b == "B3":
        lid = 0.0
    seg = IF.seg_gflops()
    edge = c.edge_dnn_gflops_s + (nodes * seg.get(s, 0.0) * rate["camera"] if b != "B0" else 0.0)
    return dict(camera_mbit_s=cam, lidar_mbit_s=lid, radar_mbit_s=c.radar_mbit_s, total_mbit_s=cam + lid + c.radar_mbit_s,
                edge_dnn_gflops_s=edge, central_dnn_gflops_s=c.central_dnn_gflops_s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--max-keyframes", type=int)
    a = p.parse_args()
    keyframes, steps = D.frames(), D.steps()
    print(f"{len(keyframes)} keyframes, {len(steps)} tracker steps")
    dets, fs, obs, unk = keyframe_part(keyframes, a.max_keyframes)
    kf = keyframes[:a.max_keyframes] if a.max_keyframes else keyframes
    tracked, obj_ms, trk_ms = tracking_part(steps, keyframes, a.max_steps)
    rows = []
    for name, (b, s) in BUNDLES.items():
        s1, _, _ = EV.evaluate(kf, dets[name])
        s2, _, _ = EV.evaluate(keyframes, tracked[name])
        f = fs[fs.bundle == name]
        o = obs[obs.bundle == name]
        rows.append(dict(bundle=name, recall=s1["recall"], precision=s1["precision"], dets_per_frame=s1["dets_per_frame"],
                         recall_cls=s1["recall_cls"], precision_cls=s1["precision_cls"],
                         recall_1m=s1["recall_gate_1m"], mAP=s1["mAP"],
                         trk_recall=s2["recall"], trk_mAP=s2["mAP"], trk_ATE_vehicle=s2["ATE_vehicle"],
                         trk_AVE_vehicle=s2["AVE_vehicle"], trk_AVE_pedestrian=s2["AVE_pedestrian"], trk_vel_err=s2["vel_err"],
                         other_obstacles=o.hit.mean(), false_free=(f.false_free * f.fp_cells).sum() / f.fp_cells.sum(),
                         free_cov=f.free_cov.mean(), free_m2=f.free_m2.mean(),
                         central_objects_ms=obj_ms[name], central_tracker_ms=trk_ms[name], **costs(name, b, s, unk[name] or [0])))
    df = pd.DataFrame(rows)
    out = cm.out_dir("fusion")
    if not (a.max_steps or a.max_keyframes):
        df.to_csv(os.path.join(out, "bundles.csv"), index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
