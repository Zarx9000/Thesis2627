#!/usr/bin/env python3
"""
autoware_yolox_analyse.py -- Score the Autoware YOLOX-s+ baseline on nuScenes mini and compare it with the M03 nodes.

Purpose: M06 plan step 1 and M03 interim test P4. Uses the cache of autoware_yolox_nuscenes.py and M03's emulation
         cache (same images, same projected labels) to report:
           A. recall per distance bin at Autoware's score threshold 0.35, IoU 0.3 (primary) and 0.5, for the person
              and vehicle groups as in M03, next to YOLO11n at 1280 px (M03's old reference) and the node tilings
              n1 (1 node per camera, 4.0 px/deg) and t116 (11.6 deg nodes, 24.8 px/deg), int8 and float;
           B. the same node recalls RELATIVE to Autoware (1.00 = as good as Autoware): the P4 swap of reference;
           C. class-aware recall per Autoware class and a confusion table (nuScenes TRAILER ground truth may be
              matched by a TRUCK detection: Autoware's YOLOX has no trailer class);
           D. precision per group at 0.35 and average precision (AP) per group from the boxes stored down to 0.05.
         Ground truth: projected 3D nuScenes labels with visibility >= 2 (as M03). Precision counts a detection as
         correct if it overlaps any labelled object of its group (any visibility); unlabelled far objects therefore
         count as false positives, so precision is a lower bound.
Inputs:  M06_node_perception_model/data/baseline_cache/{gt.csv, autoware_dets.csv, run_log.json};
         M03_offline_analysis/data/emulation_cache/{gt.csv, preds.npy} (read only).
Outputs: M06_node_perception_model/results/baseline_recall_vs_distance.csv, baseline_relative_to_autoware.csv,
         baseline_per_class.csv, baseline_confusion.csv, baseline_summary.json;
         figures/baseline_recall_vs_distance.png. Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/baseline/autoware_yolox_analyse.py
         CPU only, under 1 min.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
REPO = os.path.dirname(STUDY)
sys.path.insert(0, os.path.join(REPO, "M03_offline_analysis"))
import common as cm                                                    # noqa: E402
sys.path.insert(0, os.path.join(REPO, "M03_offline_analysis", "emulation"))
sys.path.insert(0, cm.SST)
sys.path.insert(0, cm.NUSC_SIM)
import labels as lab                                                   # noqa: E402  (M02, read only)
from metrics.accuracy import box_iou                                   # noqa: E402  (M01, read only)
from nuscenes_detectors import CACHE as M03_CACHE, DETECTORS, TILING_NAMES   # noqa: E402  (M03)
from nuscenes_detectors_analyse import BINS, greedy_hits              # noqa: E402  (M03)
from autoware_yolox_nuscenes import CACHE, DET_GROUP, GROUP_ID, SCORE_AUTOWARE   # noqa: E402

RES = os.path.join(STUDY, "results")
FIG = os.path.join(STUDY, "figures")
GNAME = {0: "person", 1: "vehicle"}
IOUS = (0.3, 0.5)
# M03 comparison rows: (label, detector, tiling)
M03_ROWS = [("YOLO11n 1280 px (M03 reference)", "y11n", "full1280"),
            ("node n1 int8 (4.0 px/deg)", "y11n_int8", "n1"), ("node t116 int8 (24.8 px/deg)", "y11n_int8", "t116"),
            ("node n1 float (4.0 px/deg)", "y11n", "n1"), ("node t116 float (24.8 px/deg)", "y11n", "t116")]
AW = "Autoware YOLOX-s+ 960 px (FP32)"
# class-aware matching key: TRAILER ground truth may be matched by TRUCK (no trailer class in Autoware's YOLOX)
MATCH_KEY = {lab.TRAILER: lab.TRUCK}


def load():
    gt = pd.read_csv(os.path.join(CACHE, "gt.csv"))
    det = pd.read_csv(os.path.join(CACHE, "autoware_dets.csv"))
    with open(os.path.join(CACHE, "run_log.json")) as f:
        log = json.load(f)
    m3gt = pd.read_csv(os.path.join(M03_CACHE, "gt.csv"))
    P = np.load(os.path.join(M03_CACHE, "preds.npy"))
    m3 = pd.DataFrame(P, columns=["img", "det", "til", "tile", "x", "y", "w", "h", "conf", "group"])
    return gt, det, log, m3gt, m3


def check_gt(gt, m3gt):
    """Stop if the person / vehicle ground truth differs from M03's (same images, same filter)."""
    a = gt[gt.group >= 0].groupby(["img", "group"]).size()
    b = m3gt.groupby(["img", "group"]).size()
    if not a.equals(b):
        raise SystemExit(f"ground truth differs from M03's gt.csv: {len(a)} vs {len(b)} (img, group) cells; stopping")
    print(f"ground-truth check passed: {int(b.sum())} person/vehicle boxes in {gt.img.nunique()} images match M03's gt.csv")


def group_hits(gt, det, thr):
    """bool per gt row: hit by an Autoware detection (> 0.35) of the same group, M03 greedy matching."""
    hit = np.zeros(len(gt), bool)
    d = det[(det.score > SCORE_AUTOWARE) & det.cls.isin(list(DET_GROUP))].copy()
    d["group"] = d.cls.map(lambda c: GROUP_ID[DET_GROUP[c]])
    dg = dict(tuple(d.groupby("img")))
    for img, g in gt[gt.group >= 0].groupby("img"):
        p = dg.get(img)
        if p is None:
            continue
        hit[g.index] = greedy_hits(p[["x", "y", "w", "h"]].to_numpy(), p.group.to_numpy(), p.score.to_numpy(),
                                   g[["x", "y", "w", "h"]].to_numpy(), g.group.to_numpy(), thr)
    return hit


def m03_hits(m3gt, m3, detector, tiling, thr):
    """bool per M03 gt row for one M03 detector + tiling, exactly as M03's analysis does it."""
    d_id, t_id = DETECTORS.index(detector), TILING_NAMES.index(tiling)
    p_all = m3[(m3.det == d_id) & (m3.til == t_id)]
    pg = dict(tuple(p_all.groupby("img")))
    hit = np.zeros(len(m3gt), bool)
    for img, g in m3gt.groupby("img"):
        p = pg.get(img)
        if p is None:
            continue
        hit[g.index] = greedy_hits(p[["x", "y", "w", "h"]].to_numpy(), p.group.to_numpy(), p.conf.to_numpy(),
                                   g[["x", "y", "w", "h"]].to_numpy(), g.group.to_numpy(), thr)
    return hit


def class_aware(gt, det, thr=0.3):
    """Per Autoware class: class-aware recall, class-agnostic recall, and the class of the best-overlapping detection."""
    d = det[det.score > SCORE_AUTOWARE]
    dg = dict(tuple(d.groupby("img")))
    aware = np.zeros(len(gt), bool)
    agnostic = np.zeros(len(gt), bool)
    best_cls = np.full(len(gt), -1)
    for img, g in gt.groupby("img"):
        p = dg.get(img)
        if p is None:
            continue
        pb, pc, ps = p[["x", "y", "w", "h"]].to_numpy(), p.cls.to_numpy(), p.score.to_numpy()
        gb = g[["x", "y", "w", "h"]].to_numpy()
        gk = np.array([MATCH_KEY.get(c, c) for c in g.cls])
        aware[g.index] = greedy_hits(pb, pc, ps, gb, gk, thr)
        agnostic[g.index] = greedy_hits(pb, np.zeros(len(pb)), ps, gb, np.zeros(len(gb)), thr)
        iou = box_iou(pb, gb)
        j = iou.argmax(axis=0)
        ok = iou.max(axis=0) >= thr
        best_cls[g.index] = np.where(ok, pc[j], -1)
    return aware, agnostic, best_cls


def precision(gt, det, thr=0.3):
    """Per group: share of Autoware detections (> 0.35) that overlap any labelled object of their group (any visibility)."""
    d = det[(det.score > SCORE_AUTOWARE) & det.cls.isin(list(DET_GROUP))].copy()
    d["group"] = d.cls.map(lambda c: GROUP_ID[DET_GROUP[c]])
    gg = dict(tuple(gt[gt.group >= 0].groupby("img")))
    ok = np.zeros(len(d), bool)
    for img, p in d.groupby("img"):
        g = gg.get(img)
        if g is None:
            continue
        iou = box_iou(p[["x", "y", "w", "h"]].to_numpy(), g[["x", "y", "w", "h"]].to_numpy())
        iou[p.group.to_numpy()[:, None] != g.group.to_numpy()[None, :]] = 0
        ok[d.index.get_indexer(p.index)] = iou.max(axis=1) >= thr
    sel = {k: (d.group == k).to_numpy() for k in (0, 1)}
    return {GNAME[k]: (float(ok[s].mean()) if s.any() else None) for k, s in sel.items()}, \
        {GNAME[k]: int(s.sum()) for k, s in sel.items()}


def average_precision(gt, det, group, thr):
    """All-point AP for one group. GT = visibility >= 2; a detection whose best match is a visibility < 2 object is ignored."""
    d = det[det.cls.isin([c for c, g in DET_GROUP.items() if GROUP_ID[g] == group])].sort_values("score", ascending=False)
    g_all = gt[gt.group == group]
    gg = {img: (g[["x", "y", "w", "h"]].to_numpy(), (g.vis >= 2).to_numpy()) for img, g in g_all.groupby("img")}
    used = {img: np.zeros(len(v[0]), bool) for img, v in gg.items()}
    tp, fp = [], []
    for r in d.itertuples():
        if r.img not in gg:
            tp.append(0); fp.append(1); continue
        gb, valid = gg[r.img]
        iou = box_iou(np.array([[r.x, r.y, r.w, r.h]]), gb)[0]
        free = (iou >= thr) & valid & ~used[r.img]
        if free.any():                                                # best unused visible object: true positive
            j = int(np.where(free, iou, -1).argmax())
            used[r.img][j] = True; tp.append(1); fp.append(0)
        elif ((iou >= thr) & ~valid).any():
            continue                                                  # only overlaps barely visible objects: ignored
        else:
            tp.append(0); fp.append(1)                                # no overlap, or a duplicate
    npos = int((g_all.vis >= 2).sum())
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec, prec = tp / max(npos, 1), tp / np.maximum(tp + fp, 1)
    mprec = np.concatenate([[0], prec, [0]])
    mrec = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]])
    for i in range(len(mprec) - 2, -1, -1):
        mprec[i] = max(mprec[i], mprec[i + 1])
    k = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[k + 1] - mrec[k]) * mprec[k + 1]))


def main():
    gt, det, log, m3gt, m3 = load()
    check_gt(gt, m3gt)
    os.makedirs(RES, exist_ok=True)
    pd.set_option("display.width", 250)

    # ---- A and B: per group and distance bin, Autoware next to the M03 detectors ----
    vis_m = gt.vis >= 2
    gp = gt[(gt.group >= 0)].copy()
    m3v = m3gt.copy()
    rows = []
    for thr in IOUS:
        gp[AW] = group_hits(gt, det, thr)[gp.index]
        for label, dname, til in M03_ROWS:
            m3v[label] = m03_hits(m3gt, m3, dname, til, thr)
        a = gp[gp.vis >= 2].copy(); a["bin"] = pd.cut(a.dist_m, BINS)
        b = m3v[m3v.vis >= 2].copy(); b["bin"] = pd.cut(b.dist_m, BINS)
        for gid in (0, 1):
            for (bin_a, da), (bin_b, db) in zip(a[a.group == gid].groupby("bin", observed=False),
                                                b[b.group == gid].groupby("bin", observed=False)):
                assert str(bin_a) == str(bin_b) and len(da) == len(db)
                r = dict(iou=thr, group=GNAME[gid], dist_bin=str(bin_a), n=len(da), **{AW: da[AW].mean()})
                r.update({label: db[label].mean() for label, _, _ in M03_ROWS})
                rows.append(r)
        # 0-50 m summary row per group
        for gid in (0, 1):
            da, db = a[(a.group == gid) & (a.dist_m <= 50)], b[(b.group == gid) & (b.dist_m <= 50)]
            r = dict(iou=thr, group=GNAME[gid], dist_bin="(0, 50] all", n=len(da), **{AW: da[AW].mean()})
            r.update({label: db[label].mean() for label, _, _ in M03_ROWS})
            rows.append(r)
    A = pd.DataFrame(rows)
    A.round(4).to_csv(os.path.join(RES, "baseline_recall_vs_distance.csv"), index=False)
    B = A[["iou", "group", "dist_bin", "n"]].copy()
    B["autoware_abs"] = A[AW]
    for label, _, _ in M03_ROWS:
        B[label] = np.where(A[AW] > 0, A[label] / A[AW].where(A[AW] > 0), np.nan)
    B.round(4).to_csv(os.path.join(RES, "baseline_relative_to_autoware.csv"), index=False)
    short = {AW: "Autoware", M03_ROWS[0][0]: "Y11n1280", M03_ROWS[1][0]: "n1 int8", M03_ROWS[2][0]: "t116 int8",
             M03_ROWS[3][0]: "n1 float", M03_ROWS[4][0]: "t116 float"}
    print("\nA. Recall per distance bin, IoU 0.3, visibility >= 2 (MEASURED; Autoware at score > 0.35, M03 detectors at 0.25):")
    print(A[A.iou == 0.3].rename(columns=short).round(2).to_string(index=False))
    print("\nB. Node recall RELATIVE to Autoware (1.00 = as good as Autoware), IoU 0.3 (P4):")
    print(B[B.iou == 0.3].rename(columns=short).round(2).to_string(index=False))

    # ---- C: per Autoware class ----
    aware, agnostic, best = class_aware(gt, det)
    sel = (vis_m & (gt.dist_m <= BINS[-1])).to_numpy()                 # visibility >= 2, 0 to 100 m, as section A
    v = gt[sel].copy()
    v["aware"], v["agnostic"], v["best"] = aware[sel], agnostic[sel], best[sel]
    C = (v.groupby("cls").agg(n=("aware", "size"), recall_class_aware=("aware", "mean"),
                              recall_any_class=("agnostic", "mean")).reset_index())
    C.insert(0, "class", C.cls.map(lab.NAMES))
    C.round(4).to_csv(os.path.join(RES, "baseline_per_class.csv"), index=False)
    conf = pd.crosstab(v.cls.map(lab.NAMES), v.best.map(lambda c: lab.NAMES.get(c, "none")))
    conf.to_csv(os.path.join(RES, "baseline_confusion.csv"))
    print("\nC. Per Autoware class, 0 to 100 m, IoU 0.3, visibility >= 2 (TRAILER may be matched by TRUCK):")
    print(C.drop(columns="cls").round(2).to_string(index=False))
    print("\nConfusion (rows: nuScenes class mapped to Autoware; columns: class of the best-overlapping detection > 0.35).")
    print("Best overlap per object, not one-to-one matching, so a row does not equal the class-aware recall above:")
    print(conf.to_string())
    # trailer check: for each trailer label, the best-overlapping detection (> 0.35, IoU >= 0.3): does that same
    # detection overlap a truck label (the tractor) even more? Then one box covers tractor and trailer.
    d35 = det[det.score > SCORE_AUTOWARE]
    tr_n, tr_shared, tr_pos = 0, 0, set()
    for r in v[v.cls == lab.TRAILER].itertuples():
        tr_n += 1
        tr_pos.add((round(r.x, -1), round(r.y, -1)))
        p, g = d35[d35.img == r.img], gt[gt.img == r.img]
        if not len(p):
            continue
        iou = box_iou(p[["x", "y", "w", "h"]].to_numpy(), np.array([[r.x, r.y, r.w, r.h]]))[:, 0]
        i = int(iou.argmax())
        if iou[i] < 0.3:
            continue
        io2 = box_iou(p.iloc[[i]][["x", "y", "w", "h"]].to_numpy(), g[["x", "y", "w", "h"]].to_numpy())[0]
        if g.cls.iloc[int(io2.argmax())] == lab.TRUCK:
            tr_shared += 1
    trailer_check = dict(trailers=tr_n, best_detection_overlaps_a_truck_label_more=tr_shared,
                         distinct_image_positions_10px=len(tr_pos))
    print(f"Trailer labels whose best detection overlaps a truck label more than the trailer: {tr_shared} of {tr_n} "
          f"({len(tr_pos)} distinct image positions at 10 px: few physical trailers)")

    # ---- D: precision and AP ----
    prec, ndet = precision(gt, det)
    ap = {f"{GNAME[g]}_iou{thr}": average_precision(gt, det, g, thr) for g in (0, 1) for thr in IOUS}
    summary = dict(run=log, precision_at_035_iou03_lower_bound=prec, detections_at_035=ndet, ap=ap,
                   trailer_check=trailer_check,
                   gt_boxes=dict(all_classes=int(len(gt)), person_vehicle=int((gt.group >= 0).sum()),
                                 person_vehicle_vis2=int(((gt.group >= 0) & (gt.vis >= 2)).sum())),
                   images=int(log["images"]), images_with_labels=int(gt.img.nunique()),
                   note="FP32 onnxruntime; Autoware deploys TensorRT int8 (not measured)")
    with open(os.path.join(RES, "baseline_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nD. Precision at 0.35, IoU 0.3 (lower bound, unlabelled objects count as false): {prec}  detections: {ndet}")
    print(f"   AP (all-point, visibility >= 2): { {k: round(x, 3) for k, x in ap.items()} }")
    print(f"   ONNX forward pass per image incl. the segmentation head, without decode and NMS (MEASURED, onnxruntime "
          f"FP32, laptop CPU): median {log['ms_median']:.0f} ms, p90 {log['ms_p90']:.0f} ms")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {AW: ("#191919", "-", "o"), M03_ROWS[0][0]: ("#666666", "--", "s"),
             M03_ROWS[1][0]: ("#f47230", "-", "^"), M03_ROWS[2][0]: ("#257de0", "-", "D")}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    a3 = A[(A.iou == 0.3) & (A.dist_bin != "(0, 50] all")]
    mids = [(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:])]
    for ax, gname in zip(axs, ("person", "vehicle")):
        d = a3[a3.group == gname]
        for col, (c, ls, mk) in style.items():
            ax.plot(mids, d[col].to_numpy(), color=c, ls=ls, marker=mk, ms=4, lw=1.4, label=col)
        ax.set_title(f"{gname} (n per bin: {', '.join(str(n) for n in d.n)})", fontsize=8.5, loc="left")
        ax.set_xlabel("distance to camera (m)"); ax.grid(True, color="#d9d9d9", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("recall (IoU 0.3, visibility >= 2)"); axs[0].set_ylim(0, 1)
    axs[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("nuScenes mini, same 2,424 images and labels: Autoware's detector vs the M03 reference and nodes (MEASURED)",
                 fontsize=9, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Autoware: FP32 onnxruntime at score > 0.35, NMS 0.7 (deploys TensorRT int8). M03 detectors at 0.25, "
             f"NMS 0.5. Projected 3D labels, visibility >= 2. Person 70 to 100 m bin: n = "
             f"{int(a3[(a3.group == 'person')].n.iloc[-1])}, not interpreted. "
             "Source: M06 baseline/autoware_yolox_analyse.py", fontsize=6.2, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "baseline_recall_vs_distance.png"), dpi=200)
    print(f"\nwritten: {RES}/baseline_*.csv, baseline_summary.json; {FIG}/baseline_recall_vs_distance.png")


if __name__ == "__main__":
    main()
