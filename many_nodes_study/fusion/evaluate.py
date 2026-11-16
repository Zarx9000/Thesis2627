"""
evaluate.py -- Scores object lists against nuScenes ground truth (reference ego frame, keyframes).

Two metric families.

1. Autoware-playground evaluator style (reimplemented from Playground_Autoware_2 evaluator.py, which
   needs ROS): Hungarian matching on BEV centre distance, a pair allowed only inside the gate
   (default 2 m + 5 % of range; fixed gates 0.5 / 1 / 2 / 4 m as sensitivity). Recall per GT range bin,
   precision per detection range bin, radial / lateral error split of matched pairs.
     class-agnostic : every detection (including UNKNOWN clusters) against every target object.
                      This is what matters for collision avoidance: "is something there?"
     class-aware    : vehicle detections against vehicle GT, pedestrian against pedestrian.
2. nuScenes detection style [1]: AP per class from centre-distance matching (greedy in score order,
   thresholds 0.5 / 1 / 2 / 4 m, min recall and min precision 0.1), mAP over vehicle and pedestrian,
   mean translation error (ATE) and mean velocity error (AVE) of the true positives at 2 m.
   Note: nuScenes uses class-specific ranges (car 50 m, pedestrian 40 m); here 50 m for both.

Ignore regions: an unmatched detection within 2 m (or inside the footprint plus 0.5 m) of an 'ignore'
object (bicycle, motorcycle, barrier, cone, ...) is dropped instead of counted as a false positive.

Uncertainty: 10 scenes only. Recall and mAP get 95 % bootstrap intervals over scenes (1000 resamples).
"""

import math

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BINS = [(0, 10), (10, 20), (20, 30), (30, 50)]
FIXED_GATES = [0.5, 1.0, 2.0, 4.0]
AP_THRESHOLDS = [0.5, 1.0, 2.0, 4.0]
CLASSES = ["vehicle", "pedestrian"]


def gate_default(r):
    return 2.0 + 0.05 * r


def match_within(cost, gate):
    """Hungarian matching that only allows pairs with cost <= gate (one gate per row): first maximises the
    number of pairs inside the gate, then minimises their total distance. As evaluator.match_within."""
    if cost.size == 0:
        return []
    allowed = cost <= gate[:, None]
    gi, di = linear_sum_assignment(np.where(allowed, cost, 1e6))
    return [(g, d) for g, d in zip(gi, di) if allowed[g, d]]


def _ignored(d, ign):
    for g in ign:
        dx, dy = d["x"] - g["x"], d["y"] - g["y"]
        if math.hypot(dx, dy) < 2.0:
            return True
        c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
        if abs(c * dx + s * dy) < g["l"] / 2 + 0.5 and abs(-s * dx + c * dy) < g["w"] / 2 + 0.5:
            return True
    return False


def score_frame(fi, scene, tgt, ign, dets):
    """Per-GT and per-detection records of one keyframe."""
    gx = np.array([[g["x"], g["y"]] for g in tgt]).reshape(-1, 2)
    dx = np.array([[d["x"], d["y"]] for d in dets]).reshape(-1, 2)
    grng = np.hypot(gx[:, 0], gx[:, 1])
    cost = np.linalg.norm(gx[:, None] - dx[None], axis=2) if len(gx) and len(dx) else np.zeros((len(gx), len(dx)))

    gt_rows = [dict(frame=fi, scene=scene, group=g["group"], range=grng[i], vis=g["vis"], n_lidar=g["n_lidar"],
                    n_radar=g["n_radar"]) for i, g in enumerate(tgt)]
    det_hit_any = np.zeros(len(dets), bool)

    def run(tag, gate_vec, gi_mask=None, di_mask=None):
        gi_idx = np.flatnonzero(gi_mask) if gi_mask is not None else np.arange(len(tgt))
        di_idx = np.flatnonzero(di_mask) if di_mask is not None else np.arange(len(dets))
        pairs = match_within(cost[np.ix_(gi_idx, di_idx)], gate_vec[gi_idx]) if len(gi_idx) and len(di_idx) else []
        return [(gi_idx[a], di_idx[b]) for a, b in pairs]

    ggrp = np.array([g["group"] for g in tgt])
    dgrp = np.array([d["group"] for d in dets])
    gates = {"default": gate_default(grng), **{f"{t:g}m": np.full(len(tgt), t) for t in FIXED_GATES}}
    for name, gv in gates.items():
        for gi, di in run(name, gv):
            gt_rows[gi][f"hit_{name}"] = True
            if name == "default":
                det_hit_any[di] = True
                g, d = tgt[gi], dets[di]
                ex, ey = d["x"] - g["x"], d["y"] - g["y"]
                ux, uy = g["x"] / max(grng[gi], 1e-6), g["y"] / max(grng[gi], 1e-6)
                gt_rows[gi].update(err=math.hypot(ex, ey), err_radial=ex * ux + ey * uy, err_lateral=-ex * uy + ey * ux,
                                   det_src=d.get("src", ""))
                if np.isfinite(d.get("vx", np.nan)) and np.isfinite(g["vx"]):
                    gt_rows[gi]["vel_err"] = math.hypot(d["vx"] - g["vx"], d["vy"] - g["vy"])
                    gt_rows[gi]["vel_err_radial"] = abs((d["vx"] - g["vx"]) * ux + (d["vy"] - g["vy"]) * uy)
    # class-aware, default gate
    det_hit_cls = np.zeros(len(dets), bool)
    for c in CLASSES:
        for gi, di in run("cls", gates["default"], ggrp == c, dgrp == c):
            gt_rows[gi]["hit_cls"] = True
            det_hit_cls[di] = True
    det_rows = []
    for j, d in enumerate(dets):
        r = math.hypot(d["x"], d["y"])
        ign_j = (not det_hit_any[j]) and _ignored(d, ign)
        det_rows.append(dict(frame=fi, scene=scene, group=d["group"], range=r, score=d["score"], src=d.get("src", ""),
                             tp=bool(det_hit_any[j]), tp_cls=bool(det_hit_cls[j]), ignored=ign_j))
    return gt_rows, det_rows


def ap_per_class(frames_gt, frames_det, cls, thr):
    """nuScenes-style AP for one class and one centre-distance threshold [1]."""
    n_gt = sum(sum(g["group"] == cls for g in tgt) for tgt, _ in frames_gt)
    if n_gt == 0:
        return np.nan, []
    cand = []
    for fi, dets in enumerate(frames_det):
        _, ign = frames_gt[fi]
        tgt = frames_gt[fi][0]
        for d in dets:
            if d["group"] != cls:
                continue
            near_tgt = any(math.hypot(d["x"] - g["x"], d["y"] - g["y"]) < thr for g in tgt if g["group"] == cls)
            if not near_tgt and _ignored(d, ign):
                continue
            cand.append((d["score"], fi, d))
    cand.sort(key=lambda c: -c[0])
    taken = [np.zeros(len(tgt), bool) for tgt, _ in frames_gt]
    tp, errs = [], []
    for _, fi, d in cand:
        tgt = frames_gt[fi][0]
        best, bj = thr, -1
        for j, g in enumerate(tgt):
            if g["group"] == cls and not taken[fi][j]:
                e = math.hypot(d["x"] - g["x"], d["y"] - g["y"])
                if e < best:
                    best, bj = e, j
        if bj >= 0:
            taken[fi][bj] = True
            tp.append(1)
            g = tgt[bj]
            v = math.hypot(d["vx"] - g["vx"], d["vy"] - g["vy"]) if np.isfinite(d.get("vx", np.nan)) and np.isfinite(g["vx"]) else np.nan
            errs.append((best, v))
        else:
            tp.append(0)
    if not tp:
        return 0.0, errs
    tp = np.array(tp)
    ctp = np.cumsum(tp)
    prec = ctp / np.arange(1, len(tp) + 1)
    rec = ctp / n_gt
    grid = np.linspace(0, 1, 101)
    p_interp = np.interp(grid, rec, prec, right=0)
    # precision envelope (monotone non-increasing), as in the devkit's accumulate()
    p_interp = np.maximum.accumulate(p_interp[::-1])[::-1]
    p_interp[grid > rec.max()] = 0
    p = p_interp[round(100 * 0.1) + 1:] - 0.1
    p[p < 0] = 0
    return float(np.mean(p) / (1 - 0.1)), errs


def nuscenes_metrics(frames_gt, frames_det):
    out = {}
    aps = []
    for c in CLASSES:
        per_thr = []
        for t in AP_THRESHOLDS:
            ap, errs = ap_per_class(frames_gt, frames_det, c, t)
            per_thr.append(ap)
            if t == 2.0:
                e = np.array(errs).reshape(-1, 2)
                out[f"ATE_{c}"] = float(np.nanmean(e[:, 0])) if len(e) else np.nan
                out[f"AVE_{c}"] = float(np.nanmean(e[:, 1])) if len(e) and np.isfinite(e[:, 1]).any() else np.nan
        out[f"AP_{c}"] = float(np.nanmean(per_thr))
        aps.append(out[f"AP_{c}"])
    out["mAP"] = float(np.nanmean(aps))
    return out


def summarize(gdf, ddf):
    """Headline numbers of one architecture (dict)."""
    gdf = gdf.copy()
    for c in [c for c in gdf.columns if c.startswith("hit")]:
        gdf[c] = gdf[c].fillna(False).astype(bool)
    d = ddf.loc[~ddf.ignored.astype(bool).to_numpy()]
    s = {"recall": gdf.hit_default.mean(), "precision": d.tp.mean() if len(d) else np.nan,
         "recall_cls": gdf.hit_cls.mean() if "hit_cls" in gdf else np.nan}
    named = d[d.group.isin(CLASSES)]
    s["precision_cls"] = named.tp_cls.mean() if len(named) else np.nan
    s["unknown_share"] = (d.group == "unknown").mean() if len(d) else np.nan
    for c in CLASSES:
        s[f"recall_{c}"] = gdf[gdf.group == c].hit_default.mean()
    for lo, hi in BINS:
        m = (gdf.range >= lo) & (gdf.range < hi)
        s[f"recall_{lo}_{hi}"] = gdf[m].hit_default.mean()
        md = (d.range >= lo) & (d.range < hi)
        s[f"precision_{lo}_{hi}"] = d[md].tp.mean() if md.any() else np.nan
    for t in FIXED_GATES:
        s[f"recall_gate_{t:g}m"] = gdf[f"hit_{t:g}m"].mean()
    if "err" in gdf:
        s["err_mean"] = gdf.err.mean()
        s["err_radial_abs"] = gdf.err_radial.abs().mean()
        s["err_lateral_abs"] = gdf.err_lateral.abs().mean()
    s["vel_err"] = gdf.vel_err.mean() if "vel_err" in gdf else np.nan
    s["vel_avail"] = gdf.vel_err.notna().sum() / max(gdf.hit_default.sum(), 1) if "vel_err" in gdf else 0.0
    s["dets_per_frame"] = len(d) / max(gdf.frame.nunique(), 1)
    return s


def bootstrap_recall(gdf, n=1000, seed=0, col="hit_default"):
    """95 % interval of recall, resampling whole scenes."""
    rng = np.random.default_rng(seed)
    g = gdf.assign(h=gdf[col].fillna(False).astype(float)).groupby("scene").h.agg(["sum", "count"])
    scenes = g.index.to_numpy()
    vals = []
    for _ in range(n):
        pick = g.loc[rng.choice(scenes, len(scenes))]
        vals.append(pick["sum"].sum() / pick["count"].sum())
    return np.percentile(vals, [2.5, 97.5])


def evaluate(frames, dets_per_frame):
    """Records and nuScenes metrics for one architecture. dets_per_frame: list (per frame) of object dicts."""
    from data import eval_gt
    g_rows, d_rows, fgt = [], [], []
    for fi, (fr, dets) in enumerate(zip(frames, dets_per_frame)):
        tgt, ign = eval_gt(fr)
        dets = [d for d in dets if math.hypot(d["x"], d["y"]) <= 55]
        a, b = score_frame(fi, fr.scene, tgt, ign, dets)
        g_rows += a
        d_rows += b
        fgt.append((tgt, ign))
    gdf, ddf = pd.DataFrame(g_rows), pd.DataFrame(d_rows)
    for c in ["hit_default", "hit_cls"] + [f"hit_{t:g}m" for t in FIXED_GATES]:
        if c not in gdf:
            gdf[c] = False
    if ddf.empty:
        ddf = pd.DataFrame(columns=["frame", "scene", "group", "range", "score", "src", "tp", "tp_cls", "ignored"])
    s = summarize(gdf, ddf)
    s.update(nuscenes_metrics(fgt, [[d for d in ds if math.hypot(d["x"], d["y"]) <= 55] for ds in dets_per_frame]))
    lo, hi = bootstrap_recall(gdf)
    s["recall_ci_lo"], s["recall_ci_hi"] = lo, hi
    return s, gdf, ddf
