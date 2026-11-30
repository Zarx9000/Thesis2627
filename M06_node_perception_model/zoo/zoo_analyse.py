#!/usr/bin/env python3
"""
zoo_analyse.py -- ST YOLOX-nano and YOLO11n int8 (as they are) at node px/deg vs Autoware: pedestrians.

Purpose: M06 plan step 2. Person group only (the ST model detects only persons). For every model, input size and
         tiling, on the same 2,424 nuScenes mini images and labels:
           - recall per distance bin (IoU 0.3 and 0.5, visibility >= 2) at the fixed scores 0.25 (M03's setting) and
             0.5 (ST's deployment example); detections of all tiles of an image are pooled, as in M03;
           - precision against labelled persons and false positives (FP) per image at those scores, after cross-tile
             NMS (M03's nms, IoU 0.5). A detection counts as correct if it overlaps a labelled person of any visibility
             at IoU >= 0.3; extra boxes on a labelled person therefore count as correct, unlabelled people as false;
           - recall 0 to 50 m at an equal-FP operating point: each model's whole score curve (boxes stored down to
             0.05, cross-tile NMS for the node models) is cut at the lowest threshold whose FP per image does not
             exceed Autoware's at its deployed threshold 0.35 (the FP reached is reported). The threshold is chosen on
             the evaluation frames themselves (M03 test P5 caveat).
             Asymmetries: Autoware keeps its own class-agnostic NMS (0.7) and gets no cross-tile NMS; FP are counted
             over all distances, recall over 0 to 50 m with visibility >= 2;
           - AP over all distances (IoU 0.3 and 0.5) after cross-tile NMS (step 1 rules: a box only overlapping a
             barely visible person is ignored);
           - a breakdown of the false positives at the equal-FP point: partial overlap (IoU 0.1 to 0.3) with a labelled
             person, or no labelled person (IoU < 0.1); and the extra boxes per image on labelled persons.
         px/deg = network width / node FOV, from M03's tilings (nuScenes front camera HFOV 64.6 deg), DERIVED.
Inputs:  M06 data/zoo_cache/{st_yoloxn_dets.csv, run_log.json, y11n_int8_dets.csv, y11n_run_log.json};
         data/baseline_cache/{gt.csv, autoware_dets.csv, run_log.json}; M03 data/emulation_cache/preds.npy (check).
Outputs: M06 results/zoo_summary.csv (with upsampled_tile), zoo_recall_vs_distance.csv, zoo_fp_breakdown.csv (with
         the share of false positives that duplicate a box from another tile), zoo_bootstrap.csv (scene-level 95 %
         intervals of recall and paired differences at the equal-FP point), zoo_checks.json (YOLO11n re-run vs M03's
         cache; equal-FP curve vs direct matching);
         figures/zoo_recall_vs_pxdeg.png, figures/zoo_recall_vs_distance.png. Printed tables.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/zoo/zoo_analyse.py   (CPU, a few minutes)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "baseline"))
from autoware_yolox_nuscenes import CACHE as BASE_CACHE, SCORE_AUTOWARE   # noqa: E402  (step 1; sets M03 paths)
from autoware_yolox_analyse import average_precision                       # noqa: E402  (step 1)
import labels as lab                                                       # noqa: E402  (M02)
from metrics.accuracy import box_iou                                       # noqa: E402  (M01)
from nuscenes_detectors import TILING_NAMES, TILINGS                       # noqa: E402  (M03)
from nuscenes_detectors_analyse import BINS, greedy_hits, nms              # noqa: E402  (M03)
from zoo_nuscenes import CACHE                                             # noqa: E402

RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
FOV = 64.6                                                                  # deg, nuScenes front camera (M03)
TILE_W = {"n1": 1600.0, **{k: v[0] for k, v in TILINGS.items()}}            # image px covered by one node
THRS = (0.25, 0.5)
IOUS = (0.3, 0.5)
AW, ST, YN = "Autoware YOLOX-s+ (central)", "ST YOLOX-nano int8", "YOLO11n int8 (M03 model)"
XYWH = ["x", "y", "w", "h"]


def pxdeg(tiling, size):
    return size / (TILE_W[tiling] / 1600 * FOV)


def load():
    gt = pd.read_csv(os.path.join(BASE_CACHE, "gt.csv"))
    persons = gt[gt.group == 0].reset_index(drop=True)                     # all visibilities
    aw = pd.read_csv(os.path.join(BASE_CACHE, "autoware_dets.csv"))
    aw = aw[aw.cls == lab.PEDESTRIAN]
    zoo = pd.read_csv(os.path.join(CACHE, "st_yoloxn_dets.csv"))
    yn = pd.read_csv(os.path.join(CACHE, "y11n_int8_dets.csv"))
    n_img = int(json.load(open(os.path.join(BASE_CACHE, "run_log.json")))["images"])
    logs = {f: json.load(open(os.path.join(CACHE, f))) for f in ("run_log.json", "y11n_run_log.json")}
    for f, lg in logs.items():
        if lg["images"] != n_img:
            raise SystemExit(f"{f}: cache covers {lg['images']} images, the baseline {n_img}: rerun zoo_nuscenes.py")
    return persons, aw, zoo, yn, logs, n_img


def configs(aw, zoo, yn):
    """(model, size, tiling, detections img, x, y, w, h, score)."""
    out = [(AW, 960, "full", aw[["img"] + XYWH + ["score"]].assign(tile=0))]
    for name, df in ((ST, zoo), (YN, yn)):
        for (size, til), d in df.groupby(["size", "til"]):
            out.append((name, int(size), TILING_NAMES[int(til)], d[["img"] + XYWH + ["score", "tile"]]))
    return out


def border_duplicate_share(persons, d):
    """Share of false positives (best IoU with any labelled person < 0.3) that overlap a box from another tile of the
    same image (intersection / smaller area >= 0.5): duplicates of one object seen by two overlapping tiles."""
    gg = dict(tuple(persons.groupby("img")))
    fp = dup = 0
    for img, p in d.groupby("img"):
        b = p[XYWH].to_numpy()
        g = gg.get(img)
        bad = np.ones(len(p), bool) if g is None else box_iou(b, g[XYWH].to_numpy()).max(axis=1) < 0.3
        if not bad.any():
            continue
        x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
        iw = np.clip(np.minimum(x1[:, None], x1) - np.maximum(x0[:, None], x0), 0, None)
        ih = np.clip(np.minimum(y1[:, None], y1) - np.maximum(y0[:, None], y0), 0, None)
        area = b[:, 2] * b[:, 3]
        iomin = iw * ih / np.maximum(np.minimum(area[:, None], area), 1e-9)
        other_tile = p.tile.to_numpy()[:, None] != p.tile.to_numpy()[None, :]
        has_dup = ((iomin >= 0.5) & other_tile).any(axis=1)
        fp += int(bad.sum()); dup += int((bad & has_dup).sum())
    return dup / fp if fp else None


def scene_bootstrap(persons, hit_sets, pairs, n_boot=2000, seed=0):
    """Scene-level bootstrap (nuScenes mini has 10 scenes) of recall at fixed thresholds, and of paired differences.
    hit_sets: {name: bool per target person}; the thresholds are not re-chosen per resample."""
    from nuscenes_node_emulation import load_tables                       # M03
    import common as cm
    t = load_tables(cm.NUSC_ROOT)
    tgt = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    scene = persons["sample"].map(lambda s: t["sample"][s]["scene_token"]).to_numpy()[tgt]
    scenes = np.unique(scene)
    idx = np.searchsorted(scenes, scene)
    n_s = len(scenes)
    tot = np.bincount(idx, minlength=n_s)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_s, np.full(n_s, 1 / n_s), size=n_boot)          # scene draws, shared by all rows (paired)
    rec = {k: (W @ np.bincount(idx, weights=h.astype(float), minlength=n_s)) / np.maximum(W @ tot, 1)
           for k, h in hit_sets.items()}
    rows = []
    for k, h in hit_sets.items():
        lo, hi = np.percentile(rec[k], [2.5, 97.5])
        rows.append(dict(quantity=f"recall {k}", value=float(h.mean()), ci95_low=float(lo), ci95_high=float(hi)))
    for a, b in pairs:
        dlt = rec[a] - rec[b]
        lo, hi = np.percentile(dlt, [2.5, 97.5])
        rows.append(dict(quantity=f"difference {a} minus {b}", value=float(hit_sets[a].mean() - hit_sets[b].mean()),
                         ci95_low=float(lo), ci95_high=float(hi)))
    return pd.DataFrame(rows), n_s


def hits(persons, d, thr_iou):
    """bool per person row: hit by a pooled detection (greedy, M03)."""
    h = np.zeros(len(persons), bool)
    dg = dict(tuple(d.groupby("img")))
    for img, g in persons.groupby("img"):
        p = dg.get(img)
        if p is not None:
            h[g.index] = greedy_hits(p[XYWH].to_numpy(), np.zeros(len(p)), p.score.to_numpy(),
                                     g[XYWH].to_numpy(), np.zeros(len(g)), thr_iou)
    return h


def cross_tile_nms(d):
    keep = [p.iloc[nms(p[XYWH].to_numpy(), p.score.to_numpy(), np.zeros(len(p)))] for _, p in d.groupby("img")]
    return pd.concat(keep) if keep else d


def det_table(persons, dn):
    """Per detection: score, whether its greedy match (IoU 0.3, M03 order) is a target person (visibility >= 2,
    0 to 50 m), whether it overlaps any labelled person at IoU >= 0.3 (correct), its best IoU with a person, and
    whether the greedy matching assigned it to any person."""
    target = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
    gg = dict(tuple(persons.groupby("img")))
    out = []
    for img, p in dn.groupby("img"):
        p = p.iloc[np.argsort(-p.score.to_numpy())]                      # the same order as M03's greedy_hits
        sc = p.score.to_numpy()
        g = gg.get(img)
        if g is None:
            z = np.zeros(len(p))
            out.append(np.column_stack([sc, z, z, z, z]))
            continue
        iou = box_iou(p[XYWH].to_numpy(), g[XYWH].to_numpy())
        found = np.zeros(len(g), bool)
        tgt_hit, matched = np.zeros(len(p)), np.zeros(len(p))
        for i in range(len(p)):                                          # greedy_hits, recording which det hit
            row = np.where(found, -1, iou[i])
            j = int(row.argmax())
            if row[j] >= 0.3:
                found[j] = True
                matched[i] = 1
                tgt_hit[i] = target[g.index[j]]
        best = iou.max(axis=1)
        out.append(np.column_stack([sc, tgt_hit, best >= 0.3, best, matched]))
    return (np.concatenate(out) if out else np.zeros((0, 5))), int(target.sum())


def curve(persons, dn, n_img):
    """Recall (0 to 50 m, vis >= 2) and FP per image as the score threshold falls, from one greedy pass."""
    t, n_target = det_table(persons, dn)
    t = t[np.argsort(-t[:, 0], kind="stable")]
    return t[:, 0], np.cumsum(t[:, 1]) / n_target, np.cumsum(1 - t[:, 2]) / n_img, t


def at_fp(scores, rec, fp, target):
    """Recall at the lowest score threshold (score >= thr) whose FP per image does not exceed target. Only tie-group
    boundaries are candidates (scores are stored to 3 decimals), so thr reproduces the reported recall and FP exactly.
    Returns (recall, threshold, FP per image reached)."""
    if not len(scores):
        return 0.0, None, 0.0
    boundary = np.append(scores[:-1] > scores[1:], True)                 # last index of each tie group
    ok = np.where(boundary & (fp <= target))[0]
    if not len(ok):
        return 0.0, float(scores[0]), 0.0
    j = int(ok[-1])
    return float(rec[j]), float(scores[j]), float(fp[j])


def precision_fp(persons, d, n_img):
    t, _ = det_table(persons, d)
    return (float(t[:, 2].mean()) if len(t) else None), float((1 - t[:, 2]).sum() / n_img)


def check_y11n_against_m03(yn):
    """The YOLO11n int8 re-run at score >= 0.25 against M03's own cache (det 2 = y11n_int8, persons, tilings 0 to 7):
    detections per (image, tiling) and box coordinates. Returns a dict for results/zoo_checks.json."""
    from nuscenes_detectors import CACHE as M03_CACHE                    # M03 emulation cache, read only
    P = np.load(os.path.join(M03_CACHE, "preds.npy"))
    m3 = pd.DataFrame(P, columns=["img", "det", "til", "tile", "x", "y", "w", "h", "score", "group"])
    m3 = m3[(m3.det == 2) & (m3.group == 0) & (m3.til < len(TILE_W))].copy()
    m3["score"] = m3.score.round(3)                                       # same rounding as the new cache
    m3 = m3[m3.score >= 0.25]
    new = yn[(yn.score >= 0.25) & (yn.til < len(TILE_W))]
    a = new.groupby(["img", "til"]).size()
    b = m3.groupby(["img", "til"]).size()
    b.index = b.index.set_levels([b.index.levels[0].astype(int), b.index.levels[1].astype(int)])
    same_counts = a.sort_index().equals(b.sort_index())
    k = ["img", "til", "tile"]
    m3 = m3.astype({"img": int, "til": int, "tile": int})
    order = k + ["x", "y"]                                                # by position: scores tie at 3 decimals
    na = new.loc[new.round({"x": 2, "y": 2}).sort_values(order).index].reset_index(drop=True)
    mb = m3.loc[m3.round({"x": 2, "y": 2}).sort_values(order).index].reset_index(drop=True)
    max_dx = float(np.abs(na[XYWH].to_numpy() - mb[XYWH].to_numpy()).max()) if same_counts else None
    max_ds = float(np.abs(na.score.to_numpy() - mb.score.to_numpy()).max()) if same_counts else None
    return dict(new_detections_ge_025=int(len(new)), m03_detections=int(len(m3)), same_counts_per_image_and_tiling=bool(same_counts),
                max_abs_box_difference_px=max_dx, max_abs_score_difference=max_ds,
                note="new cache stored to 3 decimals, M03 cache float32 (scores rounded to 3 decimals for the comparison)")


def main():
    persons, aw, zoo, yn, logs, n_img = load()
    y11n_check = check_y11n_against_m03(yn)
    print(f"YOLO11n re-run vs M03 cache (>= 0.25): {y11n_check}")
    vis = (persons.vis >= 2).to_numpy()
    print(f"{int(vis.sum())} labelled pedestrians (visibility >= 2) in {n_img} images")
    rows, summ = [], []
    aw_rec, aw_fp = {}, None
    cfgs = configs(aw, zoo, yn)
    for model, size, til, d in cfgs:
        thrs = (SCORE_AUTOWARE,) if model == AW else THRS
        for thr in thrs:
            dt = d[d.score > thr] if model == AW else d[d.score >= thr]
            r = dict(model=model, size=size, tiling=til, score=thr,
                     pxdeg=round(960 / FOV if til == "full" else pxdeg(til, size), 1))
            for iou in IOUS:
                h = hits(persons, dt, iou)[vis]
                v = persons[vis].assign(hit=h, bin=pd.cut(persons[vis].dist_m, BINS))
                r[f"recall_0_50_iou{iou}"] = v[v.dist_m <= 50].hit.mean()
                for b, vb in v.groupby("bin", observed=False):
                    rows.append(dict(model=model, size=size, tiling=til, score=thr, iou=iou, dist_bin=str(b),
                                     n=len(vb), recall=vb.hit.mean()))
            dn = cross_tile_nms(dt) if til not in ("full", "n1") else dt
            r["precision_vs_labelled"], r["fp_per_image"] = precision_fp(persons, dn, n_img)
            if model == AW:
                aw_rec = {iou: r[f"recall_0_50_iou{iou}"] for iou in IOUS}
                aw_fp = r["fp_per_image"]
            summ.append(r)
    S = pd.DataFrame(summ)
    for iou in IOUS:
        S[f"rel_autoware_iou{iou}"] = S[f"recall_0_50_iou{iou}"] / aw_rec[iou]

    eq, ap_rows, fpb, checks, hit_sets = [], [], [], [], {}
    for model, size, til, d in cfgs:
        dn = cross_tile_nms(d) if til not in ("full", "n1") else d
        ap_rows.append(dict(model=model, size=size, tiling=til,
                            **{f"ap_all_dist_iou{iou}": average_precision(persons.assign(group=0),
                                                                          dn.assign(cls=lab.PEDESTRIAN), 0, iou)
                               for iou in IOUS}))
        sc, rec, fp, t = curve(persons, dn, n_img)
        if model == AW:                                                   # Autoware stays at its deployed rule, > 0.35
            r_eq, thr_eq, fp_eq = aw_rec[0.3], SCORE_AUTOWARE, aw_fp
            sel = t[t[:, 0] > SCORE_AUTOWARE]
        else:
            r_eq, thr_eq, fp_eq = at_fp(sc, rec, fp, aw_fp)
            sel = t[t[:, 0] >= thr_eq] if thr_eq is not None else t[:0]
        if model != AW and size == 256 and til in ("n3_o50", "t116"):     # curve method vs direct matching
            tgt = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
            pts = [(0.25, "0.25")] + ([(thr_eq, "equal-FP threshold")] if thr_eq is not None else [])
            for thr, label in pts:
                k = np.where(sc >= thr)[0]
                r_curve = float(rec[k[-1]]) if len(k) else 0.0
                direct = float(hits(persons, dn[dn.score >= thr], 0.3)[tgt].mean())
                diff = abs(r_curve - direct)
                checks.append(dict(model=model, size=size, tiling=til, score=round(float(thr), 3), which=label,
                                   curve_recall=r_curve, direct_recall=direct, abs_diff=diff))
                assert diff < 0.005, f"curve and direct matching disagree for {model} {til} at {thr}: {diff:.4f}"
        eq.append(dict(model=model, size=size, tiling=til, recall_at_autoware_fp=r_eq, threshold_at_autoware_fp=thr_eq,
                       fp_reached=fp_eq))
        dsel = (dn[dn.score > SCORE_AUTOWARE] if model == AW else
                dn[dn.score >= thr_eq] if thr_eq is not None else dn.iloc[:0])
        tgt_all = ((persons.vis >= 2) & (persons.dist_m <= 50)).to_numpy()
        hit_sets[f"{model}|{size}|{til}"] = hits(persons, dsel, 0.3)[tgt_all]
        if model != AW and size == 256 and til in ("n1", "n3_o50", "t116") or model == AW:
            fp_rows = sel[sel[:, 2] == 0]
            fpb.append(dict(model=model, size=size, tiling=til, threshold=thr_eq,
                            fp_per_image=len(fp_rows) / n_img,
                            fp_share_border_duplicate_of_another_tile=(border_duplicate_share(persons, dsel)
                                                                       if til not in ("full", "n1") else None),
                            fp_share_partial_overlap_iou_0_1_to_0_3=float(((fp_rows[:, 3] >= 0.1)).mean()) if len(fp_rows) else None,
                            fp_share_no_labelled_person_iou_below_0_1=float((fp_rows[:, 3] < 0.1).mean()) if len(fp_rows) else None,
                            extra_boxes_on_labelled_persons_per_image=float(((sel[:, 2] == 1) & (sel[:, 4] == 0)).sum() / n_img)))
    S = S.merge(pd.DataFrame(ap_rows), on=["model", "size", "tiling"], how="left")
    S = S.merge(pd.DataFrame(eq), on=["model", "size", "tiling"], how="left")
    S["rel_autoware_at_equal_fp"] = S.recall_at_autoware_fp / aw_rec[0.3]
    # a node network input larger than the native image pixels its FOV covers means the tile was upsampled
    S["upsampled_tile"] = [til != "full" and size > TILE_W[til] for til, size in zip(S.tiling, S["size"])]
    k = lambda m, s, t: f"{m}|{s}|{t}"                                     # noqa: E731
    pairs = [(k(ST, 256, "t116"), k(ST, 256, "n3_o50")), (k(YN, 256, "t116"), k(YN, 256, "n3_o50")),
             (k(ST, 320, "t116"), k(ST, 320, "n3_o50")), (k(YN, 256, "n3_o50"), k(ST, 256, "n3_o50")),
             (k(ST, 320, "n3_o50"), k(ST, 256, "n3_o50")), (k(AW, 960, "full"), k(YN, 256, "n3_o50"))]
    B, n_scenes = scene_bootstrap(persons, hit_sets, pairs)
    os.makedirs(RES, exist_ok=True)
    B.round(4).to_csv(os.path.join(RES, "zoo_bootstrap.csv"), index=False)
    S.round(4).to_csv(os.path.join(RES, "zoo_summary.csv"), index=False)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(RES, "zoo_recall_vs_distance.csv"), index=False)
    F = pd.DataFrame(fpb)
    F.round(4).to_csv(os.path.join(RES, "zoo_fp_breakdown.csv"), index=False)
    with open(os.path.join(RES, "zoo_checks.json"), "w") as f:
        json.dump(dict(y11n_rerun_vs_m03_cache=y11n_check, curve_vs_direct_matching=checks,
                       note="fixed-score recall in zoo_summary.csv uses pooled boxes before cross-tile NMS (as M03); "
                            "the equal-FP recall uses boxes after cross-tile NMS"), f, indent=1)

    pd.set_option("display.width", 250)
    print(f"\nA. At fixed scores, pedestrians 0 to 50 m, IoU 0.3 (MEASURED). Precision against labelled persons; FP per image "
          "after cross-tile NMS:")
    cols = ["model", "size", "tiling", "pxdeg", "score", "recall_0_50_iou0.3", "precision_vs_labelled", "fp_per_image"]
    print(S[cols].sort_values(["model", "score", "size", "pxdeg"]).round(3).to_string(index=False))
    print(f"\nB. Equal-FP operating point: recall 0 to 50 m (IoU 0.3) at the lowest threshold with FP per image <= "
          f"Autoware's {aw_fp:.2f} (Autoware recall {aw_rec[0.3]:.3f}); threshold chosen on the evaluation frames (P5). "
          "AP over all distances:")
    e = S[(S.score == 0.25) | (S.model == AW)][["model", "size", "tiling", "pxdeg", "recall_at_autoware_fp",
                                                 "rel_autoware_at_equal_fp", "threshold_at_autoware_fp", "fp_reached",
                                                 "ap_all_dist_iou0.3"]]
    print(e.sort_values(["model", "size", "pxdeg"]).round(3).to_string(index=False))
    print("\nC. False positives at the equal-FP point (256 px, three tilings):")
    print(F.round(3).to_string(index=False))
    print(f"\nD. Scene-level bootstrap ({n_scenes} scenes, 2000 draws, thresholds fixed at the equal-FP point), 95 % "
          "intervals of recall 0 to 50 m and of paired differences:")
    print(B[B.quantity.str.startswith("difference")].round(3).to_string(index=False))
    print("\nUpsampled tiles (network input > native pixels covered):",
          S[S.upsampled_tile][["model", "size", "tiling", "pxdeg"]].drop_duplicates().to_string(index=False))
    print(f"\nST forward pass per tile (onnxruntime CPU, laptop, MEASURED): {logs['run_log.json']['ms_per_tile_median']} ms")

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    main_t = ["n1", "n2", "n3_o50", "t116"]
    E = S[S.score == 0.25]
    for model, c, mk in ((ST, "#257de0", "o"), (YN, "#f47230", "s")):
        d = E[(E.model == model) & (E["size"] == 256) & E.tiling.isin(main_t)].sort_values("pxdeg")
        ax.plot(d.pxdeg, d.recall_at_autoware_fp, color=c, marker=mk, ms=4, label=f"{model}, 256 px")
    for size, mk in ((192, "v"), (320, "^")):
        d = E[(E.model == ST) & (E["size"] == size)].sort_values("pxdeg")
        up = d.upsampled_tile.to_numpy()
        ax.plot(d.pxdeg[~up], d.recall_at_autoware_fp[~up], color="#257de0", ls="none", marker=mk, ms=6,
                label=f"{ST}, {size} px")
        if up.any():
            ax.plot(d.pxdeg[up], d.recall_at_autoware_fp[up], ls="none", marker=mk, ms=6, markerfacecolor="white",
                    markeredgecolor="#257de0", label=f"{ST}, {size} px, upsampled tile (no real node)")
    ax.axhline(aw_rec[0.3], color="#191919", lw=1.2, label=f"Autoware YOLOX-s+ 960 px ({aw_rec[0.3]:.2f})")
    ax.set_xlabel("node angular resolution (px/deg)")
    ax.set_ylabel(f"pedestrian recall, 0 to 50 m (IoU 0.3)\nat Autoware's {aw_fp:.2f} false positives per image")
    ax.set_ylim(0, 1); ax.grid(True, color="#d9d9d9", lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    ax.set_title("Pedestrian recall vs node px/deg at equal false positives: models as they are (MEASURED)",
                 fontsize=8.5, loc="left")
    fig.text(0.01, 0.01, "Each node model at the lowest score threshold whose false positives per image (after cross-tile\n"
             "NMS) do not exceed Autoware's; threshold chosen on the evaluation frames. nuScenes mini, visibility >= 2.\n"
             "Source: M06 zoo/zoo_analyse.py", fontsize=5.8, color="#666666")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "zoo_recall_vs_pxdeg.png"), dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    mids = [(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:])]
    for ax, til in zip(axs, ("n1", "t116")):
        for model, thr, c, ls in ((AW, SCORE_AUTOWARE, "#191919", "-"), (ST, 0.25, "#257de0", "-"),
                                  (ST, 0.5, "#257de0", ":"), (YN, 0.25, "#f47230", "-")):
            t_ = "full" if model == AW else til
            d = R[(R.model == model) & (R.tiling == t_) & (R.score == thr) & (R.iou == 0.3) & (R["size"].isin([256, 960]))]
            ax.plot(mids, d.recall.to_numpy(), color=c, ls=ls, marker="o", ms=3.5, label=f"{model}, score {thr}")
        ax.set_title(f"{til} ({pxdeg(til, 256):.1f} px/deg at 256 px)", fontsize=8.5, loc="left")
        ax.set_xlabel("distance to camera (m)"); ax.grid(True, color="#d9d9d9", lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("pedestrian recall (IoU 0.3, visibility >= 2)"); axs[0].set_ylim(0, 1)
    axs[1].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.suptitle("Pedestrian recall vs distance at fixed scores (not equal false positives; see zoo_summary.csv), "
                 "MEASURED, nuScenes mini", fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(FIG, "zoo_recall_vs_distance.png"), dpi=200)
    print(f"written: {RES}/zoo_summary.csv, zoo_recall_vs_distance.csv, zoo_fp_breakdown.csv; {FIG}/zoo_*.png")


if __name__ == "__main__":
    main()
