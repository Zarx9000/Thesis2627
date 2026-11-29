#!/usr/bin/env python3
"""
placement_check.py -- Geometric validation of every proposal on the CARLA Prius mesh (Phase 3). CPU only.

Per proposal (proposals.py):
  housing     surface triangles of the car inside each pod housing (must be 0 for an outside pod; for a pod
              behind the windscreen any intersection with glass or roof liner is reported), housing centre
              inside the body (outside pods), protrusion beyond the body outline (width without / with mirrors,
              height above the roof)
  self_occl   share of each node's image that sees the own car (ray grid 21 x 21 over the crop; window glass
              transparent), worst node per pod
  seams       overlap angle between neighbouring nodes of one tier in a pod vs the angular width of a 0.6 m wide
              target (ASSUMED) at the tier's full-body distance
  coverage    requirement points (results/requirement_points.csv): a point counts as met when a node has it in
              its horizontal FOV, at least 40 % of the target height inside the vertical FOV (parent-study rule),
              a clear line of sight past the own car (window glass transparent) and pixels on target >= h50 or h90
              (MEASURED node curve; conventional cameras: the 1280 px curve). Near-field and blind-spot points need
              coverage only (near field: the whole standing person inside the VFOV).
  profile     max px/deg over the nodes that see a far point (100 m) per azimuth from the body centre
  bom         pods, nodes, physical modules, 256 px inferences per second

Pixels on target = f * visible height / range with f the centre focal length in px of the crop (full mode:
mean px/deg from the stated HFOV, which includes the barrel distortion).

Outputs: results/check_summary.csv, results/check_coverage.csv, results/check_nodes.csv, results/check_pods.csv,
results/check_profiles.csv.
    python placement/scripts/placement_check.py [--only NAME]
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import common as cm                                           # noqa: E402
import placement as P                                         # noqa: E402
import proposals as Q                                         # noqa: E402

TARGET_WIDTH_M = 0.6      # ASSUMED width of a pedestrian / rider silhouette for the seam rule
MIN_IN_VFOV = 0.4         # parent-study rule: at least 40 % of the target height inside the vertical FOV
HEIGHTS = {"person": 1.75, "vehicle": 1.75, "motorcycle": 1.4}   # MEASURED priors / ASSUMED (motorcycle), as requirements.yaml


def node_axes(n):
    y, p = math.radians(n.yaw), math.radians(n.pitch)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    left = np.array([-math.sin(y), math.cos(y), 0.0])
    up = np.cross(fwd, left)
    return fwd, left, up


def f_px(n):
    t = n.tier
    return (t.net_w / math.radians(t.hfov)) if t.mode == "full" else t.f_net


def housing_checks(car, pods, surf_pts):
    rows = []
    hw = float(car.dims["width_body_z0.5_0.8_m"]) / 2
    hw_m = float(car.dims["width_with_mirrors_m"]) / 2
    roof = float(car.dims["roof_height_m"])
    for pod in pods:
        A = pod.box_axes
        loc = (surf_pts - pod.box_centre) @ A.T
        inside = np.all(np.abs(loc) <= pod.box_size / 2 - 0.001, axis=1)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * pod.box_size / 2
        cw = pod.box_centre + corners @ A
        centre_in = False
        if not pod.inside:
            dirs = np.vstack([np.eye(3), -np.eye(3)])
            d, _ = car.first_hit(np.repeat(pod.box_centre[None], 6, 0), dirs)
            centre_in = int(np.sum(~np.isnan(d))) >= 6
        rows.append(dict(pod=pod.name, zone=pod.zone, inside_glass=pod.inside, anchor_material=pod.material, nodes=len(pod.nodes),
                         modules=len(pod.modules), size_w_mm=pod.box_size[1] * 1000, size_h_mm=pod.box_size[2] * 1000,
                         size_d_mm=pod.box_size[0] * 1000, x=pod.box_centre[0], y=pod.box_centre[1], z=pod.box_centre[2],
                         surface_pts_inside_housing=int(inside.sum()), housing_centre_inside_body=centre_in,
                         extra_standoff_mm=pod.standoff_extra_m * 1000,
                         beyond_body_width_mm=max(0.0, (np.abs(cw[:, 1]).max() - hw) * 1000),
                         beyond_mirror_width_mm=max(0.0, (np.abs(cw[:, 1]).max() - hw_m) * 1000),
                         above_roof_mm=max(0.0, (cw[:, 2].max() - roof) * 1000)))
    return rows


def self_occlusion(car, n, k=21):
    fwd, left, up = node_axes(n)
    a = np.radians(np.linspace(-n.tier.hfov / 2, n.tier.hfov / 2, k))
    b = np.radians(np.linspace(-n.tier.vfov / 2, n.tier.vfov / 2, k))
    A, B = np.meshgrid(a, b)
    d = (fwd[None] + np.tan(A).ravel()[:, None] * left[None] + np.tan(B).ravel()[:, None] * up[None])
    o = n.pos + 0.005 * fwd
    dist, _ = car.first_hit(np.repeat(o[None], len(d), 0), d, skip_glass=True, max_dist=15.0)
    return float(np.mean(~np.isnan(dist)))


def visibility(car, n, pts, H):
    """For each target point (N, 2) with height H (N,): in FOV, share of height in VFOV, visible height, range."""
    fwd, left, up = node_axes(n)
    N = len(pts)
    base = np.column_stack([pts, np.zeros(N)])
    rel = base - n.pos
    rng = np.hypot(rel[:, 0], rel[:, 1])
    az = (np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) - n.yaw + 180) % 360 - 180
    in_h = np.abs(az) <= n.tier.hfov / 2
    el_lo = np.degrees(np.arctan2(-n.pos[2], rng))
    el_hi = np.degrees(np.arctan2(H - n.pos[2], rng))
    lo_lim, hi_lim = n.pitch - n.tier.vfov / 2, n.pitch + n.tier.vfov / 2
    e0, e1 = np.maximum(el_lo, lo_lim), np.minimum(el_hi, hi_lim)
    # height of the in-frame part of the target (flat-ground vertical segment)
    z0 = n.pos[2] + rng * np.tan(np.radians(e0))
    z1 = n.pos[2] + rng * np.tan(np.radians(e1))
    vis_h = np.clip(z1 - z0, 0, None)
    share = vis_h / H
    full = (el_lo >= lo_lim) & (el_hi <= hi_lim)
    cand = in_h & (share >= MIN_IN_VFOV)
    clear = np.zeros(N, bool)
    if cand.any():
        idx = np.where(cand)[0]
        ok = np.zeros(len(idx), bool)
        for zf in (0.5, 0.9):                                  # line of sight to mid and upper part of the target
            tgt = np.column_stack([pts[idx], np.clip(z0[idx] + zf * (z1[idx] - z0[idx]), 0.05, None)])
            dirs = tgt - n.pos
            dist, _ = car.first_hit(np.repeat(n.pos[None], len(idx), 0), dirs, skip_glass=True,
                                    max_dist=None or np.inf)
            ok |= np.isnan(dist) | (dist > np.linalg.norm(dirs, axis=1) - 0.05)
        clear[idx] = ok
    # whole person (near field): clear line of sight to the feet and to the head as well
    fullc = full & in_h
    if fullc.any():
        idx = np.where(fullc)[0]
        ok = np.ones(len(idx), bool)
        for zt in (0.05, None):
            tz = np.full(len(idx), 0.05) if zt is not None else H[idx] - 0.05
            dirs = np.column_stack([pts[idx], tz]) - n.pos
            dist, _ = car.first_hit(np.repeat(n.pos[None], len(idx), 0), dirs, skip_glass=True)
            ok &= np.isnan(dist) | (dist > np.linalg.norm(dirs, axis=1) - 0.05)
        fullc[idx] = ok
    px = f_px(n) * vis_h / np.maximum(np.hypot(rng, 0), 0.1)
    return cand & clear, fullc, px


def evaluate(name, pods, car, req, models, surf_pts):
    nodes = [n for p in pods for n in p.nodes]
    pts = req[["x_m", "y_m"]].to_numpy()
    H = (req.height_m if "height_m" in req else req.cls.map(HEIGHTS)).to_numpy()   # per-target height (requirements.yaml)
    seen = np.zeros((len(nodes), len(req)), bool)
    full = np.zeros_like(seen)
    px = np.zeros(seen.shape)
    for i, n in enumerate(nodes):
        seen[i], full[i], px[i] = visibility(car, n, pts, H)
    need50 = np.zeros(seen.shape)
    need90 = np.zeros(seen.shape)
    for i, n in enumerate(nodes):
        conv = n.tier.mode == "conv1280"
        for cls in req.cls.unique():
            m = models[(cls, conv)]
            sel = (req.cls == cls).to_numpy()
            need50[i, sel], need90[i, sel] = m["h50"], m["h90"]
    met50 = (seen & (px >= need50)).any(0)
    met90 = (seen & (px >= need90)).any(0)
    two = seen.sum(0) >= 2
    cover_only = req.scenario.isin(["near_field", "blind_spot"]).to_numpy()
    nf = (req.scenario == "near_field").to_numpy()
    met50 = np.where(cover_only, seen.any(0), met50)
    met90 = np.where(cover_only, seen.any(0), met90)
    met50[nf] = full[:, nf].any(0)
    met90[nf] = met50[nf]
    cov = req.assign(met_h50=met50, met_h90=met90, seen_by_2plus=two).groupby(["scenario", "cls"]).agg(
        points=("x_m", "size"), met_h50=("met_h50", "mean"), met_h90=("met_h90", "mean"), seen_2plus=("seen_by_2plus", "mean")).reset_index()
    cov.insert(0, "proposal", name)

    node_rows = []
    for p in pods:
        same = {}
        for n in p.nodes:
            same.setdefault(n.tier.key, []).append(n)
        for n in p.nodes:
            node_rows.append(dict(proposal=name, pod=p.name, node=n.name, module_id=n.module_id, tier=n.tier.key, module=n.tier.module,
                                  mode=n.tier.mode, x=n.pos[0], y=n.pos[1], z=n.pos[2], yaw=n.yaw, pitch=n.pitch, hfov=n.tier.hfov,
                                  vfov=n.tier.vfov, px_per_deg=n.tier.mean_px_per_deg, fps=n.fps, self_occlusion=self_occlusion(car, n)))
        for key, ns in same.items():
            ys = sorted(n.yaw for n in ns)
            if len(ys) < 2:
                continue
            t = ns[0].tier
            fb = 1.75 / (2 * math.tan(math.radians(t.vfov) / 2))
            need = math.degrees(2 * math.atan(TARGET_WIDTH_M / 2 / fb))
            for a, b in zip(ys[:-1], ys[1:]):
                node_rows[-1].setdefault("seam_checks", [])
            ov = min(t.hfov - (b - a) for a, b in zip(ys[:-1], ys[1:]))
            for r in node_rows:
                if r["pod"] == p.name and r["tier"] == key:
                    r["seam_overlap_deg"], r["seam_need_deg"] = ov, need
    for r in node_rows:
        r.pop("seam_checks", None)
    nodes_df = pd.DataFrame(node_rows)
    pods_df = pd.DataFrame(housing_checks(car, pods, surf_pts)).assign(proposal=name)
    pods_df = pods_df.merge(nodes_df.groupby("pod").self_occlusion.max().rename("worst_node_self_occlusion"), left_on="pod", right_index=True)

    # px/deg profile from the body centre (far point at 100 m, no occlusion check: optics only)
    xc = (float(car.dims["x_front_bumper_ego_m"]) + float(car.dims["x_rear_bumper_ego_m"])) / 2
    az = np.arange(-180, 180, 1.0)
    prof = np.zeros_like(az)
    for n in nodes:
        far = np.column_stack([xc + 100 * np.cos(np.radians(az)), 100 * np.sin(np.radians(az))]) - n.pos[:2]
        a = (np.degrees(np.arctan2(far[:, 1], far[:, 0])) - n.yaw + 180) % 360 - 180
        prof = np.where(np.abs(a) <= n.tier.hfov / 2, np.maximum(prof, n.tier.mean_px_per_deg), prof)
    prof_df = pd.DataFrame(dict(proposal=name, azimuth_deg=az, px_per_deg=prof))

    infer = sum(n.fps for n in nodes if n.tier.mode != "conv1280")
    summ = dict(proposal=name, pods=len(pods), nodes=len(nodes), modules=int(nodes_df.module_id.nunique()),
                inferences_per_s=infer, min_node_fps=min(n.fps for n in nodes),
                housing_conflicts=int((pods_df.surface_pts_inside_housing > 0).sum() + pods_df.housing_centre_inside_body.sum()),
                max_beyond_mirror_width_mm=pods_df.beyond_mirror_width_mm.max(), max_above_roof_mm=pods_df.above_roof_mm.max(),
                worst_self_occlusion=nodes_df.self_occlusion.max(),
                azimuth_covered=float(np.mean(prof > 0)))
    summ["_met50"], summ["_met90"], summ["_seen2"] = met50, met90, two
    for (scen, cls), g in cov.groupby(["scenario", "cls"]):
        summ[f"{scen}|{cls}|h50"] = float(g.met_h50.iloc[0])
        summ[f"{scen}|{cls}|h90"] = float(g.met_h90.iloc[0])
    return summ, cov, nodes_df, pods_df, prof_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    car = P.Car()
    req = pd.read_csv(pp.out("requirement_points.csv"))
    models = {}
    for cls, base in (("person", "person"), ("vehicle", "vehicle"), ("motorcycle", "person")):
        models[(cls, False)] = cm.detect_model(base)
        models[(cls, True)] = cm.detect_model(base, node=False)
    surf_pts = car.surf
    props = Q.all_proposals(car)
    S, C, N, PD, PR = [], [], [], [], []
    for name, pods in props.items():
        if args.only and name != args.only:
            continue
        s, c, n, pdf, prf = evaluate(name, pods, car, req, models, surf_pts)
        S.append(s); C.append(c); N.append(n); PD.append(pdf); PR.append(prf)
        print(f"{name}: {s['nodes']} nodes / {s['modules']} modules / {s['pods']} pods, housing conflicts {s['housing_conflicts']}, "
              f"worst self-occlusion {s['worst_self_occlusion']:.2f}")
    S = pd.DataFrame([{k: v for k, v in s.items() if not k.startswith("_")} for s in S])
    S.round(3).to_csv(pp.out("check_summary.csv"), index=False)
    pd.concat(C).round(3).to_csv(pp.out("check_coverage.csv"), index=False)
    pd.concat(N).round(3).to_csv(pp.out("check_nodes.csv"), index=False)
    pd.concat(PD).round(4).to_csv(pp.out("check_pods.csv"), index=False)
    pd.concat(PR).to_csv(pp.out("check_profiles.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = [c for c in S.columns if "|" in c]
    print(S[["proposal", "pods", "nodes", "modules", "inferences_per_s"] + cols].round(2).T.to_string())


if __name__ == "__main__":
    main()
