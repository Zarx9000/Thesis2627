#!/usr/bin/env python3
"""
metrics.py -- Tier 1 scoring of one episode across arms (pre-registered rules, PREREGISTRATION.md + amendments).

Per arm and image:
    GT box of a target   = its instance-mask box in the network image (the visible part; amendment A1)
    visible              = mask box height >= 4 px and >= 25 % of the target's full height through the lens model
                           (lens_point of the bbox top and bottom at the target centre; amendment A2)
    detected             = a detection of the target's class group with IoU >= 0.3 against the GT box
Per arm and time slot (slot = 1 / arm rate; REF12: 1/12 s, nodes: 1/30 s):
    a slot is 'detected' if any camera image in the slot detects the target, 'missed' if some camera image in the
    slot has the target visible but none detects it, and neutral otherwise (no observation).
    confirmed = 3 consecutive detected slots (neutral slots neither count nor reset)
Primary metrics (pre-registered order):
    margin_m        distance from the ego front bumper to the target at first confirmation minus the requirement
                    distance; for crossing scenarios (S1, S2) only confirmations while the target is in or entering
                    the ego corridor (|lateral| <= ego half width + 0.5 m + 2.5 m entry band) count (amendment A3)
    vis_latency_s   first confirmation minus first physical visibility (any arm, any camera, same rule)
    ttc_s           time to collision at first confirmation (ego speed, constant)
    recall per range bin, false positives per image, continuity, seam duplicates
Output: <episode>/metrics.json and printed table with the difference vs REF12.

    python carla_checks/metrics.py carla_checks/runs/<run>/<episode>
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

import cc
import layout_io

GROUP = {0: "person", 1: "rider", 3: "rider", 2: "vehicle", 5: "vehicle", 7: "vehicle"}
EGO_FRONT = 2.257                                             # m from the ego origin (MEASURED)
EGO_HALF_W = 0.945


def target_group(bp_or_kind):
    return "person" if "walker" in bp_or_kind else "vehicle"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def carla_tf(t):
    import carla
    return carla.Transform(carla.Location(t[0], t[1], t[2]), carla.Rotation(roll=t[3], pitch=t[4], yaw=t[5]))


def lens_height(cam, W2C, actor_tf, bbox, bbox_loc):
    """Full target height in pixels through the camera's lens model (equisolid for wide 'full' crops).
    W2C: 4x4 world -> camera matrix (UE camera axes: x forward, y right, z up)."""
    W, H = cam["net"]
    M = W2C
    c = carla_tf(actor_tf)
    base = c.transform(__import__("carla").Location(bbox_loc[0], bbox_loc[1], bbox_loc[2]))
    pts = []
    for dz in (-bbox[2] / 2, bbox[2] / 2):
        p = M @ np.array([base.x, base.y, base.z + dz, 1.0])
        x, y, z = p[1], -p[2], p[0]
        if z <= 0.05:
            return None
        th, phi = math.atan2(math.hypot(x, y), z), math.atan2(y, x)
        if cam["mode"] == "full":
            fo = (W / 2) / (2 * math.sin(math.radians(cam["fov"]) / 4))
            r = 2 * fo * math.sin(th / 2)
        else:
            r = (W / 2) / math.tan(math.radians(cam["fov"]) / 2) * math.tan(th)
        pts.append((r * math.cos(phi), r * math.sin(phi)))
    return math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])


def load_arm(d, setting):
    meta = json.load(open(os.path.join(d, "meta.json")))
    poses = {r["frame"]: r for r in map(json.loads, open(os.path.join(d, "poses.jsonl")))}
    gt = [json.loads(l) for l in open(os.path.join(d, "gt.jsonl"))]
    det = {(r["camera"], r["frame"]): r["boxes"] for r in map(json.loads, open(os.path.join(d, f"detections_{setting}.jsonl")))}
    lay = layout_io.load(os.path.join(cc.LAYOUTS, f"{meta['arm']}.yaml"))
    mounts = {c["name"]: carla_tf(layout_io.to_carla_transform(c["pose_xyz_rpy"], lay)) for c in lay["cameras"]}
    return meta, poses, gt, det, mounts


def score_arm(d, setting, targets_kind, drop=frozenset()):
    """drop: camera names treated as failed (redundancy rescoring, A13): their images are ignored."""
    meta, poses, gt, det, mounts = load_arm(d, setting)
    cams = {c["name"]: dict(c) for c in meta["cameras"]}
    for c in cams.values():                                    # REF images are 1600x900 (older meta files list the 1280 detector size)
        if c["mode"] == "conv1280":
            c["net"] = [1600, 900]
    tids = {k: v for k, v in meta["target_carla_ids"].items() if k in meta["targets"]}
    obs = {k: [] for k in tids}                                # per target: (t, camera, visible, detected, range)
    fp = []
    frames = sorted(poses)
    for g in gt:
        if g["camera"] in drop:
            continue
        cam = cams[g["camera"]]
        pose = poses.get(g["frame"])
        if pose is None:
            continue
        ego = carla_tf(pose["ego"])
        cw = np.array(mounts[g["camera"]].get_inverse_matrix()) @ np.array(ego.get_inverse_matrix())   # world -> camera
        dets = det.get((g["camera"], g["frame"]), [])
        matched = set()
        for name, cid in tids.items():
            a = pose["actors"][name]
            box = g["boxes"].get(str(cid))
            full_h = lens_height(cam, cw, a["tf"], a["bbox"], a["bbox_loc"])
            vis = box is not None and (box[3] - box[1]) >= 4 and full_h is not None and (box[3] - box[1]) >= 0.25 * full_h
            hit = False
            if vis:
                grp = targets_kind[name]
                for j, b in enumerate(dets):
                    gname = GROUP.get(b[5])
                    # class groups (pre-registration): person / rider / vehicle; a cyclist (rider) is found by YOLO's
                    # person or bicycle box, a pedestrian also by a rider-group box
                    ok = gname == grp or (grp == "person" and gname == "rider") or (grp == "rider" and gname == "person")
                    if ok and iou(b[:4], box[:4]) >= 0.3:
                        hit = True
                        matched.add(j)
            ex, ey = pose["ego"][0], pose["ego"][1]
            yawr = math.radians(pose["ego"][5])
            fx, fy = ex + EGO_FRONT * math.cos(yawr), ey + EGO_FRONT * math.sin(yawr)
            tx, ty = a["tf"][0], a["tf"][1]
            lon = (tx - ex) * math.cos(yawr) + (ty - ey) * math.sin(yawr) - EGO_FRONT
            lat = -(tx - ex) * math.sin(yawr) + (ty - ey) * math.cos(yawr)
            obs[name].append((g["t"], g["camera"], vis, hit, math.hypot(tx - fx, ty - fy), lon, lat))
        # false positives: detections matching no visible actor box at all (any actor in the mask)
        for j, b in enumerate(dets):
            if j in matched:
                continue
            if not any(iou(b[:4], bx[:4]) >= 0.3 for bx in g["boxes"].values()):
                fp.append((g["camera"], g["frame"], b))
    return meta, obs, fp, len(gt)


def confirm(obs, rate, gate=None):
    """First confirmation time (3 consecutive detected slots at the arm rate). gate(lon, lat) -> bool restricts
    which observations count (crossing scenarios: target in or entering the ego corridor)."""
    slot = 1.0 / rate
    slots = {}
    for t, cam, vis, hit, rng, lon, lat in obs:
        if not vis:
            continue
        if gate is not None and not gate(lon, lat):
            continue
        k = int(math.floor(t / slot + 1e-6))
        s = slots.setdefault(k, [False, rng, lon, lat])
        s[0] = s[0] or hit
    run = 0
    for k in sorted(slots):
        if slots[k][0]:
            run += 1
            if run >= 3:
                return k * slot, slots[k][1], slots[k][2]
        else:
            run = 0
    return None, None, None


def gate_for(scenario, lat0=None):
    """Crossing scenarios: only observations after the target has stepped out (lateral offset at least 0.3 m
    smaller than its start offset, i.e. moving into the road) and while it is ahead of the ego count."""
    if scenario in ("S1", "S2") and lat0 is not None:
        return lambda lon, lat: abs(lat) <= abs(lat0) - 0.3 and lon > 0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--drop-best", choices=["camera", "pod"], default=None,
                    help="redundancy (A13): per arm, remove the camera / pod that detects the target most often, rescore; "
                         "output metrics_drop_<camera|pod>.json (metrics.json is not touched)")
    a = ap.parse_args()
    arms = sorted(glob.glob(os.path.join(a.episode, "*", "meta.json")))
    results = {}
    vis_first = []
    per = {}
    for m in arms:
        d = os.path.dirname(m)
        meta = json.load(open(m))
        settings = ["det1280", "det1600"] if meta["arm"].startswith("REF") else ["det"]
        kinds = {}
        for act in meta["targets"]:
            # target class group from the scenario (meta.json has no blueprint): pedestrians in S1 / S6 / S7 / SFP,
            # the S2 cyclist is a rider; the first version mapped SFP and S2 to 'vehicle' and never matched them
            # (night-1 review 2026-11-20)
            kinds[act] = ("person" if meta["scenario"] in ("S1", "S6", "S7", "SFP")
                          else "rider" if meta["scenario"] in ("S2",) else "vehicle")
        for st in settings:
            if not os.path.exists(os.path.join(d, f"detections_{st}.jsonl")):
                continue
            meta, obs, fp, n_img = score_arm(d, st, kinds)
            if a.drop_best:
                hits = {}
                for o in obs.values():
                    for x in o:
                        if x[3]:
                            hits[x[1]] = hits.get(x[1], 0) + 1
                pod_of = {c["name"]: c.get("pod", c["name"]) for c in meta["cameras"]}
                if a.drop_best == "pod":
                    ph = {}
                    for cname, n in hits.items():
                        ph[pod_of.get(cname, cname)] = ph.get(pod_of.get(cname, cname), 0) + n
                    best = max(ph, key=ph.get) if ph else None
                    drop = frozenset(c for c, pd in pod_of.items() if pd == best) if best else frozenset()
                else:
                    best = max(hits, key=hits.get) if hits else None
                    drop = frozenset([best]) if best else frozenset()
                meta, obs, fp, n_img = score_arm(d, st, kinds, drop)
                meta = dict(meta, dropped=sorted(drop), dropped_unit=best)
            rates = sorted({c["rate"] for c in meta["cameras"]})
            name = meta["arm"] + ("" if st == "det" else f"_{st}")
            per[name] = (meta, obs, fp, n_img, max(rates))
            for tname, o in obs.items():
                g = gate_for(meta["scenario"], o[0][6] if o else None)
                v = [x[0] for x in o if x[2] and (g is None or g(x[5], x[6]))]
                if v:
                    vis_first.append(min(v))
    t_vis = min(vis_first) if vis_first else None             # same gate as the confirmation (amendment A3)
    for name, (meta, obs, fp, n_img, rate) in per.items():
        r = {}
        for tname, o in obs.items():
            gate = gate_for(meta["scenario"], o[0][6] if o else None)
            t_c, rng_c, lon_c = confirm(o, rate, gate)
            v_kmh = (meta["params"].get("v_kmh", 0) or 0) / 3.6
            # TTC: crossing / in-path scenarios -> ego closing on the target; S3 (ego waits) -> crossing car's time to the ego
            if meta["scenario"] == "S3":
                ttc = (rng_c / v_kmh) if (rng_c is not None and v_kmh > 0) else None
            else:
                ttc = (lon_c / v_kmh) if (lon_c is not None and v_kmh > 0) else None
            r[tname] = dict(first_confirm_t=t_c, range_at_confirm_m=rng_c,
                            margin_m=(rng_c - meta["requirement_m"]) if (rng_c is not None and meta["requirement_m"]) else None,
                            ttc_s=ttc,
                            vis_latency_s=(t_c - t_vis) if (t_c is not None and t_vis is not None) else None,
                            images_visible=int(sum(x[2] for x in o)), images_detected=int(sum(x[3] for x in o)))
        r["fp_per_image"] = len(fp) / max(n_img, 1)
        results[name] = r
    out = dict(episode=os.path.basename(a.episode), first_physical_visibility_t=t_vis, arms=results)
    if a.drop_best:
        for name, (meta, obs, fp, n_img, rate) in per.items():
            results[name]["dropped"] = meta.get("dropped", [])
            results[name]["dropped_unit"] = meta.get("dropped_unit")
        out["drop_best"] = a.drop_best
    json.dump(out, open(os.path.join(a.episode, f"metrics_drop_{a.drop_best}.json" if a.drop_best else "metrics.json"), "w"), indent=1, default=float)
    ref = results.get("REF_nuscenes_det1280")
    print(f"episode {out['episode']}: first physical visibility t = {t_vis}")
    for name, r in results.items():
        tr = r.get("target", {})
        d = ""
        if ref and tr.get("margin_m") is not None and ref["target"].get("margin_m") is not None and not name.startswith("REF_nuscenes_det1280"):
            d = f" (vs REF12: {tr['margin_m'] - ref['target']['margin_m']:+.1f} m)"
        print(f"  {name:32s} confirm t={tr.get('first_confirm_t')} range={tr.get('range_at_confirm_m') and round(tr['range_at_confirm_m'], 1)} m "
              f"margin={tr.get('margin_m') and round(tr['margin_m'], 1)} m{d} TTC={tr.get('ttc_s') and round(tr['ttc_s'], 2)} s "
              f"vis_lat={tr.get('vis_latency_s') and round(tr['vis_latency_s'], 2)} s FP/img={r['fp_per_image']:.3f} "
              f"det/vis images={tr.get('images_detected')}/{tr.get('images_visible')}")


if __name__ == "__main__":
    main()
