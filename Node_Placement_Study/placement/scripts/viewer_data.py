#!/usr/bin/env python3
"""
viewer_data.py -- Data file for the interactive 3D viewer (viewer/placement_viewer.html).

Writes viewer/viewer_data.json: the CARLA Prius mesh once (body and window glass, float32 / uint32 as base64,
ego frame), the LiDAR / radar display poses, the requirement points, the required px/deg envelope, and per
proposal: pods (housing centre, axes, size), modules (lens front, yaw, pitch, true-size body and lens barrel),
nodes (pose, crop FOV, px/deg, rate), the check summary, coverage per scenario, per-point met flags and the
px/deg profile. All numbers come from the scripts of this study; nothing is recomputed in the browser except
geometry for display.

    python placement/scripts/viewer_data.py
"""
import base64
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import common as cm                                           # noqa: E402
import placement as P                                         # noqa: E402
import proposals as Q                                         # noqa: E402
import placement_check as K                                   # noqa: E402
from model_3d import LIDAR, RADARS                            # noqa: E402

OUT = os.path.join(pp.HERE, "viewer", "viewer_data.json")

DESCRIPTIONS = {
    "REF_nuscenes": "The nuScenes 6-camera rig (1600x900) moved onto the Prius roof at the same (x, y) and yaw. Scored with the 1280 px detector.",
    "A_nusc_pods": "One pod at each nuScenes camera position. Each pod fills that camera's field of view with 15 deg tele nodes, plus one wide node.",
    "B_body": "Eight pods in the body shell below 1.1 m: bumper centres, bumper corners, under the mirrors.",
    "C_mixed": "Requirement-driven: tele fan behind the windscreen, side tele fans at the front bumper corners, near-field and rear-side nodes under the mirrors, rear fan on the tailgate.",
    "C90_mixed_native_sides": "As C, with native 7.5 deg crops (33.9 px/deg) at the sides and the rear for the 90 % criterion.",
    "Cb_mixed_multicrop": "As C, but one 60 deg module runs several tele crops in turn: fewer modules, nodes at 10 to 15 Hz.",
    "L_AV2_roof_ring": "Argoverse 2 style: one roof-centre housing with a full ring of tele nodes and four wide nodes.",
    "L_WS_nearfield": "WoodScape style: wide nodes at the front, the rear and under both mirrors, plus a forward tele fan (120 deg modules instead of 190 deg fisheyes).",
    "L_TSL_tesla_like": "Tesla style: windscreen cluster (tele, mid, wide), B-pillar side pods, rear-looking fender nodes, rear node.",
    "C320_mixed_320px": "As C with 320 px tele crops (18.7 deg at 17.0 px/deg) at 26.8 Hz (SOURCED 32.26 ms + 5 ms ASSUMED). Pixel thresholds measured at 256 px are reused.",
}
PROFILE_TEXT = {"uniform": "same px/deg in every sector", "front_weighted": "more pixels forward", "side_weighted": "more pixels to the sides",
                "rear_weighted": "more pixels to the rear", "requirement_driven": "px/deg shaped by the requirement envelope (90 %)",
                "nuscenes_like": "px/deg shaped like the nuScenes rig"}

SCEN_LABEL = {   # Euro NCAP 2026 scenario codes (requirements.yaml) and ISO 17387
    "CCRs": "Car ahead, stationary (CCRs)", "CCRm": "Car ahead, slower (CCRm)", "CCRb": "Car ahead, braking (CCRb)",
    "CMRs": "Motorcycle ahead, stationary (CMRs)", "CMRb": "Motorcycle ahead, braking (CMRb)",
    "CPLA": "Pedestrian ahead, walking (CPLA)", "CBLA": "Cyclist ahead (CBLA)",
    "CCFhos": "Oncoming car in own lane (CCFhos)", "CCFhol": "Oncoming car changing lane (CCFhol)",
    "CCFtap": "Left turn, oncoming car (CCFtap)", "CMFtap": "Left turn, oncoming motorcycle (CMFtap)",
    "CCFtap_SfS": "Left turn from stop, oncoming car", "CMFtap_SfS": "Left turn from stop, oncoming motorcycle",
    "CCCscp": "Junction, crossing car (CCCscp)", "CMCscp": "Junction, crossing motorcycle (CMCscp)",
    "CCCscp_SfS": "Junction from stop, crossing car", "CMCscp_SfS": "Junction from stop, crossing motorcycle",
    "CPNA": "Pedestrian crossing from right (CPNA)", "CPFA": "Pedestrian running from left (CPFA)",
    "CPNCO": "Child from behind parked cars (CPNCO)", "CBNA": "Cyclist crossing from right (CBNA)",
    "CBNAO": "Cyclist from behind obstruction (CBNAO)", "CBFA": "Cyclist crossing from left (CBFA)",
    "CPTA": "Pedestrian at a turn (CPTA)", "CBTA": "Cyclist at a turn (CBTA)",
    "CBNAO_SfS": "Cyclist from obstruction, from stop", "CPMRCm": "Reversing, child walking (CPMRCm)",
    "CPMRCs": "Reversing, child standing (CPMRCs)", "CPMFC": "Child ahead of a creeping car (CPMFC)",
    "CBDA": "Cyclist passing an opening door (CBDA)",
    "rear_adjacent_lane": "Rear adjacent lane (ISO 17387)", "blind_spot": "Blind spot (ISO 17387)",
    "near_field": "Person fully seen at 2 m"}


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def r(x, k=4):
    return [round(float(v), k) for v in np.ravel(x)]


def main():
    car = P.Car()
    glass = car.face_mat == P.WINDOW_GLASS
    mesh = dict(vertices=b64(car.mesh.vertices.astype(np.float32)),
                body=b64(car.mesh.faces[~glass].astype(np.uint32)), glass=b64(car.mesh.faces[glass].astype(np.uint32)),
                n_vertices=int(len(car.mesh.vertices)), n_body=int((~glass).sum()), n_glass=int(glass.sum()))
    dims = {k: (float(v) if str(v).replace(".", "", 1).replace("-", "", 1).isdigit() else str(v)) for k, v in car.dims.items()}
    req = pd.read_csv(pp.out("requirement_points.csv"))
    env = pd.read_csv(pp.out("requirement_envelope.csv"))
    models = {}
    for cls, base in (("person", "person"), ("vehicle", "vehicle"), ("motorcycle", "person")):
        models[(cls, False)] = cm.detect_model(base)
        models[(cls, True)] = cm.detect_model(base, node=False)
    props = Q.all_proposals(car)
    import density_profiles as DP
    dprops, _ = DP.density_proposals(car)
    for k, v in dprops.items():
        b, prof = k[1:].split("_", 1)
        DESCRIPTIONS[k] = (f"Density sweep, {b} range nodes on the 7 pod positions of C, 8 sectors of 45 deg: {PROFILE_TEXT[prof]}. "
                           "Near-field wide nodes as in C.")
        props[k] = v
    out = dict(meta=dict(frame="ego frame: x forward, y left, z up, origin rear-axle centre on the ground; metres, degrees",
                         source="placement_study scripts, 18 Nov 2026",
                         ped_h50_px=round(models[("person", False)]["h50"], 2), ped_h90_px=round(models[("person", False)]["h90"], 2),
                         ped_height_m=cm.C("ped_height_m")),
               car=dict(mesh=mesh, dims=dims), lidar=LIDAR, radars=RADARS,
               scenarios=SCEN_LABEL,
               req=dict(x=r(req.x_m, 2), y=r(req.y_m, 2), scenario=req.scenario.tolist(), cls=req.cls.tolist()),
               envelope=[dict(az=float(a), cls=c, h50=float(h5), h90=float(h9)) for a, c, h5, h9 in
                         env[["az_bin", "cls", "px_per_deg_h50", "px_per_deg_h90"]].itertuples(index=False)],
               proposals=[])
    for name, pods in props.items():
        s, cov, nodes_df, pods_df, prof = K.evaluate(name, pods, car, req, models, car.surf)
        so = dict(zip(nodes_df.node, nodes_df.self_occlusion))
        pr = dict(name=name, description=DESCRIPTIONS[name],
                  summary={k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in s.items()
                           if not k.startswith("_") and "|" not in k},
                  coverage=[dict(scenario=c.scenario, cls=c.cls, points=int(c.points), h50=round(float(c.met_h50), 3),
                                 h90=round(float(c.met_h90), 3), two=round(float(c.seen_2plus), 3)) for c in cov.itertuples()],
                  met50=b64(np.packbits(s["_met50"].astype(np.uint8))), met90=b64(np.packbits(s["_met90"].astype(np.uint8))),
                  profile=r(prof.px_per_deg, 2), pods=[])
        for pod, prow in zip(pods, pods_df.itertuples()):
            pr["pods"].append(dict(
                name=pod.name, zone=pod.zone, zone_desc=P.ZONES[pod.zone]["desc"], inside=bool(pod.inside),
                centre=r(pod.box_centre), axes=r(pod.box_axes), size=r(pod.box_size),
                beyond_mirror_mm=round(float(prow.beyond_mirror_width_mm), 1), above_roof_mm=round(float(prow.above_roof_mm), 1),
                modules=[dict(id=mid, part=t.module, tier=t.key, front=r(c), yaw=round(float(y), 2), pitch=round(float(pt), 2),
                              **{k: round(v, 4) for k, v in P.module_dims(t).items()}) for mid, t, c, y, pt in pod.modules],
                nodes=[dict(name=n.name, module=n.module_id, tier=n.tier.key, mode=n.tier.mode, pos=r(n.pos), yaw=round(n.yaw, 2),
                            pitch=round(float(n.pitch), 2), hfov=round(n.tier.hfov, 2), vfov=round(n.tier.vfov, 2),
                            pxdeg=round(n.tier.mean_px_per_deg, 2), fps=round(n.fps, 1), self_occl=round(float(so[n.name]), 3))
                       for n in pod.nodes]))
        out["proposals"].append(pr)
        print(name, "ok")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(OUT, f"{os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
