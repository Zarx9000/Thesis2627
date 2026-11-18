"""
proposals.py -- The layout proposals of the placement study, built on the real Prius body (placement.py).

All node optics come from the automotive catalogue (AR0233AT modules, Leopard GW5400 060H / 120H):
    tele      060H, 2x2 binning + 256 crop: 15.0 deg, 17.0 px/deg      (DERIVED, catalogue_modes.csv)
    tele2     060H, native 256 crop:          7.5 deg, 33.9 px/deg
    mid       060H, centre square:           31.1 deg,  8.0 px/deg
    wide_sq   120H, centre square:           58.1 deg,  4.0 px/deg
    wide_full 120H, whole image (256x144):  120.3 x 65.3 deg, 2.1 px/deg mean (2.3 centre)

Seam overlap between neighbouring nodes of one fan: 20 % of the node HFOV (MEASURED in the parent study:
relative recall of seam-crossing objects 1.02 at 20 % vs 0.84 at 0 %; results/emulation/fusion_penalty.csv).

Proposals (each returns a list of pods; at most 8 pods by the user's Autoware constraint):
    REF       nuScenes 6-camera rig transferred to the Prius roof (conventional cameras, not nodes)
    A         nuScenes-position pods: one pod per nuScenes camera position, tele fan over that camera's FOV + 1 wide
    B         body-shell pods (z < 1.1 m): bumpers, bumper corners, mirrors
    C         mixed, requirement-driven: windscreen tele pod, front-corner side pods, mirror pods (near field + a
              rearward mid node for the rear-side diagonal, Tesla fender role), front bumper wide node (the bonnet hides the
              ground 2 m ahead from the windscreen), tailgate pod
    C90       as C, with native crops (tele2) where the 90 % criterion needs more than 17 px/deg (sides, rear)
    Cb        as C, variant (b): one 60 deg module runs all tele crops of a fan in turn (fewer modules, lower rate)
    C320      as C with 320 px tele crops (18.7 deg each at the same 17.0 px/deg) at the 320 px rate (26.8 Hz DERIVED)
    L_AV2     Argoverse 2 style: one roof-centre pod with a full tele ring + wide nodes
    L_WS      WoodScape style: near-field wide nodes at front, rear and both mirrors + forward tele fan
    L_TSL     Tesla style: windscreen cluster (tele / mid / wide), B-pillar and fender side pods, rear pod
Near-field wide nodes (pitch None) get the pitch that centres a standing person 2 m away (placement.nearfield_pitch);
the windscreen wide node keeps -15 deg (looks at the road ahead over the bonnet), roof wide nodes keep their stated pitch.
Transfer rule for nuScenes poses (REF and A): same (x, y) in the ego frame and the same yaw; z = roof surface
under that point + housing (the Zoe and the Prius have different roofs; documented in the report).
"""
import math

import numpy as np

import placement as P

OVERLAP = 0.20
NUSC = [("CAM_FRONT", 1.70, 0.02, 0.0, 64.6), ("CAM_FRONT_LEFT", 1.52, 0.49, 55.0, 64.6), ("CAM_FRONT_RIGHT", 1.55, -0.49, -55.0, 64.6),
        ("CAM_BACK_LEFT", 1.04, 0.48, 110.0, 64.6), ("CAM_BACK_RIGHT", 1.01, -0.48, -110.0, 64.6), ("CAM_BACK", 0.03, 0.00, 180.0, 89.3)]


def _roof_zone(name, x, y):
    P.ZONES[name] = dict(origin=(x, y, 3.0), dir=(0, 0, -1), desc=f"roof at the nuScenes {name} (x, y)")
    return name


def nuscenes_ref(car):
    """The conventional rig as pods with one 'conv' node each (1600x900 cameras, evaluated at 1280 px)."""
    pods = []
    for cam, x, y, yaw, hf in NUSC:
        z = _roof_zone("nusc_" + cam, x, y)
        t = P.conv_tier(hf)
        pods.append(P.build_pod(car, cam, z, yaw, [(t, 0.0, 0.0)]))
    return pods


def prop_A(car, T):
    pods = []
    for cam, x, y, yaw, hf in NUSC:
        z = _roof_zone("nusc_" + cam, x, y)
        specs = P.fan(T["tele"], 0.0, hf, OVERLAP) + [(T["wide_full"], 0.0, -10.0)]
        pods.append(P.build_pod(car, "A_" + cam, z, yaw, specs))
    return pods


def prop_B(car, T):
    return [
        P.build_pod(car, "B_front", "front_bumper", 0.0, P.fan(T["tele"], 0.0, 72.0, OVERLAP) + [(T["wide_full"], 0.0, None)]),
        P.build_pod(car, "B_fcl", "front_corner_l", 75.0, P.fan(T["tele"], 0.0, 40.0, OVERLAP) + [(T["wide_full"], -15.0, None)]),
        P.build_pod(car, "B_fcr", "front_corner_r", -75.0, P.fan(T["tele"], 0.0, 40.0, OVERLAP) + [(T["wide_full"], 15.0, None)]),
        P.build_pod(car, "B_mirl", "mirror_l", 120.0, [(T["wide_full"], 0.0, None), (T["tele"], 45.0, 0.0)]),
        P.build_pod(car, "B_mirr", "mirror_r", -120.0, [(T["wide_full"], 0.0, None), (T["tele"], -45.0, 0.0)]),
        P.build_pod(car, "B_rcl", "rear_corner_l", 135.0, [(T["wide_full"], 0.0, None)]),
        P.build_pod(car, "B_rcr", "rear_corner_r", -135.0, [(T["wide_full"], 0.0, None)]),
        P.build_pod(car, "B_rear", "rear_bumper", 180.0, P.fan(T["tele"], 0.0, 40.0, OVERLAP)),
    ]


def prop_C(car, T, side="tele", rear="tele", multi_crop=False, tag="C", front="tele"):
    ts, tr, tf = T[side], T[rear], T[front]
    return [
        P.build_pod(car, f"{tag}_ws", "windscreen_top_in", 0.0, P.fan(tf, 0.0, 72.0, OVERLAP) + [(T["wide_full"], 0.0, -15.0)],
                    multi_crop=multi_crop),
        P.build_pod(car, f"{tag}_fcl", "front_corner_l", 80.0, P.fan(ts, 0.0, 36.0, OVERLAP) + [(T["wide_full"], -30.0, None)], multi_crop=multi_crop),
        P.build_pod(car, f"{tag}_fcr", "front_corner_r", -80.0, P.fan(ts, 0.0, 36.0, OVERLAP) + [(T["wide_full"], 30.0, None)], multi_crop=multi_crop),
        P.build_pod(car, f"{tag}_mirl", "mirror_l", 120.0, [(T["wide_full"], 0.0, None), (T["mid"], 35.0, -3.0)], multi_crop=multi_crop, per_row=1),
        P.build_pod(car, f"{tag}_mirr", "mirror_r", -120.0, [(T["wide_full"], 0.0, None), (T["mid"], -35.0, -3.0)], multi_crop=multi_crop, per_row=1),
        P.build_pod(car, f"{tag}_front", "front_bumper", 0.0, [(T["wide_full"], 0.0, None)], multi_crop=multi_crop),
        P.build_pod(car, f"{tag}_rear", "rear_top", 180.0, P.fan(tr, 0.0, 44.0, OVERLAP) + [(T["wide_full"], 0.0, None)], multi_crop=multi_crop),
    ]


def prop_L_AV2(car, T):
    ring = P.fan(T["tele"], 0.0, 360.0 - T["tele"].hfov * (1 - OVERLAP), OVERLAP)
    wide = [(T["wide_full"], a, -15.0) for a in (0.0, 90.0, 180.0, -90.0)]
    return [P.build_pod(car, "AV2_roof", "roof_centre", 0.0, ring + wide, ring=True)]


def prop_L_WS(car, T):
    return [
        P.build_pod(car, "WS_front", "front_bumper", 0.0, [(T["wide_full"], 0.0, None)] + P.fan(T["tele"], 0.0, 72.0, OVERLAP)),
        P.build_pod(car, "WS_mirl", "mirror_l", 90.0, [(T["wide_full"], 0.0, None)]),
        P.build_pod(car, "WS_mirr", "mirror_r", -90.0, [(T["wide_full"], 0.0, None)]),
        P.build_pod(car, "WS_rear", "rear_mid", 180.0, [(T["wide_full"], 0.0, None)]),
    ]


def prop_L_TSL(car, T):
    return [
        P.build_pod(car, "TSL_ws", "windscreen_top_in", 0.0,
                    P.fan(T["tele"], 0.0, 36.0, OVERLAP) + P.fan(T["mid"], 0.0, 60.0, OVERLAP) + [(T["wide_full"], 0.0, -10.0)]),
        P.build_pod(car, "TSL_bpl", "b_pillar_l", 70.0, P.fan(T["mid"], 0.0, 60.0, OVERLAP)),
        P.build_pod(car, "TSL_bpr", "b_pillar_r", -70.0, P.fan(T["mid"], 0.0, 60.0, OVERLAP)),
        P.build_pod(car, "TSL_fl", "fender_l", 150.0, [(T["wide_sq"], 0.0, -5.0)]),
        P.build_pod(car, "TSL_fr", "fender_r", -150.0, [(T["wide_sq"], 0.0, -5.0)]),
        P.build_pod(car, "TSL_rear", "rear_mid", 180.0, [(T["wide_full"], 0.0, None)]),
    ]


def all_proposals(car):
    T = P.tiers()
    return {
        "REF_nuscenes": nuscenes_ref(car),
        "A_nusc_pods": prop_A(car, T),
        "B_body": prop_B(car, T),
        "C_mixed": prop_C(car, T),
        "C90_mixed_native_sides": prop_C(car, T, side="tele2", rear="tele2", tag="C90"),
        "Cb_mixed_multicrop": prop_C(car, T, multi_crop=True, tag="Cb"),
        "C320_mixed_320px": prop_C(car, T, side="tele320", rear="tele320", front="tele320", tag="C320"),
        "L_AV2_roof_ring": prop_L_AV2(car, T),
        "L_WS_nearfield": prop_L_WS(car, T),
        "L_TSL_tesla_like": prop_L_TSL(car, T),
    }
