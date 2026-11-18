#!/usr/bin/env python3
"""
requirements.py -- One requirement envelope for the whole ODD (town + intercity, ego up to 50 km/h).

Each scenario in configs/requirements.yaml is turned into target points in the ego frame (x forward,
y left, origin rear-axle centre on the ground), placed relative to the MEASURED body of the CARLA Prius
(results/car_dimensions.csv). A layout meets the requirement when every point is seen by some node with
enough pixels on the target. The points are written for the layout checks of Phase 3; here they are
also summarised as an envelope seen from the body centre:

    required focal length  f = h_req * R / H        (h_req: MEASURED node recall threshold h50 or h90 in px)
    required px/deg        = f * pi / 180

Scenarios (parameters SOURCED or ASSUMED in the YAML):
    forward_stopping     object in the ego path at the stopping distance d(v) = v t + v^2 / 2a + v n / fps
    vru_crossing         pedestrian (5 km/h) or cyclist (15 km/h) crossing: lateral v_vru * d / v + half width
    junction_departure   crossing traffic gap * v_other away along the crossroad, both sides
    turn_across_path     oncoming traffic gap * v_other ahead in the oncoming lane
    rear_adjacent_lane   ISO 17387 closing vehicle (min. target motorcycle with rider): closing speed * TTC behind the
                         trailing edge, between 0.5 and 3.0 m outside the body (lines F, G), from line B (3 m)
    blind_spot           ISO 17387 adjacent zone, line C (eye point - 0.85 m) to line B, 0.5 to 3.0 m outside the body
    near_field           full standing person in view at 2 m from the body outline

Outputs: results/requirement_points.csv, results/requirement_envelope.csv, figures/requirement_envelope.png
    python many_nodes_study/placement_study/scripts/requirements.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import common as cm                                           # noqa: E402

STEP = 1.0     # spacing of points along lines (m)


def val(x):
    return x["value"] if isinstance(x, dict) else x


def stopping(v, s):
    return v * val(s["latency_s"]) + v ** 2 / (2 * val(s["decel_ms2"])) + v * val(s["confirm_frames"]) / cm.C("node_fps")


def line(p0, p1, step=STEP):
    n = max(int(math.ceil(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / step)), 1)
    t = np.linspace(0, 1, n + 1)
    return np.column_stack([p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])])


def main():
    with open(os.path.join(pp.CONFIGS, "requirements.yaml"), encoding="utf-8") as f:
        R = yaml.safe_load(f)
    car = pd.read_csv(pp.out("car_dimensions.csv")).set_index("quantity")["value"]
    xf, xr = float(car["x_front_bumper_ego_m"]), float(car["x_rear_bumper_ego_m"])
    hw = float(car["width_body_z0.5_0.8_m"]) / 2
    xc = (xf + xr) / 2
    odd, sc, stp = R["odd"], R["scenarios"], R["stopping"]
    v_max, v_min = val(odd["ego_speed_max_kmh"]) / 3.6, val(odd["ego_speed_min_kmh"]) / 3.6
    v_oth = val(odd["other_traffic_speed_kmh"]) / 3.6
    pts = []

    def add(xy, scen, cls, note=""):
        for x, y in np.atleast_2d(xy):
            pts.append(dict(x_m=x, y_m=y, scenario=scen, cls=cls, note=note))

    speeds = np.arange(v_min, v_max + 1e-6, 5 / 3.6)
    for v in speeds:                                          # forward stopping, across the ego lane width
        d = stopping(v, stp)
        for cls in sc["forward_stopping"]["classes"]:
            add(line((xf + d, -hw), (xf + d, hw), 0.25), "forward_stopping", cls, f"v={v * 3.6:.0f}")
        for name, key in (("pedestrian", "pedestrian_speed_kmh"), ("cyclist", "cyclist_speed_kmh")):
            lat = val(sc["vru_crossing"][key]) / 3.6 * d / v + hw
            for side in (1, -1):
                add(line((xf + d, 0), (xf + d, side * lat), 0.5), "vru_crossing", "person", f"{name} v={v * 3.6:.0f}")
    gap = max(val(sc["junction_departure"]["gap_left_turn_s"]), val(sc["junction_departure"]["gap_right_turn_s"]))
    L = gap * v_oth
    for s in sc["junction_departure"]["stopline_to_lane_centre_m"]["values"]:
        for side in (1, -1):
            add(line((xf + s, 0), (xf + s, side * L)), "junction_departure", "vehicle", f"lane at {s} m")
    Lt = val(sc["turn_across_path"]["gap_s"]) * v_oth
    yo = val(sc["turn_across_path"]["oncoming_lateral_offset_m"])
    add(line((xf, yo), (xf + Lt, yo)), "turn_across_path", "vehicle")
    rq = sc["rear_adjacent_lane"]
    iso = {k: c["closing_speed_ms"] * c["ttc_s"] for k, c in rq["iso_classes"].items()}
    Lr = iso[val(rq["used_class"])]
    xB = xr - val(rq["line_B_behind_trailing_edge_m"])
    xA = xr - val(rq["line_A_behind_trailing_edge_m"])
    off_f, off_g = rq["lines_F_G_outside_body_m"]["values"]
    for side in (1, -1):
        for off in (off_f, (off_f + off_g) / 2, off_g):       # zone edges F, G and the middle
            add(line((xB, side * (hw + off)), (max(xr - Lr, xA), side * (hw + off))), "rear_adjacent_lane", "motorcycle",
                f"ISO 17387 {val(rq['used_class'])}")
    bs = sc["blind_spot"]
    xC = val(bs["driver_eye_x_ego_m"]) - val(bs["line_C_behind_eye_point_m"])
    for side in (1, -1):
        for off in np.arange(off_f, off_g + 1e-6, 0.5):
            add(line((xC, side * (hw + off)), (xB, side * (hw + off)), 0.5), "blind_spot", "motorcycle", "ISO 17387 adjacent zone")
    r0 = val(sc["near_field"]["full_body_from_m"])
    for a in np.arange(-180, 180, 2.0):                       # 2 m outside the body rectangle
        dx, dy = math.cos(math.radians(a)), math.sin(math.radians(a))
        t = min((xf - xc) / abs(dx) if abs(dx) > 1e-9 else 1e9, hw / abs(dy) if abs(dy) > 1e-9 else 1e9)
        add([(xc + (t + r0) * dx, (t + r0) * dy)], "near_field", "person", "full body")

    P = pd.DataFrame(pts)
    P["range_from_centre_m"] = np.hypot(P.x_m - xc, P.y_m)
    P["azimuth_from_centre_deg"] = np.degrees(np.arctan2(P.y_m, P.x_m - xc))
    models = {"person": cm.detect_model("person"), "vehicle": cm.detect_model("vehicle")}
    models.update({c: models[R["classes"][c]["detect_as"]] for c in R["classes"] if "detect_as" in R["classes"][c]})
    H = {c: val(R["classes"][c]["height_m"]) for c in R["classes"]}
    for crit in ("h50", "h90"):
        h = P.cls.map(lambda c: models[c][crit])
        P[f"px_per_deg_{crit}"] = h * P.range_from_centre_m / P.cls.map(H) * math.pi / 180
    P.loc[P.scenario.isin(["near_field", "blind_spot"]), ["px_per_deg_h50", "px_per_deg_h90"]] = np.nan   # coverage, not range
    P.round(3).to_csv(pp.out("requirement_points.csv"), index=False)

    # envelope per 5 deg azimuth bin from the body centre
    P["az_bin"] = (np.floor((P.azimuth_from_centre_deg + 180) / 5) * 5 - 180 + 2.5)
    env = P.dropna(subset=["px_per_deg_h50"]).groupby(["az_bin", "cls"]).agg(
        range_m=("range_from_centre_m", "max"), px_per_deg_h50=("px_per_deg_h50", "max"), px_per_deg_h90=("px_per_deg_h90", "max"),
        scenario=("scenario", lambda s: ",".join(sorted(set(s))))).reset_index()
    env.round(2).to_csv(pp.out("requirement_envelope.csv"), index=False)

    print(f"body: front bumper x {xf:.3f}, rear {xr:.3f}, half width {hw:.3f}, centre x {xc:.3f} (MEASURED)")
    print(f"stopping distance at {v_max * 3.6:.0f} km/h incl. confirmation: {stopping(v_max, stp):.1f} m (DERIVED from ASSUMED latency/decel)")
    print(f"junction: gap {gap} s x {v_oth * 3.6:.0f} km/h = {L:.1f} m along the crossroad; turn across path {Lt:.1f} m; rear {Lr:.1f} m "
          f"(ISO 17387 {val(rq['used_class'])}; MAV {iso['MAV']:.0f} m, FAV {iso['FAV']:.0f} m as sensitivity)")
    summ = P.dropna(subset=["px_per_deg_h50"]).groupby(["scenario", "cls"]).agg(
        points=("x_m", "size"), max_range_m=("range_from_centre_m", "max"),
        az_min=("azimuth_from_centre_deg", "min"), az_max=("azimuth_from_centre_deg", "max"),
        max_px_deg_h50=("px_per_deg_h50", "max"), max_px_deg_h90=("px_per_deg_h90", "max"))
    print(summ.round(1).to_string())
    for sens in (70,):                                        # sensitivity: faster other traffic
        print(f"sensitivity: other traffic {sens} km/h -> junction {gap * sens / 3.6:.1f} m, turn across path "
              f"{val(sc['turn_across_path']['gap_s']) * sens / 3.6:.1f} m")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 6.2))
    ax = fig.add_subplot(1, 2, 1)
    for (scen, cls), g in P.groupby(["scenario", "cls"]):
        ax.scatter(g.y_m, g.x_m, s=3, label=f"{scen} ({cls})")
    ax.add_patch(plt.Rectangle((-hw, xr), 2 * hw, xf - xr, fc="0.6"))
    ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("y (m, left positive, plotted to the left)")
    ax.set_ylabel("x (m, forward)")
    ax.set_title("Requirement target points (ego frame)", fontsize=10)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    ax2.set_theta_zero_location("N")
    for cls, g in env.groupby("cls"):
        ax2.plot(np.radians(g.az_bin), g.px_per_deg_h90, "o-", ms=2, label=f"{cls}, 90 % of plateau")
        ax2.plot(np.radians(g.az_bin), g.px_per_deg_h50, "--", lw=1, label=f"{cls}, 50 %")
    ax2.set_title("Required px/deg from the body centre (DERIVED)\nforward up, left to the left", fontsize=10)
    ax2.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.15, -0.15))
    print("figure:", pp.savefig(fig, "requirement_envelope.png"))


if __name__ == "__main__":
    main()
