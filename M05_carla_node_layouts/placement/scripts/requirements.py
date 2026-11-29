#!/usr/bin/env python3
"""
requirements.py -- One requirement envelope for the whole ODD (town + intercity, ego up to 50 km/h), built from the
Euro NCAP 2026 crash avoidance protocols [E1 Frontal Collisions v1.1, E2 Low Speed Collisions v1.1] and ISO 17387
[R4] only (user decision 2026-11-25). Every Euro NCAP grid cell with ego speed <= the ODD maximum is used.

Each test cell of configs/requirements.yaml is turned into target points in the ego frame (x forward, y left, origin
rear-axle centre on the ground), placed relative to the MEASURED body of the CARLA Prius (results/car_dimensions.csv).
Junction scenarios are built in the protocol frame (origin at the junction centre, E2 1.1.2), with the turning paths
of E1 1.2.4 (clothoid, arc, clothoid), and then moved into the ego frame at the moment of detection.

Two timings (see the YAML header):
    brake   ego one stopping distance d(v) = v t + v^2 / 2a + v n / fps from the conflict point (main envelope)
    t0      target at the protocol test start (steady state or the named TTC)

Required resolution for a sensor at the body centre:
    f = h_req * R / H     (h_req: MEASURED node recall threshold h50 or h90 in px, H: target height prior)
    px/deg = f * pi / 180

Outputs: results/requirement_points.csv (brake, used by the layout checks), results/requirement_points_t0.csv,
results/requirement_envelope.csv, results/requirement_envelope_t0.csv, figures/requirement_envelope.png
    python placement/scripts/requirements.py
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

STEP = 0.5     # spacing of points along lines (m)
KMH = 1 / 3.6

FAMILY = {     # scenario -> family (figure colours, report grouping)
    "CCRs": "in path", "CCRm": "in path", "CCRb": "in path", "CMRs": "in path", "CMRb": "in path",
    "CPLA": "in path", "CBLA": "in path",
    "CCFhos": "head-on", "CCFhol": "head-on",
    "CCFtap": "turn across path", "CMFtap": "turn across path", "CCFtap_SfS": "turn across path",
    "CMFtap_SfS": "turn across path",
    "CCCscp": "straight crossing", "CMCscp": "straight crossing", "CCCscp_SfS": "straight crossing",
    "CMCscp_SfS": "straight crossing",
    "CPNA": "VRU crossing", "CPFA": "VRU crossing", "CPNCO": "VRU crossing", "CBNA": "VRU crossing",
    "CBNAO": "VRU crossing", "CBFA": "VRU crossing",
    "CPTA": "VRU at a turn", "CBTA": "VRU at a turn",
    "CBNAO_SfS": "low speed, near field", "CPMRCm": "low speed, near field", "CPMRCs": "low speed, near field",
    "CPMFC": "low speed, near field", "CBDA": "low speed, near field", "near_field": "low speed, near field",
    "rear_adjacent_lane": "ISO 17387", "blind_spot": "ISO 17387",
}
COVER_ONLY = ("near_field", "blind_spot")      # coverage requirements, no range-driven px/deg


def val(x):
    return x["value"] if isinstance(x, dict) else x


def as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def line(p0, p1, step=STEP):
    n = max(int(math.ceil(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / step)), 1)
    t = np.linspace(0, 1, n + 1)
    return np.column_stack([p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])])


# ------------------------------------------------------------------ turning paths (E1 1.2.4)
def turn_path(R2, alpha_deg, beta_deg, side, L, ds=0.02, run_in=250.0, run_out=150.0):
    """Path of the VUT front centre in the junction frame: approach on y = -L heading +x, then clothoid (R 1500 m ->
    R2), arc R2, clothoid back, exit straight. side = +1 farside (left) turn, exit on x = +L heading +y;
    side = -1 nearside (right) turn, exit on x = -L heading -y. Returns s (m), x, y, heading (rad)."""
    k1, k2 = 1 / 1500.0, 1 / R2
    a, b = math.radians(alpha_deg), math.radians(beta_deg)
    l1 = 2 * a / (k1 + k2)                                   # clothoid length: angle = mean curvature x length
    l2 = b / k2
    segs = [(l1, lambda u: k1 + (k2 - k1) * u / l1), (l2, lambda u: k2), (l1, lambda u: k2 + (k1 - k2) * u / l1)]
    xs, ys, hs = [0.0], [0.0], [0.0]
    for length, kfun in segs:
        n = max(int(length / ds), 1)
        h = length / n
        for i in range(n):
            kk = side * kfun((i + 0.5) * h)
            hm = hs[-1] + kk * h / 2
            xs.append(xs[-1] + h * math.cos(hm)); ys.append(ys[-1] + h * math.sin(hm)); hs.append(hs[-1] + kk * h)
    x, y, hd = np.array(xs), np.array(ys), np.array(hs)
    # shift so the approach is on y = -L and the exit straight on x = side * L
    x = x + (side * L - x[-1]); y = y - L
    pre = np.arange(-run_in, 0, ds)
    post = np.arange(ds, run_out, ds)
    X = np.concatenate([x[0] + pre, x, np.full(post.size, x[-1])])
    Y = np.concatenate([np.full(pre.size, y[0]), y, y[-1] + side * post])
    H = np.concatenate([np.zeros(pre.size), hd, np.full(post.size, hd[-1])])
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    return s, X, Y, H


def path_cross(path, axis, value):
    """First arc length at which the path crosses x (axis 0) or y (axis 1) = value."""
    s, X, Y, _ = path
    q = (X if axis == 0 else Y) - value
    i = np.where(np.sign(q[:-1]) != np.sign(q[1:]))[0]
    i = i[np.argmin(np.abs(s[i] - s[len(s) // 2]))] if len(i) > 1 else i[0]
    return s[i] + (s[i + 1] - s[i]) * (-q[i]) / (q[i + 1] - q[i])


def pose_at(path, s0):
    s, X, Y, H = path
    return np.interp(s0, s, X), np.interp(s0, s, Y), np.interp(s0, s, H)


def to_ego(pose, gx, gy, xf):
    """Junction-frame point -> ego frame, ego front centre at pose (x, y, heading)."""
    px, py, h = pose
    dx, dy = np.asarray(gx) - px, np.asarray(gy) - py
    return xf + math.cos(h) * dx + math.sin(h) * dy, -math.sin(h) * dx + math.cos(h) * dy


# ------------------------------------------------------------------ main
def main():
    with open(os.path.join(pp.CONFIGS, "requirements.yaml"), encoding="utf-8") as f:
        R = yaml.safe_load(f)
    car = pd.read_csv(pp.out("car_dimensions.csv")).set_index("quantity")["value"]
    xf, xr = float(car["x_front_bumper_ego_m"]), float(car["x_rear_bumper_ego_m"])
    hw = float(car["width_body_z0.5_0.8_m"]) / 2
    W, Lc = 2 * hw, xf - xr
    xc = (xf + xr) / 2
    S, sc, geo, tg = R["stopping"], R["scenarios"], R["geometry"], R["targets"]
    v_max = val(R["odd"]["ego_speed_max_kmh"])
    Lh = val(geo["lane_half_width_m"])

    def stopping(v):
        return v * val(S["latency_s"]) + v ** 2 / (2 * val(S["decel_ms2"])) + v * val(S["confirm_frames"]) / cm.C("node_fps")

    def sfs(d):
        """Start from stop, d m to the conflict point: the ego pulls away at launch_accel and reaches the conflict
        at t_arr (the target is synchronised to arrive then). Latest decision time t_d: the ego, at a t^2 / 2 with
        speed a t, can still stop before the conflict. Returns (distance travelled at t_d, time left t_arr - t_d)."""
        a = val(S["launch_accel_ms2"])
        t_arr = math.sqrt(2 * d / a)
        t = np.linspace(0, t_arr, 2001)
        ok = a * t ** 2 / 2 + stopping(a * t) <= d
        t_d = t[ok].max()
        return a * t_d ** 2 / 2, t_arr - t_d

    def odd(speeds):
        return [v for v in as_list(speeds) if v <= v_max]

    def y_imp(p):                     # impact location p % of the VUT width -> lateral offset (0 % = right edge)
        return -hw + p / 100.0 * W

    pts = []

    def add(xy, scen, target, timing, ego=None, tgt=None, note=""):
        for x, y in np.atleast_2d(xy):
            pts.append(dict(x_m=float(x), y_m=float(y), scenario=scen, family=FAMILY[scen], target=target,
                            cls=tg[target]["cls"], height_m=val(tg[target]["height_m"]), timing=timing,
                            ego_kmh=ego, target_kmh=tgt,
                            ref=sc[scen].get("ref", "R4" if FAMILY[scen] == "ISO 17387" else "ASSUMED"), note=note))

    def both(xy, scen, target, ego=None, tgt=None, note=""):
        add(xy, scen, target, "brake", ego, tgt, note)
        add(xy, scen, target, "t0", ego, tgt, note)

    def imp_line(x, p_lo, p_hi, dy=0.0):
        return line((x, y_imp(p_lo) + dy), (x, y_imp(p_hi) + dy), 0.25)

    # ---------------- same direction, ahead (rear-end and longitudinal VRU)
    for name in ("CCRs", "CCRm", "CMRs", "CPLA"):
        c = sc[name]
        vt = c["target_kmh"] * KMH
        for e in odd(c["ego_kmh"]):
            v = e * KMH
            add(imp_line(xf + stopping(v - vt), *c["impact_pct"]), name, c["target"], "brake", e, c["target_kmh"])
            add(imp_line(xf + 4.0 * (v - vt), *c["impact_pct"]), name, c["target"], "t0", e, c["target_kmh"],
                "T0 = TTC 4 s (E1 1.5.1)")
    for name in ("CCRb", "CMRb"):
        c = sc[name]
        for e in odd(c["ego_kmh"]):
            both(imp_line(xf + c["headway_s"] * e * KMH, *c["impact_pct"]), name, c["target"], e, e, "1.0 s headway")
    c = sc["CBLA"]
    for cells, fn in ((c["cells"], "AEB"), (c.get("fcw_cells", {}), "FCW")):
        for e, t in cells.items():
            if e > v_max:
                continue
            v, vt = e * KMH, t * KMH
            add(imp_line(xf + stopping(v - vt), *c["impact_pct"]), "CBLA", c["target"], "brake", e, t, fn)
            add(imp_line(xf + 4.0 * (v - vt), *c["impact_pct"]), "CBLA", c["target"], "t0", e, t, fn + ", T0 = TTC 4 s")

    # ---------------- head-on
    for name in ("CCFhos", "CCFhol"):
        c = sc[name]
        vt = c["target_kmh"] * KMH
        for e in odd(c["ego_kmh"]):
            v = e * KMH
            for timing, tau in (("brake", stopping(v) / v), ("t0", 4.0)):
                dy = 0.0
                if name == "CCFhol":                      # lane change ends at 1.5 s TTC, linear over its length
                    t_lc = c["lane_change_length_m"] / vt
                    dy = c["lane_change_offset_m"] * float(np.clip((tau - c["ttc_end_of_lane_change_s"]) / t_lc, 0, 1))
                add(imp_line(xf + (v + vt) * tau, *c["impact_pct"], dy=dy), name, c["target"], timing, e,
                    c["target_kmh"], f"tau {tau:.2f} s")

    # ---------------- straight crossing path (ego straight: the junction offsets cancel in the ego frame)
    for name, front_past in (("CCCscp", 0.0), ("CMCscp", 0.1 * Lc)):  # CMCscp: EMT hits 90 % of the VUT length
        c = sc[name]
        for e, tlist in c["cells"].items():
            if e > v_max:
                continue
            v = e * KMH
            for t in tlist:
                vt = t * KMH
                for side in c["sides"]:
                    sgn = -1 if side == "nearside" else 1
                    tau_b = (stopping(v) + front_past) / v
                    add([(xf + stopping(v), sgn * vt * tau_b)], name, c["target"], "brake", e, t, side)
                    add([(xf + v * c["t0_s"] - front_past, sgn * vt * c["t0_s"])], name, c["target"], "t0", e, t,
                        side + ", 3.5 s TTC field of vision")
    for name in ("CCCscp_SfS", "CMCscp_SfS"):
        c = sc[name]
        d0 = c["ego_front_to_impact_m"]
        moved, tau = sfs(d0)
        for t in c["target_kmh"]:
            add([(xf + d0 - moved, t * KMH * tau)], name, c["target"], "brake", 0, t, f"SfS, decision {tau:.2f} s before")
            add([(xf + d0, t * KMH * c["t0_s"])], name, c["target"], "t0", 0, t, "start from stop, farside")

    # ---------------- turning paths
    paths = {k: turn_path(p["R2"], p["alpha_deg"], p["beta_deg"], 1 if k.startswith("far") else -1, Lh)
             for k, p in geo["turn_paths"].items()}

    def path_for(turn, e):
        if turn == "nearside":
            return paths["nearside_10"]
        return paths[{10: "farside_10", 15: "farside_15"}.get(e, "farside_20")]

    checks = []
    for name in ("CCFtap", "CMFtap"):
        c = sc[name]
        for e in odd(c["ego_kmh"]):
            v = e * KMH
            P = path_for("farside", e)
            s_c = path_cross(P, 1, Lh)                    # ego front centre reaches the oncoming lane centre
            x_c = pose_at(P, s_c)[0]
            for t in c["target_kmh"]:
                vt = t * KMH
                for timing, tau in (("brake", stopping(v) / v), ("t0", c["t0_s"])):
                    gx, gy = to_ego(pose_at(P, s_c - v * tau), x_c + vt * tau, Lh, xf)
                    add([(gx, gy)], name, c["target"], timing, e, t, f"tau {tau:.2f} s")
            checks.append((name, e, v * c["t0_s"]))
    for name in ("CCFtap_SfS", "CMFtap_SfS"):
        c = sc[name]
        P = paths["farside_10"]
        s_c = path_cross(P, 1, Lh)
        x_c = pose_at(P, s_c)[0]
        s, X, Y, H = P                                    # stop where the front farside corner reaches y = 0
        corner_y = Y + hw * np.cos(H)
        s_stop = s[np.argmax(corner_y >= 0)]
        moved, tau = sfs(s_c - s_stop)
        for t in c["target_kmh"]:
            gx, gy = to_ego(pose_at(P, s_stop + moved), x_c + t * KMH * tau, Lh, xf)
            add([(gx, gy)], name, c["target"], "brake", 0, t, f"SfS, {s_c - s_stop:.2f} m to conflict, decision {tau:.2f} s before")
            gx, gy = to_ego(pose_at(P, s_stop), x_c + t * KMH * c["t0_s"], Lh, xf)
            add([(gx, gy)], name, c["target"], "t0", 0, t, "start from stop on the 10 km/h path")

    c = sc["CPTA"]
    vt = c["target_kmh"] * KMH
    for case, k in c["cases"].items():
        side = 1 if k["turn"] == "farside" else -1
        yl = side * c["crossing_offset_m"]
        dirn = -1 if k["from"] == "minus_x" else 1        # side of the crossing the pedestrian starts on
        for e in odd(k["ego_kmh"]):
            v = e * KMH
            P = path_for(k["turn"], e)
            s_c = path_cross(P, 1, yl)
            x_c = pose_at(P, s_c)[0]
            tau_b = stopping(v) / v
            d_b = min(vt * tau_b, k["start_m"])
            gx, gy = to_ego(pose_at(P, s_c - v * tau_b), x_c + dirn * d_b, yl, xf)
            add([(gx, gy)], "CPTA", c["target"], "brake", e, c["target_kmh"], f"CPTA{case}")
            tau0 = k["start_m"] / vt
            gx, gy = to_ego(pose_at(P, s_c - v * tau0), x_c + dirn * k["start_m"], yl, xf)
            add([(gx, gy)], "CPTA", c["target"], "t0", e, c["target_kmh"], f"CPTA{case}, start {k['start_m']} m")
    c = sc["CBTA"]
    vt = c["target_kmh"] * KMH
    for case, k in c["cases"].items():
        yl = k["line_y_m"]
        dirn = -1 if k["from"] == "minus_x" else 1
        for e in odd(k["ego_kmh"]):
            v = e * KMH
            P = path_for(k["turn"], e)
            s_c = path_cross(P, 1, yl)
            x_c = pose_at(P, s_c)[0]
            for timing, tau in (("brake", stopping(v) / v), ("t0", c["t0_s"])):
                gx, gy = to_ego(pose_at(P, s_c - v * tau), x_c + dirn * vt * tau, yl, xf)
                add([(gx, gy)], "CBTA", c["target"], timing, e, c["target_kmh"], f"CBTA{case}, tau {tau:.2f} s")

    # ---------------- VRU crossing the straight ego path
    for name in ("CPNA", "CPFA", "CPNCO", "CBNA", "CBNAO", "CBFA"):
        c = sc[name]
        vt = c["target_kmh"] * KMH
        sgn = -1 if c["side"] == "nearside" else 1
        for e in odd(c["ego_kmh"]):
            v = e * KMH
            d_b = min(vt * stopping(v) / v, c["start_m"])
            for p in np.arange(c["impact_pct"][0], c["impact_pct"][1] + 1e-6, 10 if name != "CPNCO" else 25):
                add([(xf + stopping(v), y_imp(p) + sgn * d_b)], name, c["target"], "brake", e, c["target_kmh"], c["side"])
                add([(xf + v * c["start_m"] / vt, y_imp(p) + sgn * c["start_m"])], name, c["target"], "t0", e,
                    c["target_kmh"], c["side"] + ", steady-state start")

    # ---------------- low speed (E2)
    c = sc["CBNAO_SfS"]
    for d in c["d_m"]:
        moved, tau = sfs(d)
        for t in c["target_kmh"]:
            add([(xf + d - moved, -t * KMH * tau)], "CBNAO_SfS", c["target"], "brake", 0, t, f"d {d} m, decision {tau:.2f} s before")
            add([(xf + d, -t * KMH * c["t0_s"])], "CBNAO_SfS", c["target"], "t0", 0, t, f"d {d} m")
    c = sc["CPMRCm"]
    for g in c["rear_gap_m"]:
        both(line((xr - g, -c["lateral_start_m"]), (xr - g, 0.0)), "CPMRCm", c["target"], None, None, f"rear gap {g} m")
    c = sc["CPMRCs"]
    for e in c["ego_kmh"]:
        both(imp_line(xr - c["ttc_s"] * e * KMH, *c["impact_pct"]), "CPMRCs", c["target"], -e, 0, "reversing")
    c = sc["CPMFC"]
    for d in c["distance_m"]:
        both(imp_line(xf + d, *c["impact_pct"]), "CPMFC", c["target"], 0, 0)
    c = sc["CBDA"]
    xd = val(geo["door_rear_edge_x_m"])
    for d in c["door_operation_m"]:
        both([(xd - d, hw + c["path_offset_m"])], "CBDA", c["target"], 0, None, f"door operation {d} m")

    # ---------------- ISO 17387 (unchanged) and the near-field ring
    rq = sc["rear_adjacent_lane"]
    iso = {k: cc["closing_speed_ms"] * cc["ttc_s"] for k, cc in rq["iso_classes"].items()}
    Lr = iso[val(rq["used_class"])]
    xB = xr - val(rq["line_B_behind_trailing_edge_m"])
    xA = xr - val(rq["line_A_behind_trailing_edge_m"])
    off_f, off_g = rq["lines_F_G_outside_body_m"]["values"]
    for side in (1, -1):
        for off in (off_f, (off_f + off_g) / 2, off_g):
            both(line((xB, side * (hw + off)), (max(xr - Lr, xA), side * (hw + off)), 1.0), "rear_adjacent_lane",
                 rq["target"], note=f"ISO 17387 {val(rq['used_class'])}")
    bs = sc["blind_spot"]
    xC = val(bs["driver_eye_x_ego_m"]) - val(bs["line_C_behind_eye_point_m"])
    for side in (1, -1):
        for off in np.arange(off_f, off_g + 1e-6, 0.5):
            both(line((xC, side * (hw + off)), (xB, side * (hw + off))), "blind_spot", bs["target"],
                 note="ISO 17387 adjacent zone")
    r0 = val(sc["near_field"]["full_body_from_m"])
    for a in np.arange(-180, 180, 2.0):
        dx, dy = math.cos(math.radians(a)), math.sin(math.radians(a))
        t = min((xf - xc) / abs(dx) if abs(dx) > 1e-9 else 1e9, hw / abs(dy) if abs(dy) > 1e-9 else 1e9)
        both([(xc + (t + r0) * dx, (t + r0) * dy)], "near_field", sc["near_field"]["target"], note="full body")

    # ---------------- px/deg and envelopes
    P = pd.DataFrame(pts)
    P["range_from_centre_m"] = np.hypot(P.x_m - xc, P.y_m)
    P["azimuth_from_centre_deg"] = np.degrees(np.arctan2(P.y_m, P.x_m - xc))
    models = {c: cm.detect_model(v["detect_as"]) for c, v in R["classes"].items()}
    for crit in ("h50", "h90"):
        h = P.cls.map(lambda c: models[c][crit])
        P[f"px_per_deg_{crit}"] = h * P.range_from_centre_m / P.height_m * math.pi / 180
    P.loc[P.scenario.isin(COVER_ONLY), ["px_per_deg_h50", "px_per_deg_h90"]] = np.nan
    P["az_bin"] = np.floor((P.azimuth_from_centre_deg + 180) / 5) * 5 - 180 + 2.5

    def envelope(D):
        return D.dropna(subset=["px_per_deg_h50"]).groupby(["az_bin", "cls"]).agg(
            range_m=("range_from_centre_m", "max"), px_per_deg_h50=("px_per_deg_h50", "max"),
            px_per_deg_h90=("px_per_deg_h90", "max"),
            scenario=("scenario", lambda s: ",".join(sorted(set(s))))).reset_index()

    B, T = P[P.timing == "brake"].drop(columns="timing"), P[P.timing == "t0"].drop(columns="timing")
    B.drop(columns="az_bin").round(3).to_csv(pp.out("requirement_points.csv"), index=False)
    T.drop(columns="az_bin").round(3).to_csv(pp.out("requirement_points_t0.csv"), index=False)
    envB, envT = envelope(B), envelope(T)
    envB.round(2).to_csv(pp.out("requirement_envelope.csv"), index=False)
    envT.round(2).to_csv(pp.out("requirement_envelope_t0.csv"), index=False)

    # ---------------- report
    print(f"body: front bumper x {xf:.3f}, rear {xr:.3f}, half width {hw:.3f}, centre x {xc:.3f} (MEASURED)")
    print(f"stopping distance at {v_max} km/h incl. confirmation: {stopping(v_max * KMH):.1f} m (DERIVED from ASSUMED latency/decel)")
    print("self-check, turn across path: ego path length in t0_s vs E1 1.2.1 X_VUT,desired")
    table = {("CCFtap", 10): 9.57, ("CCFtap", 15): 14.53, ("CCFtap", 20): 19.47, ("CCFtap", 25): 24.33,
             ("CMFtap", 10): 10.66, ("CMFtap", 15): 16.39, ("CMFtap", 20): 22.02, ("CMFtap", 25): 27.60}
    for name, e, d in checks:
        print(f"  {name} {e:>2} km/h: {d:6.2f} m vs {table[(name, e)]:6.2f} m (diff {d - table[(name, e)]:+.2f})")
    for name, path in paths.items():
        _, X, Y, H = path
        print(f"  path {name}: exit x {X[-1]:+.2f} m, heading {math.degrees(H[-1]):+.1f} deg")
    pd.set_option("display.width", 200)
    for lab, D in (("BRAKE (main)", B), ("T0", T)):
        summ = D.dropna(subset=["px_per_deg_h50"]).groupby(["scenario", "cls"]).agg(
            points=("x_m", "size"), max_range_m=("range_from_centre_m", "max"),
            az_min=("azimuth_from_centre_deg", "min"), az_max=("azimuth_from_centre_deg", "max"),
            max_px_deg_h50=("px_per_deg_h50", "max"), max_px_deg_h90=("px_per_deg_h90", "max"))
        print(f"\n{lab}\n" + summ.round(1).to_string())
    for lab, env in (("brake", envB), ("t0", envT)):
        for sector, lo, hi in (("front +-30", -30, 30), ("left 60-120", 60, 120), ("right -120..-60", -120, -60),
                               ("rear 150-210", 150, 210)):
            a = (env.az_bin - lo) % 360
            sel = env[a <= (hi - lo) % 360]
            r = sel.loc[sel.px_per_deg_h90.idxmax()]
            print(f"  {lab:5s} {sector:16s} max h90 {r.px_per_deg_h90:5.1f} px/deg ({r.cls}, {r.range_m:.1f} m, {r.scenario})")

    figure(P, envB, envT, xf, xr, hw)


def figure(P, envB, envT, xf, xr, hw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # dataviz slots 1-8
    fams = ["in path", "head-on", "turn across path", "straight crossing", "VRU crossing", "VRU at a turn",
            "low speed, near field", "ISO 17387"]
    cls_col = {"person": series[0], "vehicle": series[1], "motorcycle": series[2]}
    ink, grid = "#3d3d3a", "#d9d8d2"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": grid, "axes.labelcolor": ink, "xtick.color": ink,
                         "ytick.color": ink, "text.color": ink})
    fig = plt.figure(figsize=(16, 6.2))
    ax = fig.add_subplot(1, 3, 1)
    B = P[P.timing == "brake"]
    for fam, col in zip(fams, series):
        g = B[B.family == fam]
        ax.scatter(g.y_m, g.x_m, s=4, color=col, label=fam, linewidths=0)
    ax.add_patch(plt.Rectangle((-hw, xr), 2 * hw, xf - xr, fc="#8c8b85"))
    ax.set_xlim(45, -45); ax.set_ylim(-32, 45)
    ax.set_aspect("equal")
    ax.set_xlabel("y (m, left positive, plotted to the left)"); ax.set_ylabel("x (m, forward)")
    ax.set_title("Target points at the braking point (ego frame)", fontsize=9)
    ax.legend(fontsize=7, loc="lower left", markerscale=3, frameon=False)
    ax.grid(color=grid, lw=0.5)
    vmaxes = (envB.px_per_deg_h90.max() * 1.05, max(envB.px_per_deg_h90.max(), envT.px_per_deg_h90.max()) * 1.05)
    for k, (title, curves) in enumerate((
            ("Required px/deg, braking point (main)", [(envB, "px_per_deg_h90", "-", "90 %"), (envB, "px_per_deg_h50", "--", "50 %")]),
            ("Required px/deg (90 %): braking point vs protocol T0", [(envB, "px_per_deg_h90", "-", "braking point"),
                                                                    (envT, "px_per_deg_h90", ":", "T0")]))):
        a2 = fig.add_subplot(1, 3, 2 + k, projection="polar")
        a2.set_theta_zero_location("N")
        for cls, col in cls_col.items():
            for env, colname, ls, lab in curves:
                g = env[env.cls == cls].sort_values("az_bin")
                if len(g):
                    a2.plot(np.radians(g.az_bin), g[colname], ls, color=col, lw=1.6 if ls == "-" else 1.2,
                            label=f"{cls}, {lab}")
        a2.set_ylim(0, vmaxes[k])
        a2.grid(color=grid, lw=0.5)
        a2.set_title(title + "\nfrom the body centre, forward up, left to the left (DERIVED)", fontsize=9)
        a2.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.12, -0.2), frameon=False)
    print("figure:", pp.savefig(fig, "requirement_envelope.png"))


if __name__ == "__main__":
    main()
