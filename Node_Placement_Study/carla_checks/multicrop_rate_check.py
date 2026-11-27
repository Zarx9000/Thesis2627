#!/usr/bin/env python3
"""
multicrop_rate_check.py -- Is the Cb (multi-crop, crops taken in turn) penalty a real rate effect or a scoring /
tracker artefact? Offline, CPU only, on the night-1 recordings (no CARLA server, no GPU).

C and Cb have the same pods, crops and px/deg; Cb's tele crops share modules and run at 10 to 15 Hz instead of 30 Hz.

Check 1 (Tier 1 scoring): metrics.py confirms on slots at the arm's FASTEST camera rate (30 Hz, from Cb's wide nodes)
    and a slot where some camera sees the target but none detects it resets the count. Cb's 10 Hz crops then leave two
    of three slots to the wide nodes, which see but rarely detect far targets. Rescore Cb with slots at its slowest
    camera rate (10 Hz) and compare with the published 30 Hz score.

Check 2 (Tier 2 brake decision): run_aeb.py associates detections to tracks in the EGO frame (1.5 m gate, no
    ego-motion compensation). At 50 km/h the ego moves 1.39 m between two 10 Hz frames, close to the gate. Until the
    brake command the Tier 2 ego drives the Tier 1 path at constant speed (same scenario script, same 1/60 s tick), so
    run_aeb.py's tracker and brake rule (confirmation, corridor, A8 crossing prediction, stopping distance) are
    replayed on the Tier 1 detections:
        ego    as run_aeb.py; validated against the real Tier 2 brake command times
        world  identical, but tracks kept in the world frame (ego motion removed before association)
    Differences to the live run: Tier 1 detections are on GPU-rendered images without the 1 to 2 tick arrival delay.

    python carla_checks/multicrop_rate_check.py            -> runs/night1/multicrop_rate_check.{json,md}
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cc                  # noqa: E402
import metrics             # noqa: E402
import scenarios as SC     # noqa: E402

NIGHT = os.path.join(HERE, "runs", "night1")
ARMS = ["C_mixed", "Cb_mixed_multicrop", "C90_mixed_native_sides"]
# run_aeb.py constants
ASSOC_M = 1.5
CORRIDOR = 0.945 + 0.5
PRED_WIN_S = 0.3
EGO_FRONT_X = 3.658
EGO_ORIGIN_X = 1.3992             # ego frame x = CARLA actor x + 1.3992
DECEL = 6.0
CLASSES = (0, 1, 2, 3, 5, 7)


def ego_to_world(ego, gx, gy):
    """Ego frame (x forward, y left) -> CARLA world (left-handed: y to the right of x)."""
    ex, ey, yaw = ego[0], ego[1], math.radians(ego[5])
    ax, ar = gx - EGO_ORIGIN_X, -gy
    return ex + ax * math.cos(yaw) - ar * math.sin(yaw), ey + ax * math.sin(yaw) + ar * math.cos(yaw)


def world_to_ego(ego, wx, wy):
    ex, ey, yaw = ego[0], ego[1], math.radians(ego[5])
    dx, dy = wx - ex, wy - ey
    return dx * math.cos(yaw) + dy * math.sin(yaw) + EGO_ORIGIN_X, -(-dx * math.sin(yaw) + dy * math.cos(yaw))


def replay_brake(d, layout, frame_mode):
    """run_aeb.py's tracker and brake rule on one Tier 1 arm. Returns the brake command time (s) or None, and the
    number of tracks started before it."""
    meta = json.load(open(os.path.join(d, "meta.json")))
    v = (meta["params"].get("v_kmh") or 0) / 3.6
    stop_d = SC.stopping(v, decel=DECEL)
    specs = {s["name"]: s for s in cc.camera_specs(layout)}
    poses = {}
    for line in open(os.path.join(d, "poses.jsonl")):
        p = json.loads(line)
        poses[p["frame"]] = p
    by_frame = {}
    for line in open(os.path.join(d, "detections_det.jsonl")):
        r = json.loads(line)
        by_frame.setdefault(r["frame"], []).append(r)
    tracks, born = [], 0
    for fr in sorted(poses):
        p = poses[fr]
        t, ego = p["t"], p["ego"]
        dets = []
        for r in by_frame.get(fr, []):
            sp = specs[r["camera"]]
            for x0, y0, x1, y1, conf, c in r["boxes"]:
                if int(c) not in CLASSES:
                    continue
                g = cc.pixel_ground_point(sp, (x0 + x1) / 2, y1)
                inside = g is not None and -0.9 < g[0] < EGO_FRONT_X + 0.2 and abs(g[1]) < 1.1
                if g is None or not (0 < g[0] < 150 and abs(g[1]) < 40) or inside:
                    continue
                gx, gy = (float(g[0]), float(g[1])) if frame_mode == "ego" else ego_to_world(ego, float(g[0]), float(g[1]))
                dets.append((gx, gy, t, sp["rate"]))
        for gx, gy, tc, rc in dets:
            best = min(tracks, key=lambda tr: math.hypot(tr["x"] - gx, tr["y"] - gy), default=None)
            if best is not None and math.hypot(best["x"] - gx, best["y"] - gy) <= ASSOC_M:
                best.update(x=gx, y=gy, last=max(best["last"], tc))
                best["times"].add(round(tc, 4))
                best["hist"].append((tc, gx, gy))
                best["rate"] = min(best["rate"], rc)
            else:
                tracks.append(dict(x=gx, y=gy, times={round(tc, 4)}, last=tc, rate=rc, hist=[(tc, gx, gy)]))
                born += 1
        tracks = [tr for tr in tracks if t - tr["last"] <= 3.0 / tr["rate"] + 1e-6]
        for tr in tracks:
            tr["hist"] = [q for q in tr["hist"] if q[0] >= tr["last"] - 1.0]
        for tr in tracks:
            win = 3.0 / tr["rate"] + 1e-6
            conf = len([x for x in tr["times"] if x >= tr["last"] - win + 1.0 / tr["rate"] - 1e-6]) >= 3 and t - tr["last"] <= win
            # decisions in the current ego frame
            xe, ye = (tr["x"], tr["y"]) if frame_mode == "ego" else world_to_ego(ego, tr["x"], tr["y"])
            in_corr = abs(ye) <= CORRIDOR
            if not in_corr and v > 0 and xe > EGO_FRONT_X:
                h = [q for q in tr["hist"] if q[0] >= tr["last"] - PRED_WIN_S - 1e-6]
                if len(h) >= 3 and h[-1][0] - h[0][0] >= 0.1 - 1e-6:
                    ts = np.array([q[0] for q in h])
                    ys = np.array([q[2] if frame_mode == "ego" else world_to_ego(ego, q[1], q[2])[1] for q in h])
                    vy = float(np.polyfit(ts - ts.mean(), ys, 1)[0])
                    y_pred = ye + vy * (xe - EGO_FRONT_X) / v
                    lo, hi = min(ye, y_pred), max(ye, y_pred)
                    in_corr = lo <= CORRIDOR and hi >= -CORRIDOR
            if conf and in_corr and 0 < xe - EGO_FRONT_X <= stop_d:
                return round(t, 3), born
    return None, born


def tier1_rescore(ep):
    """Published Tier 1 rule (slots at the arm's fastest rate) vs slots at the arm's slowest camera rate."""
    out = {}
    for arm in ARMS:
        d = os.path.join(ep, arm)
        meta = json.load(open(os.path.join(d, "meta.json")))
        kinds = {a: ("person" if meta["scenario"] in ("S1", "S6", "S7", "SFP") else
                     "rider" if meta["scenario"] in ("S2",) else "vehicle") for a in meta["targets"]}
        meta, obs, fp, n_img = metrics.score_arm(d, "det", kinds)
        rates = sorted({c["rate"] for c in meta["cameras"]})
        o = obs["target"]
        gate = metrics.gate_for(meta["scenario"], o[0][6] if o else None)
        r = {}
        for lab, rate in (("fast_slot", max(rates)), ("slow_slot", min(rates))):
            t_c, rng_c, _ = metrics.confirm(o, rate, gate)
            r[lab] = dict(rate_hz=rate, t=t_c, range_m=None if rng_c is None else round(rng_c, 1))
        out[arm] = r
    return out


def main():
    eps = sorted(e for e in glob.glob(os.path.join(NIGHT, "*")) if os.path.exists(os.path.join(e, "metrics.json")))
    res = {}
    for ep in eps:
        name = os.path.basename(ep)
        r = {"tier1": tier1_rescore(ep), "brake": {}}
        for arm in ARMS:
            real = os.path.join(NIGHT, "aeb", name, arm, "outcome.json")
            rb = {"tier2_real": json.load(open(real))["brake_command_t"] if os.path.exists(real) else None}
            for m in ("ego", "world"):
                rb[m], rb[m + "_tracks_born"] = replay_brake(os.path.join(ep, arm), arm, m)
            r["brake"][arm] = rb
        res[name] = r
        print(name, json.dumps(r["brake"]["C_mixed"]), json.dumps(r["brake"]["Cb_mixed_multicrop"]), flush=True)
    json.dump(res, open(os.path.join(NIGHT, "multicrop_rate_check.json"), "w"), indent=1)

    f = lambda x, n=1: "-" if x is None else f"{x:.{n}f}"
    L = ["# Multi-crop rate check (MEASURED, offline on the night-1 recordings; `carla_checks/multicrop_rate_check.py`)", "",
         "C and Cb: same pods, crops and px/deg. Cb's tele crops are taken in turn (10 to 15 Hz), C's run at 30 Hz.", "",
         "## Check 1: Tier 1 range at first confirmation (m), published slot rule vs slots at Cb's crop rate", "",
         "| Cell | C (30 Hz slots) | Cb published (30 Hz slots) | Cb at its crop rate (10 Hz slots) |", "|---|---|---|---|"]
    for n, r in res.items():
        t1 = r["tier1"]
        L.append(f"| {n} | {f(t1['C_mixed']['fast_slot']['range_m'])} | {f(t1['Cb_mixed_multicrop']['fast_slot']['range_m'])} | "
                 f"{f(t1['Cb_mixed_multicrop']['slow_slot']['range_m'])} |")
    L += ["", "## Check 2: Tier 2 brake command time (s): real closed-loop run vs offline replay of run_aeb.py", "",
          "| Cell | C real | C replay ego | C replay world | Cb real | Cb replay ego | Cb replay world |",
          "|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        c, b = r["brake"]["C_mixed"], r["brake"]["Cb_mixed_multicrop"]
        L.append(f"| {n} | {f(c['tier2_real'], 2)} | {f(c['ego'], 2)} | {f(c['world'], 2)} | "
                 f"{f(b['tier2_real'], 2)} | {f(b['ego'], 2)} | {f(b['world'], 2)} |")
    open(os.path.join(NIGHT, "multicrop_rate_check.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(NIGHT, "multicrop_rate_check.md"))


if __name__ == "__main__":
    main()
