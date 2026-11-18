#!/usr/bin/env python3
"""
density_profiles.py -- Where should the pixels go? Equal-budget pixel-density profiles (Phase 2.5).

Fixed for every profile (so only the distribution changes):
  * the 7 pod positions of proposal C (windscreen bay, front bumper corners, under the mirrors, front bumper,
    tailgate) and its 7 near-field wide nodes (120 deg modules, near-field pitch);
  * the budget: the same number of range nodes as C (18), all at 30 Hz, so the same inferences per second
    (equal node count and equal inference budget coincide here).

The 360 deg around the car is split into 8 sectors of 45 deg; each sector is served by the pod that faces it
(front: windscreen; front-left / left: left bumper corner; rear-left: left mirror; rear: tailgate; mirrored
on the right). Per sector a tier is chosen from the catalogue crops:
    none (wide nodes only, 2.1 px/deg), mid (8.0), tele (17.0), tele2 (33.9)
with the node count of a 45 deg fan at 20 % seam overlap (placement.fan). A profile gives a relative px/deg
wish per sector; allocate() scales it to the budget, rounds each sector to the nearest tier (log scale) and
repairs the total to fit the budget.

Profiles: uniform, front-weighted, side-weighted, rear-weighted, requirement-driven (the h90 envelope of
results/requirement_envelope.csv, max per sector), nuScenes-like (the REF rig's own px/deg per sector).

Every profile is scored with placement_check.evaluate and reported next to REF_nuscenes and as a difference.
Outputs: results/density_allocation.csv, results/density_summary.csv.
    python many_nodes_study/placement_study/scripts/density_profiles.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import placement as P                                         # noqa: E402

SECTORS = [  # name, centre azimuth (deg), pod zone, pod yaw
    ("F", 0.0, "windscreen_top_in", 0.0), ("FL", 45.0, "front_corner_l", 80.0), ("L", 90.0, "front_corner_l", 80.0),
    ("RL", 135.0, "mirror_l", 120.0), ("R", 180.0, "rear_top", 180.0), ("RR", -135.0, "mirror_r", -120.0),
    ("Rt", -90.0, "front_corner_r", -80.0), ("FR", -45.0, "front_corner_r", -80.0)]
BUDGET = 18
OVERLAP = 0.20


def requirement_wish():
    env = pd.read_csv(pp.out("requirement_envelope.csv"))
    out = []
    for name, c, *_ in SECTORS:
        d = (env.az_bin - c + 180) % 360 - 180
        sel = env[np.abs(d) <= 22.5]
        out.append(float(sel.px_per_deg_h90.max()) if len(sel) else 0.0)
    return out


def nuscenes_wish():
    prof = pd.read_csv(pp.out("check_profiles.csv"))
    ref = prof[prof.proposal == "REF_nuscenes"]
    out = []
    for name, c, *_ in SECTORS:
        d = (ref.azimuth_deg - c + 180) % 360 - 180
        out.append(float(ref[np.abs(d) <= 22.5].px_per_deg.mean()))
    return out


def profiles():
    return {
        "uniform": [1, 1, 1, 1, 1, 1, 1, 1],
        "front_weighted": [3, 2, 1, 1, 1, 1, 1, 2],
        "side_weighted": [2, 1, 3, 1, 1, 1, 3, 1],
        "rear_weighted": [2, 1, 1, 2, 3, 2, 1, 1],
        "requirement_driven": requirement_wish(),
        "nuscenes_like": nuscenes_wish(),
    }


def sector_cost(T):
    opts = [("none", None, 0, 2.1)]
    for k in ("mid", "tele", "tele2"):
        t = T[k]
        n = len(P.fan(t, 0.0, 45.0, OVERLAP))
        opts.append((k, t, n, t.px_per_deg))
    return opts


def allocate(wish, T, budget=BUDGET):
    """Shape-preserving allocation.
    1. Scale the profile so that its ideal continuous node cost equals the budget:
       nodes(sector) ~ 45 deg * px/deg / (256 px * (1 - overlap)).
    2. Per sector take the tier closest to the scaled target on a log scale (none = wide nodes only).
    3. Repair: while over budget, downgrade the most over-served sector; while an upgrade fits, upgrade the most
       under-served one."""
    opts = sector_cost(T)
    w = np.maximum(np.asarray(wish, float), 1e-6)
    k = budget * 256 * (1 - OVERLAP) / (45.0 * w.sum())
    target = k * w
    level = [int(np.argmin([abs(math.log(o[3] / t)) for o in opts])) for t in target]
    cost = lambda lv: sum(opts[i][2] for i in lv)          # noqa: E731
    while cost(level) > budget:
        i = max((j for j in range(len(level)) if level[j] > 0), key=lambda j: opts[level[j]][3] / target[j])
        level[i] -= 1
    while True:
        cand = [j for j in range(len(level)) if level[j] + 1 < len(opts)
                and cost(level) - opts[level[j]][2] + opts[level[j] + 1][2] <= budget]
        if not cand:
            break
        j = min(cand, key=lambda j: opts[level[j]][3] / target[j])
        level[j] += 1
    return [opts[i] for i in level]


def build(car, T, choice, tag):
    """Pods of C with the profile's range fans; near-field wide nodes as in C."""
    nf = {"windscreen_top_in": [(T["wide_full"], 0.0, -15.0)], "front_corner_l": [(T["wide_full"], -30.0, None)],
          "front_corner_r": [(T["wide_full"], 30.0, None)], "mirror_l": [(T["wide_full"], 0.0, None)],
          "mirror_r": [(T["wide_full"], 0.0, None)], "rear_top": [(T["wide_full"], 0.0, None)]}
    yaw = {z: y for _, _, z, y in SECTORS}
    specs = {z: list(v) for z, v in nf.items()}
    for (name, c, zone, pyaw), (k, t, n, _) in zip(SECTORS, choice):
        if t is not None:
            specs[zone] += P.fan(t, c - pyaw, 45.0, OVERLAP)
    pods = [P.build_pod(car, f"{tag}_{z}", z, yaw[z], s, per_row=(1 if z.startswith("mirror") else 4)) for z, s in specs.items()]
    pods.append(P.build_pod(car, f"{tag}_front", "front_bumper", 0.0, [(T["wide_full"], 0.0, None)]))
    return pods


BUDGETS = (18, 28)    # range nodes: C's 18, and 28 (about C90's range nodes)


def density_proposals(car, budgets=BUDGETS):
    T = P.tiers()
    out, rows = {}, []
    for b in budgets:
        for pname, wish in profiles().items():
            ch = allocate(wish, T, b)
            rows += [dict(budget=b, profile=pname, sector=s[0], centre_deg=s[1], pod_zone=s[2], wish=w, tier=c[0], nodes=c[2],
                          px_per_deg=c[3]) for s, w, c in zip(SECTORS, wish, ch)]
            out[f"D{b}_{pname}"] = build(car, T, ch, f"D{b}_{pname[:3]}")
    return out, pd.DataFrame(rows)


def main():
    import common as cm
    import placement_check as K
    car = P.Car()
    req = pd.read_csv(pp.out("requirement_points.csv"))
    models = {}
    for cls, base in (("person", "person"), ("vehicle", "vehicle"), ("motorcycle", "person")):
        models[(cls, False)] = cm.detect_model(base)
        models[(cls, True)] = cm.detect_model(base, node=False)
    import proposals as Q
    props, alloc = density_proposals(car)
    alloc.round(2).to_csv(pp.out("density_allocation.csv"), index=False)
    print(alloc.pivot(index=["budget", "profile"], columns="sector", values="tier")[[s[0] for s in SECTORS]].to_string())
    base = {"REF_nuscenes": Q.nuscenes_ref(car), "C_mixed": Q.prop_C(car, P.tiers())}
    S = []
    for name, pods in {**base, **props}.items():
        s = K.evaluate(name, pods, car, req, models, car.surf)[0]
        S.append({k: v for k, v in s.items() if not k.startswith("_")})
    S = pd.DataFrame(S).set_index("proposal")
    cols = [c for c in S.columns if "|" in c and not c.startswith(("near_field", "blind_spot"))]
    S["mean_h50"] = S[[c for c in cols if c.endswith("h50")]].mean(axis=1)
    S["mean_h90"] = S[[c for c in cols if c.endswith("h90")]].mean(axis=1)
    for c in cols + ["mean_h50", "mean_h90"]:
        S[f"d_{c}"] = S[c] - S.loc["REF_nuscenes", c]
    S.round(3).to_csv(pp.out("density_summary.csv"))
    show = ["nodes", "mean_h50", "d_mean_h50", "mean_h90", "d_mean_h90", "junction_departure|vehicle|h90", "rear_adjacent_lane|motorcycle|h90",
            "vru_crossing|person|h90", "turn_across_path|vehicle|h90", "near_field|person|h50"]
    pd.set_option("display.width", 250)
    print(S[show].round(2).to_string())


if __name__ == "__main__":
    main()
