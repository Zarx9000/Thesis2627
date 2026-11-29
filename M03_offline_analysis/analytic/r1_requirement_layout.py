#!/usr/bin/env python3
"""
r1_requirement_layout.py -- From perception requirements to the smallest node layout.

Requirement sets (sensor_configs.yaml, `requirements:`; all ASSUMED) give, per sector around the
car, the range at which a standing pedestrian must be detected. For a 256 px node the range of a
lens follows from the MEASURED recall curve of the node-realistic detector (YOLO11n int8):

    range(lens) = H_ped * f / h_req,      f = 128 / tan(HFOV / 2)

with h_req = pixels at 90 % of the plateau recall (single-frame criterion) or at 50 % (relies on
several frames). A narrow lens reaches far but cannot see a nearby pedestrian in full:

    full body in view from  r_min(lens) = H_ped / (2 tan(VFOV / 2))

So each sector gets a chain of lens tiers from the lens catalogue: the widest lens that reaches
the required range, then the widest lens that reaches r_min of the previous one, until the
near limit is covered. Per lens the sectors are added up and the node count is
ceil(overlap * total angle / HFOV), overlap = 1 (bare minimum) or 2 (every direction seen twice,
which is what the graceful-degradation result needs).

The layouts are written to configs/generated_layouts.yaml so that every other script (wiring,
cost, bandwidth, simulator) evaluates them like the hand-made configurations.

    python M03_offline_analysis/analytic/r1_requirement_layout.py
"""
import math
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

NODE_PX = 256


def lens_range(hfov, h_req, H):
    return H * cm.focal_px(NODE_PX, hfov) / h_req


def lens_rmin(hfov, H):
    return H / (2 * math.tan(math.radians(hfov) / 2))         # square 256x256 node: VFOV = HFOV


def tiers_for(R, near_min, h_req, H, lenses):
    """Chain of lenses (deg) covering near_min .. R. Returns list of (hfov, covers_from_m, covers_to_m) or None."""
    chain, need = [], R
    for _ in range(8):
        ok = [l for l in lenses if lens_range(l, h_req, H) >= need]
        if not ok:
            return None
        lens = max(ok)                                        # widest lens that still reaches
        chain.append((lens, lens_rmin(lens, H), need))
        if lens_rmin(lens, H) <= near_min:
            return chain
        need = lens_rmin(lens, H)
    return None


def solve(req, h_req, overlap, lenses):
    H = cm.C("ped_height_m")
    v = req["speed_kmh"] / 3.6
    stop = cm.stopping_distance(v) + v * cm.C("confirm_frames") / cm.C("node_fps")
    per_lens, detail = {}, []
    for s in req["sectors"]:
        R = stop if s["range"] == "stopping" else float(s["range"])
        width = s["yaw_to"] - s["yaw_from"]
        chain = tiers_for(R, req["near_min"], h_req, H, lenses)
        if chain is None:
            return None
        for lens, lo, hi in chain:
            per_lens.setdefault(lens, []).append((s["yaw_from"], s["yaw_to"]))
        detail.append(dict(sector=s["name"], width_deg=width, range_m=R, lenses=" + ".join(f"{l:g}" for l, _, _ in chain)))
    counts = {}
    for lens, arcs in per_lens.items():                       # rounded up per sector, so no sector is left with a gap
        per_arc = [(a, b, math.ceil(overlap * (b - a) / lens - 1e-9)) for a, b in arcs]
        counts[lens] = (sum(k for _, _, k in per_arc), per_arc)
    return counts, detail


def to_config(name, desc, counts, radars):
    """sensor_types and one configuration entry for generated_layouts.yaml."""
    types, sensors = {}, []
    for lens, (n, arcs) in sorted(counts.items()):
        t = f"lens_{str(lens).replace('.', '_')}"
        types[t] = {"hfov": float(lens)}
        for i, (a, b, k) in enumerate(sorted(arcs)):
            sensors.append({"type": t, "name": f"{t}_s{i}", "arc": {"count": int(k), "z": 0.9 if lens >= 45 else 1.4,
                                                                     "yaw_from": a, "yaw_to": b}})
    for i, pose in enumerate(radars or []):
        sensors.append({"type": "radar_lr", "name": f"RADAR_{i}", "pose": list(pose)})
    return types, {name: {"description": desc, "central": "cpu", "sensors": sensors}}


def main():
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    m = cm.detect_model("person")
    H = cm.C("ped_height_m")
    lenses = cfg["lens_catalogue_deg"]
    print(f"node recall curve (MEASURED, {m['source']}, YOLO11n int8): h50 = {m['h50']:.1f} px, h90 = {m['h90']:.1f} px")
    cat = pd.DataFrame([dict(lens_deg=l, f_px=cm.focal_px(NODE_PX, l), range_h90_m=lens_range(l, m["h90"], H),
                             range_h50_m=lens_range(l, m["h50"], H), full_body_from_m=lens_rmin(l, H)) for l in lenses])
    print("Lens catalogue for a 256x256 node (pedestrian 1.75 m):")
    print(cat.round(1).to_string(index=False))

    # Does the conventional 6-camera rig meet the same requirements, judged by the same rule with its own curve?
    mc = cm.detect_model("person", node=False)
    v50 = 50 / 3.6
    stop = cm.stopping_distance(v50) + v50 * cm.C("confirm_frames") / cm.C("node_fps")
    chk = []
    for sector, need, cam, hf in (("forward", stop, "CAM_FRONT, 64.6 deg", 64.6), ("front-left / right", 20.0, "side cameras, 64.6 deg", 64.6),
                                  ("rear", 15.0, "CAM_BACK, 89.3 deg", 89.3)):
        f = cm.focal_px(1280, hf)
        chk.append(dict(sector=sector, required_m=need, camera=cam, range_h90_m=H * f / mc["h90"], range_h50_m=H * f / mc["h50"],
                        meets_h90=H * f / mc["h90"] >= need, meets_h50=H * f / mc["h50"] >= need))
    chk = pd.DataFrame(chk)
    chk.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "r1_conventional_rig_check.csv"), index=False)
    print(f"Conventional 6-camera rig against urban_50 (YOLO11n float32 at 1280 px: h50 = {mc['h50']:.1f} px, h90 = {mc['h90']:.1f} px):")
    print(chk.round(1).to_string(index=False))

    gen_types, gen_cfgs, rows = {}, {}, []
    for rname, req in cfg["requirements"].items():
        print(f"\n=== {rname}: {req['description']}")
        for crit, h_req in (("h90", m["h90"]), ("h50", m["h50"])):
            for overlap in (1, 2):
                res = solve(req, h_req, overlap, lenses)
                if res is None:
                    print(f"  {crit}, {overlap}x: no lens in the catalogue reaches the required range")
                    continue
                counts, detail = res
                n = sum(c for c, _ in counts.values())
                if crit == "h90" and overlap == 1:
                    print(pd.DataFrame(detail).round(1).to_string(index=False))
                mix = ", ".join(f"{c} x {l:g} deg" for l, (c, _) in sorted(counts.items()))
                print(f"  criterion {crit}, overlap {overlap}x: {n} nodes ({mix})")
                cname = f"{rname}_{crit}_{overlap}x"
                t, c = to_config(cname, f"generated: {req['description']}; {crit}, {overlap}x overlap", counts, req.get("radars"))
                gen_types.update(t)
                gen_cfgs.update(c)
                rows.append(dict(requirement=rname, criterion=crit, overlap=overlap, nodes=n, radars=len(req.get("radars", [])), mix=mix,
                                 config=cname))
    with open(cm.GENERATED, "w", encoding="utf-8") as f:
        f.write("# Written by analytic/r1_requirement_layout.py. Do not edit by hand.\n")
        yaml.safe_dump({"sensor_types": gen_types, "configurations": gen_cfgs}, f, sort_keys=False)

    # cost, power, bandwidth of each generated layout vs the conventional systems
    cfg = cm.load()
    from h7_cost_power import rig_cost, rig_power, totals
    from h3_bandwidth_compute import bus_rate
    for r in rows:
        tot = totals(cfg, r["config"])
        S = cm.expand(cfg, r["config"])
        r.update(total_cost_usd=tot["total_cost"], total_power_w=tot["total_power"], mbit_s=sum(bus_rate(s) for s in S) / 1e6,
                 t1s_segments=math.ceil(r["nodes"] / cm.C("t1s_max_nodes")))
    df = pd.DataFrame(rows)
    df.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "r1_requirement_layout.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print("\nGenerated layouts (unit prices and powers ASSUMED, see constants.yaml):")
    print(df.drop(columns=["config"]).round(1).to_string(index=False))

    ref = [("6 cameras + GPU central", totals(cfg, "cameras_only_6")), ("full rig (6 cam, LiDAR, 5 radar) + GPU central", totals(cfg, "nuscenes_rig"))]
    print("\nConventional references (nominal):")
    for name, t in ref:
        S = cm.expand(cfg, t["config"])
        print(f"  {name}: {t['n_sensors']} sensors, {t['total_cost']:.0f} USD, {t['total_power']:.0f} W, {sum(bus_rate(s) for s in S) / 1e6:.0f} Mbit/s")
    per_node = cm.C("node_cost_usd") + cm.C("cable_t1s_usd_m") + cm.C("link_t1s_phy_usd")
    print("\nBreak-even against the required node count (cameras alone, h90):")
    for case, rw, nw in (("nominal", "value", "value"), ("prices favour nodes", "high", "low"), ("prices favour rig", "low", "high")):
        for rig_name, kw in (("6 cameras", dict(lidar=False, radars=0)), ("full rig", {})):
            nstar = (rig_cost(rw, **kw) - cm.C("central_cpu_cost_usd", nw)) / (cm.C("node_cost_usd", nw) + per_node - cm.C("node_cost_usd"))
            need = {o: df[(df.requirement == "urban_50") & (df.criterion == "h90") & (df.overlap == o)].nodes.iloc[0] for o in (1, 2)}
            price = (rig_cost(rw, **kw) - cm.C("central_cpu_cost_usd", nw)) / need[2] - (per_node - cm.C("node_cost_usd"))
            print(f"  {case:20s} vs {rig_name:9s}: break-even N* = {nstar:5.1f}; needed {need[1]} (1x) / {need[2]} (2x) -> "
                  f"{'cheaper' if need[2] < nstar else 'cheaper only at 1x' if need[1] < nstar else 'more expensive'}; "
                  f"node price for parity at 2x: {price:.0f} USD")


if __name__ == "__main__":
    main()
