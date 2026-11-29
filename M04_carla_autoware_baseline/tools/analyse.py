#!/usr/bin/env python3
"""Collect all run summaries into results/summary.csv and results/results.md.

Usage: python3 tools/analyse.py [results dir]
All numbers written are MEASURED in this simulation setup.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/aw/baseline/results")
KINDS = ["collision_vehicle", "collision_pedestrian", "collision_static", "red_light"]


def mean_ci(xs):
    """Mean and 95% normal-approximation half-width (small n: indicative only)."""
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def main():
    rows = []
    for s in sorted((R / "raw").glob("*/summary.json")):
        cfg_p = s.parent / "config.json"
        if not cfg_p.exists():
            continue
        cfg = json.loads(cfg_p.read_text())
        res = json.loads(s.read_text())
        traffic = s.parent.name.split("_")[2] if s.parent.name.count("_") >= 3 else "?"
        row = dict(id=cfg["id"], mode=cfg["mode"], route=cfg["route"], traffic=traffic,
                   seed=cfg["seed"], vehicles=cfg["vehicles"], walkers=cfg["walkers"],
                   outcome=res.get("outcome"), route_completion=res.get("route_completion"),
                   infraction_score=res.get("infraction_score"), driving_score=res.get("driving_score"),
                   km=res.get("km_driven"), sim_s=res.get("sim_duration_s"), wall_s=res.get("wall_duration_s"),
                   rtf=res.get("real_time_factor"), vram_peak_mib=res.get("vram_peak_mib"))
        for k in KINDS:
            row[k] = res.get("infractions", {}).get(k, 0)
        row["lane_invasion"] = res.get("infractions", {}).get("lane_invasion", 0)
        row["mrm"] = res.get("infractions", {}).get("mrm", 0)
        rows.append(row)
    if not rows:
        print("no runs")
        return
    with open(R / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["mode"], r["traffic"])].append(r)
    L = ["# Baseline results", "",
         "All values MEASURED in CARLA 0.9.16 Town01 with Autoware 0.52 (see README for setup",
         "and deviations). DS = route completion x infraction score (CARLA Leaderboard rule).",
         "Collisions per km = collisions / km driven. 95% CI by normal approximation, indicative only.", "",
         "| mode | traffic | runs | arrived | RC mean | DS mean (95% CI) | collisions/km | red lights/km | MRM | RTF | VRAM peak MiB |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (mode, traffic), rs in sorted(groups.items()):
        km = sum(r["km"] or 0 for r in rs)
        col = sum(r["collision_vehicle"] + r["collision_pedestrian"] + r["collision_static"] for r in rs)
        red = sum(r["red_light"] for r in rs)
        ds_m, ds_ci = mean_ci([r["driving_score"] or 0 for r in rs])
        rc_m, _ = mean_ci([r["route_completion"] or 0 for r in rs])
        rtf = [r["rtf"] for r in rs if r["rtf"]]
        vr = [r["vram_peak_mib"] for r in rs if r["vram_peak_mib"]]
        L.append(f"| {mode} | {traffic} | {len(rs)} | {sum(r['outcome'] == 'arrived' for r in rs)} | "
                 f"{rc_m:.3f} | {ds_m:.3f} (+-{ds_ci:.3f}) | {col / km if km else float('nan'):.2f} | "
                 f"{red / km if km else float('nan'):.2f} | {sum(r['mrm'] for r in rs)} | "
                 f"{sum(rtf) / len(rtf) if rtf else float('nan'):.3f} | {max(vr) if vr else float('nan'):.0f} |")
    L += ["", "## Outcomes", ""]
    oc = defaultdict(int)
    for r in rows:
        oc[(r["mode"], r["outcome"])] += 1
    for (mode, o), n in sorted(oc.items()):
        L.append(f"- {mode}: {o} x{n}")
    (R / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
