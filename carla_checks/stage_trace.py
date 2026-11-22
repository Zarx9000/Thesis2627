#!/usr/bin/env python3
"""
stage_trace.py -- where are road users lost in Autoware's pipeline during a drive? (baseline step 3, 2026-11-22)

From a Tier 3 run's perception_eval.jsonl: for every ground-truth actor of a class within --range m of the ego, per
sample, whether each recorded detection stage and the final output has an object within the gate (1.5 m walkers,
2.0 m vehicles), and whether that object carries the right class. Grouped by bearing sector (front / side / rear)
and range band. MEASURED.

    python carla_checks/stage_trace.py <run_dir> [--kind walker] [--range 40]
"""
import argparse
import json
import math
import os
from collections import defaultdict

LAB_OK = {"walker": {7}, "vehicle": {1, 2, 3, 5, 6}}


def to_map(frame, x, y, ego):
    if frame in ("map", "world"):
        return x, y
    ex, ey, eyaw = ego
    return ex + x * math.cos(eyaw) - y * math.sin(eyaw), ey + x * math.sin(eyaw) + y * math.cos(eyaw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--kind", default="walker")
    ap.add_argument("--range", type=float, default=40.0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.run, "perception_eval.jsonl"))]
    rows = [r for r in rows if r.get("ego_map") and r.get("stages")]
    stages = sorted({s for r in rows for s in r["stages"]})
    short = lambda s: s.replace("/perception/object_recognition/detection/", "").replace("/objects", "") or s
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))   # (sector, band) -> stage -> [n, found, found_cls]
    gate = 1.5 if a.kind == "walker" else 2.0
    for r in rows:
        ex, ey, eyaw = r["ego_map"]
        for g in r["gt"]:
            if g[1] != a.kind:
                continue
            gx, gy = g[3], -g[4]
            dx, dy = gx - ex, gy - ey
            d = math.hypot(dx, dy)
            if d > a.range or d < 1.0:
                continue
            bear = math.degrees(math.atan2(dy, dx) - eyaw)
            bear = (bear + 180) % 360 - 180
            sector = "front" if abs(bear) <= 45 else "rear" if abs(bear) >= 135 else "side"
            band = f"{int(d // 10) * 10}-{int(d // 10) * 10 + 10} m"
            cells = acc[(sector, band)]
            for s in stages:
                fr, objs = r["stages"].get(s, ["base_link", []])
                near = [o[0] for o in objs if math.hypot(*(p - q for p, q in zip(to_map(fr, o[1], o[2], r["ego_map"]), (gx, gy)))) <= gate]
                c = cells[short(s)]
                c[0] += 1; c[1] += bool(near); c[2] += any(l in LAB_OK[a.kind] for l in near)
            near = [o[0] for o in r["obj"] if math.hypot(o[2] - gx, o[3] - gy) <= gate]
            c = cells["FINAL"]
            c[0] += 1; c[1] += bool(near); c[2] += any(l in LAB_OK[a.kind] for l in near)
    keys = ["centerpoint", "clustering/clusters", "clustering/camera_lidar_fusion", "FINAL"]
    keys = [k for k in keys if any(k in c for c in acc.values())]
    print(f"{a.kind} within {a.range:.0f} m, {len(rows)} samples; cells: found / found with the right class (n samples)")
    print("| sector | range | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for (sec, band) in sorted(acc, key=lambda k: (["front", "side", "rear"].index(k[0]), int(k[1].split("-")[0]))):
        c = acc[(sec, band)]
        n = c["FINAL"][0]
        print(f"| {sec} | {band} | " + " | ".join(f"{c[k][1] / n:.2f} / {c[k][2] / n:.2f}" if k in c and n else "-" for k in keys) + f" | (n={n})")


if __name__ == "__main__":
    main()
