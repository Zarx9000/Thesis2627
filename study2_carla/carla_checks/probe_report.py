#!/usr/bin/env python3
"""
probe_report.py -- detection-range probe (A13): where in Autoware's pipeline is each standing target lost?

Input: <run_dir>/perception_eval.jsonl of an SPROBE run (perception_eval_recorder.py with stage topics and point
counts), episode.json (target ids -> nominal range and side). Samples before Autoware's first output are skipped.
Per target (pedestrian left / right kerb, parked car) and nominal range:
    pts          median LiDAR points inside the GT box (0.2-2.5 m above ground)
    <stage>      share of samples in which that stage has an object within 2.0 m (car) / 1.5 m (pedestrian) of the
                 target (ASSUMED gates); stage objects in base_link are moved to map with the logged ego pose
    final        same for the final tracked objects (/perception/object_recognition/objects)
    <stage>+cls  (A14) the same, but the matched object must also carry the target's class (Autoware labels:
                 pedestrian 7; bicycle target 6, motorcycle target 5, either accepted for a rider; car 1-3)
Output: Markdown table on stdout and <run_dir>/probe_report.json. MEASURED.

    python carla_checks/probe_report.py <run_dir> [<run_dir> ...]
"""
import json
import math
import os
import re
import statistics
import sys

SHORT = {"/perception/object_recognition/detection/": ""}
OK_LABELS = {"ped": {7}, "bic": {6, 5}, "mot": {5, 6}, "car": {1, 2, 3}}      # Autoware ObjectClassification labels


def short(topic):
    t = topic.replace("/perception/object_recognition/detection/", "")
    return t.replace("/objects", "").replace("objects", "") or "detection"


def to_map(frame, x, y, ego_map):
    if frame in ("map", "world"):
        return x, y
    ex, ey, eyaw = ego_map                                       # base_link pose in map
    return ex + x * math.cos(eyaw) - y * math.sin(eyaw), ey + x * math.sin(eyaw) + y * math.cos(eyaw)


def report(run):
    ep = json.load(open(os.path.join(run, "episode.json")))
    rows = [json.loads(l) for l in open(os.path.join(run, "perception_eval.jsonl"))]
    rows = [r for r in rows if r.get("ego_map") and (r.get("obj") or r.get("stages"))]
    if not rows:
        return None
    # carla id of each target: match the first record's GT to the episode actor positions
    first = rows[0]
    tid = {}
    for a in ep["actors"]:
        ax, ay = a["tf"][0], a["tf"][1]
        g = min(first["gt"], key=lambda g: math.hypot(g[3] - ax, g[4] - ay))
        if math.hypot(g[3] - ax, g[4] - ay) < 3.0:
            tid[g[0]] = a["id"]
    stages = sorted({s for r in rows for s in r.get("stages", {})})
    acc = {}
    for r in rows:
        for g in r["gt"]:
            name = tid.get(g[0])
            if not name:
                continue
            gx, gy = g[3], -g[4]                                  # map frame
            gate = 1.5 if g[1] == "walker" or name[:3] in ("bic", "mot") else 2.0
            ok = OK_LABELS.get(name[:3], set())
            a = acc.setdefault(name, dict(n=0, pts=[], hits={s: 0 for s in stages + ["final"]}, cls={s: 0 for s in stages + ["final"]}))
            a["n"] += 1
            if str(g[0]) in r.get("pts", {}):
                a["pts"].append(r["pts"][str(g[0])])
            for s in stages:
                fr, objs = r["stages"].get(s, ["base_link", []])
                near = [o[0] for o in objs if math.hypot(*(v - w for v, w in zip(to_map(fr, o[1], o[2], r["ego_map"]), (gx, gy)))) <= gate]
                a["hits"][s] += bool(near)
                a["cls"][s] += any(lab in ok for lab in near)
            near = [o[0] for o in r["obj"] if math.hypot(o[2] - gx, o[3] - gy) <= gate]
            a["hits"]["final"] += bool(near)
            a["cls"]["final"] += any(lab in ok for lab in near)
    def key(n):
        m = re.match(r"(ped|car|bic|mot)_r(\d+)(?:_(\w+))?", n)
        return (m.group(1), int(m.group(2)), m.group(3) or "") if m else (n, 0, "")
    out = dict(run=os.path.basename(run.rstrip("/\\")), samples=len(rows), stages=stages,
               targets={n: dict(samples=a["n"], pts_median=statistics.median(a["pts"]) if a["pts"] else None,
                                found={s: round(h / a["n"], 2) for s, h in a["hits"].items()},
                                found_cls={s: round(h / a["n"], 2) for s, h in a["cls"].items()}) for n, a in sorted(acc.items(), key=lambda kv: key(kv[0]))})
    json.dump(out, open(os.path.join(run, "probe_report.json"), "w"), indent=1)
    return out


def main():
    for run in sys.argv[1:]:
        o = report(run)
        if not o:
            print(run, ": no samples")
            continue
        cols = o["stages"] + ["final"]
        print(f"\n### {o['run']} ({o['samples']} samples)\n")
        print("| Target | LiDAR pts | " + " | ".join(short(c) for c in cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for n, t in o["targets"].items():
            print(f"| {n} | {t['pts_median']} | " + " | ".join(f"{t['found'][c]:.2f} / {t['found_cls'][c]:.2f}" for c in cols) + " |")
        print("\nCells: found / found with the correct class.")


if __name__ == "__main__":
    main()
