#!/usr/bin/env python3
"""
baseline_summary.py -- REF baseline night (plan 2026-11-22): per test cell REF-real against NOCAM. MEASURED.

Per run: outcome, collisions with the scenario target (events.jsonl), MRM events (runner.log), first sample in which
Autoware's final output has the target within the gate (1.5 m walker / 2.0 m vehicle) and with the right class, as
simulated time after the episode trigger and as ego-front distance to the target, real-time factor. Then the per-run
WP0 table (wp0_perception_eval.py: found / right class per L1 range band).

    python carla_checks/baseline_summary.py <night name> <run prefix>
"""
import ast
import json
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import target_stage_trace  # noqa: E402

RAW = "D:/Uni/Node_Placement_Study/carla_autoware/results/raw"
OK = {"walker": {7}, "vehicle": {1, 2, 3, 5, 6}}
FRONT = 3.658                      # ego front bumper ahead of base_link (rear axle), MEASURED (scenarios.py)


def events(run):
    out = []
    p = os.path.join(run, "runner.log")
    if os.path.exists(p):
        for line in open(p, errors="ignore"):
            if "event: {" in line:
                try:
                    out.append(ast.literal_eval(line.split("event: ", 1)[1].strip()))
                except (ValueError, SyntaxError):
                    pass
    return out


def first_detection(run):
    ep = json.load(open(os.path.join(run, "episode.json")))
    tgt = next((a for a in ep["actors"] if a["id"] == "target"), None)
    rows = [json.loads(l) for l in open(os.path.join(run, "perception_eval.jsonl"))]
    trig = next((e["sim_time"] for e in events(run) if e.get("type") == "episode_trigger" and e.get("actor") == "target"), None)
    if tgt is None or not rows:
        return None
    start = tgt["tf"] if "tf" in tgt else tgt["path"][0]
    gid = None
    for r in rows:
        for g in r["gt"]:
            if math.hypot(g[3] - start[0], g[4] - start[1]) < 3.0:
                gid = g[0]
                break
        if gid is not None:
            break
    res = dict(trigger_t=trig, found=None, cls=None)
    kind = "walker" if tgt["kind"] == "walker" else "vehicle"
    gate = 1.5 if kind == "walker" else 2.0
    for r in rows:
        if not r.get("ego_map"):
            continue
        g = next((g for g in r["gt"] if g[0] == gid), None)
        if g is None:
            continue
        gx, gy = g[3], -g[4]
        near = [o[0] for o in r["obj"] if math.hypot(o[2] - gx, o[3] - gy) <= gate]
        ex, ey, eyaw = r["ego_map"]
        fx, fy = ex + FRONT * math.cos(eyaw), ey + FRONT * math.sin(eyaw)
        d = round(math.hypot(gx - fx, gy - fy), 1)
        rel = None if trig is None else round(r["t"] - trig, 2)
        if near and res["found"] is None:
            res["found"] = dict(t_after_trigger=rel, ego_front_dist_m=d)
        if any(l in OK[kind] for l in near) and res["cls"] is None:
            res["cls"] = dict(t_after_trigger=rel, ego_front_dist_m=d)
    return res


def main():
    name, prefix = sys.argv[1], sys.argv[2]
    runs = sorted(d for d in os.listdir(RAW) if d.startswith(prefix + "_"))
    print(f"# {name}: REF baseline against NOCAM (MEASURED, one run per cell)\n")
    print("Target timing columns: 'first in output' and 'with right class' come from perception_eval.jsonl (2 Hz, so"
          " quantised to 0.5 s); 'CenterPoint / final at 10 Hz' come from the demo recorder (target_stage_trace.py)"
          " and are the ones to compare between arms.\n")
    print("| run | outcome | Autoware process died | target hit | collisions with | MRM events | target first in output (s after trigger / m) | with right class | CenterPoint at 10 Hz (s / m) | final at 10 Hz (s / m) | RTF |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        run = os.path.join(RAW, r)
        if not os.path.exists(os.path.join(run, "summary.json")):
            print(f"| {r} | not finished | | | | | | | |")
            continue
        s = json.load(open(os.path.join(run, "summary.json")))
        ev = events(run)
        hit = s.get("outcome") == "target_hit"
        coll = sorted({e.get("other_type", "?") for e in ev if e.get("type") == "collision" and e.get("impulse", 0) > 0})
        mrm = sum(1 for e in ev if e.get("type") == "mrm")
        alog = os.path.join(run, "autoware.log")
        died = sorted({l.split("cmd '")[1].split("__node:=")[1].split(" ")[0] if "__node:=" in l else "process"
                       for l in open(alog, errors="ignore") if "process has died" in l}) if os.path.exists(alog) else []
        try:
            fd = first_detection(run)
        except (OSError, KeyError, StopIteration):
            fd = None
        f = lambda x: "-" if not x else f"{x['t_after_trigger']} / {x['ego_front_dist_m']}"
        try:
            st = target_stage_trace.first_in_stages(run) if os.path.exists(os.path.join(run, "rec", "objects.jsonl")) else {}
        except (OSError, KeyError, StopIteration, ValueError):
            st = {}
        g = lambda k: f"{st[k][0]} / {st[k][1]}" if k in st else "-"
        print(f"| {r} | {s.get('outcome')} | {', '.join(died) or 'no'} | {'yes' if hit else 'no'} | {', '.join(coll) or '-'} | {mrm} | {f(fd and fd['found'])} | {f(fd and fd['cls'])} | {g('centerpoint')} | {g('final')} | {s.get('real_time_factor')} |")
    print("\n## Autoware output against ground truth per L1 range band (wp0_perception_eval.py)\n")
    sys.stdout.flush()
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "wp0_perception_eval.py")] +
                   [os.path.join(RAW, r) for r in runs if os.path.exists(os.path.join(RAW, r, "perception_eval.jsonl"))])


if __name__ == "__main__":
    main()
