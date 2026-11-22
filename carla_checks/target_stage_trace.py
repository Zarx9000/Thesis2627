#!/usr/bin/env python3
"""
target_stage_trace.py -- when does the scenario target first appear in each perception stage? MEASURED, 10 Hz.

baseline_summary.py reads the final output from perception_eval.jsonl, which is sampled at 2 Hz, so its "first in
output" is quantised to 0.5 s. This tool uses the demo recorder's per-message records (header stamps, sim time):
  rois.jsonl          YOLOX boxes per camera (REF only)
  stage_lidar.jsonl   CenterPoint objects, base_link
  stage_fusion.jsonl  camera-LiDAR fusion objects (roi_cluster_fusion + shape estimation), base_link (REF only)
  objects.jsonl       final tracked + predicted objects, map
Target ground truth: perception_eval.jsonl gt rows (2 Hz), interpolated linearly (straight, constant-speed paths).

    python carla_checks/target_stage_trace.py <run dir> [<run dir> ...] [--gate 2.0] [--rows]
"""
import json
import math
import os
import sys

RAW = "D:/Uni/Node_Placement_Study/carla_autoware/results/raw"
FRONT = 3.658  # ego front ahead of base_link, MEASURED (scenarios.py)


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def target_track(run):
    ep = json.load(open(os.path.join(run, "episode.json")))
    tgt = next(a for a in ep["actors"] if a["id"] == "target")
    start = tgt["tf"] if "tf" in tgt else tgt["path"][0]
    rows = jl(os.path.join(run, "perception_eval.jsonl"))
    gid = None
    for r in rows:
        for g in r["gt"]:
            if math.hypot(g[3] - start[0], g[4] - start[1]) < 3.0:
                gid = g[0]
                break
        if gid is not None:
            break
    tr = [(r["t"], g[3], -g[4]) for r in rows for g in r["gt"] if g[0] == gid]
    return tgt, tr


def interp(tr, t):
    for (t0, x0, y0), (t1, x1, y1) in zip(tr, tr[1:]):
        if t0 <= t <= t1:
            a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
    return None


def ego_at(ego, t):
    best = min(ego, key=lambda e: abs(e["t"] - t))
    return best if abs(best["t"] - t) < 0.06 else None


def to_map(e, bx, by):
    c, s = math.cos(e["yaw"]), math.sin(e["yaw"])
    return e["x"] + c * bx - s * by, e["y"] + s * bx + c * by


def first_in_stages(run, gate=2.0):
    """{stage: (t after trigger [s], target distance to ego front [m])} for centerpoint / fusion / final, 10 Hz."""
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        trace(run, gate, False)
    out = {}
    for line in buf.getvalue().splitlines():
        if line.startswith("- first ") and "after trigger" in line:
            k = line[8:].split(":")[0]
            rel = float(line.rsplit("(", 1)[1].split(" s after")[0])
            d = float(line.split("trigger, ")[1].split(" m from")[0])
            out[k] = (round(rel, 2), d)
    return out


def trace(run, gate, show_rows):
    name = os.path.basename(run.rstrip("/"))
    rec = os.path.join(run, "rec")
    tgt, tr = target_track(run)
    ev = jl(os.path.join(run, "events.jsonl"))
    trig = next((e["sim_time"] for e in ev if e.get("type") == "episode_trigger"), None)
    hit = next((e["sim_time"] for e in ev if e.get("type") == "episode_target_hit"), None)
    ego = jl(os.path.join(rec, "ego.jsonl"))
    t_end = hit if hit else (trig + 8.0 if trig else None)
    print(f"\n## {name}: target {tgt['bp']}, trigger {trig} s, hit {hit} (sim time; gate {gate} m)")
    if trig is None:
        return
    lo, hi = trig - 0.5, t_end + 0.3
    first = {}
    rows = {}

    def mark(stage, t, info):
        rows.setdefault(round(t, 2), {})[stage] = info
        if info and stage not in first:
            first[stage] = t

    for r in jl(os.path.join(rec, "stage_lidar.jsonl")) + [dict(r, _s="fusion") for r in jl(os.path.join(rec, "stage_fusion.jsonl"))]:
        t = r["t"]
        if not lo <= t <= hi:
            continue
        g = interp(tr, t); e = ego_at(ego, t)
        if g is None or e is None:
            continue
        hits = []
        for o in r["objects"]:
            mx, my = to_map(e, o[0], o[1])
            d = math.hypot(mx - g[0], my - g[1])
            if d <= gate:
                hits.append(f"{o[-1]}@{d:.1f}")
        mark(r.get("_s", "centerpoint"), t, ",".join(hits))
    for r in jl(os.path.join(rec, "objects.jsonl")):
        t = r["t"]
        if not lo <= t <= hi:
            continue
        g = interp(tr, t)
        if g is None:
            continue
        hits = [f"{o['label']}@{math.hypot(o['x'] - g[0], o['y'] - g[1]):.1f}" for o in r["objects"]
                if math.hypot(o["x"] - g[0], o["y"] - g[1]) <= gate]
        mark("final", t, ",".join(hits))
    # YOLOX: any box with a VRU / vehicle label in any camera (no geometry check; listed for timing context)
    vru = {"person", "pedestrian", "bicycle", "motorcycle", "motorbike"}
    for r in jl(os.path.join(rec, "rois.jsonl")):
        t = r["t"]
        if not lo <= t <= hi:
            continue
        labs = [f"c{r['cam']}:{b[4]}" for b in r["boxes"] if b[4] in vru]
        if labs:
            rows.setdefault(round(t, 2), {}).setdefault("yolox_vru", "")
            rows[round(t, 2)]["yolox_vru"] += " ".join(labs) + " "
            first.setdefault("yolox_vru (any cam)", t)

    def where(t):
        g = interp(tr, t); e = ego_at(ego, t)
        if g is None or e is None:
            return "-"
        fx, fy = e["x"] + FRONT * math.cos(e["yaw"]), e["y"] + FRONT * math.sin(e["yaw"])
        return f"{t - trig:+.2f} s after trigger, {math.hypot(g[0] - fx, g[1] - fy):.1f} m from ego front, ego {e['v']:.1f} m/s"

    for k in ("yolox_vru (any cam)", "centerpoint", "fusion", "final"):
        print(f"- first {k}: " + (f"t {first[k]:.2f} ({where(first[k])})" if k in first else "never"))
    if show_rows:
        print("\n| t | centerpoint | fusion | final | yolox VRU boxes |\n|---|---|---|---|---|")
        for t in sorted(rows):
            r = rows[t]
            print(f"| {t:.2f} | {r.get('centerpoint', '')} | {r.get('fusion', '')} | {r.get('final', '')} | {r.get('yolox_vru', '').strip()} |")


def main():
    args = sys.argv[1:]
    gate = 2.0
    if "--gate" in args:
        i = args.index("--gate"); gate = float(args[i + 1]); del args[i:i + 2]
    rows = "--rows" in args
    args = [a for a in args if a != "--rows"]
    for a in args:
        trace(a if os.path.isdir(a) else os.path.join(RAW, a), gate, rows)


if __name__ == "__main__":
    main()
