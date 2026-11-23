#!/usr/bin/env python3
"""
night1_summary.py -- the first night's results in one Markdown file, carla_checks/runs/night1/night1_summary.md (MEASURED).

Tier 3 / WP0 (Autoware scenario episodes, carla_autoware/results/raw/n1_*): per run the outcome, collisions, and the
target timeline from perception_eval.jsonl + events.jsonl:
    trigger_t          the scenario actor started (bridge event)
    first_obj_t        first Autoware object within 2.0 m (vehicle) / 1.5 m (walker) of the target (ASSUMED gates)
    first_cls_t        first such object with the right class (pedestrian for walkers, bicycle/motorcycle for cycles,
                       car/truck/bus for cars)
    obj_range_m        ego-front distance to the target at first_obj_t
    min_gap_m          minimum ego-front to target-centre distance (approximate, 0.5 s samples)
    v_at_min_kmh       ego speed at that moment
Tier 2: outcome.json per cell and arm. Tier 1: metrics.json per episode (first confirmation per arm).
Validity: Autoware processes that died ('process has died' in autoware.log; empty_objects_publisher in gt mode is
stopped on purpose), CARLA crashes (carla_crashed.json).
"""
import glob
import json
import math
import os
import re

from paths import STUDY as ROOT  # noqa: E402
RAW = f"{ROOT}/carla_autoware/results/raw"
RUNS = f"{ROOT}/carla_checks/runs"
OUT = f"{RUNS}/night1/night1_summary.md"
CYCLE = ("crossbike", "diamondback", "gazelle", "harley", "kawasaki", "yamaha", "vespa")


def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for line in open(p, errors="ignore"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def cls_ok(type_id, label):
    if type_id.startswith("walker."):
        return label == 7
    if any(c in type_id for c in CYCLE):
        return label in (5, 6)
    return label in (1, 2, 3, 4)


def episode_metrics(d):
    ep = json.load(open(f"{d}/episode.json")) if os.path.exists(f"{d}/episode.json") else None
    pe = load_jsonl(f"{d}/perception_eval.jsonl")
    ev = load_jsonl(f"{d}/events.jsonl")
    m = dict(trigger_t=None, first_obj_t=None, first_cls_t=None, obj_range_m=None, min_gap_m=None, v_at_min_kmh=None)
    trig = [e for e in ev if e.get("type") == "episode_trigger"]
    if trig:
        m["trigger_t"] = round(trig[0]["sim_time"], 2)
    if not ep or not pe:
        return m
    bp = next((a["bp"] for a in ep["actors"] if a["id"] in ep.get("targets", [])), None)
    cands = {}
    for r in pe:
        for g in r["gt"]:
            if g[2] == bp:
                cands.setdefault(g[0], g)
    if not cands:
        return m
    if len(cands) > 1 and ep.get("conflict"):
        cx, cy = ep["conflict"]
        tid = min(cands.values(), key=lambda g: math.hypot(g[3] - cx, g[4] - cy))[0]
    else:
        tid = next(iter(cands))
    prev = None
    for r in pe:
        g = next((g for g in r["gt"] if g[0] == tid), None)
        if g is None:
            continue
        ex, ey, _, eyaw = r["ego_carla"]
        fx, fy = ex + 2.257 * math.cos(math.radians(eyaw)), ey + 2.257 * math.sin(math.radians(eyaw))
        gap = math.hypot(g[3] - fx, g[4] - fy)
        v = math.hypot(ex - prev[0], ey - prev[1]) / max(r["t"] - prev[2], 1e-3) if prev else 0.0
        prev = (ex, ey, r["t"])
        if m["min_gap_m"] is None or gap < m["min_gap_m"]:
            m["min_gap_m"], m["v_at_min_kmh"] = round(gap, 2), round(v * 3.6, 1)
        gate = 1.5 if g[1] == "walker" else 2.0
        hits = [o for o in r["obj"] if math.hypot(o[2] - g[3], o[3] + g[4]) <= gate]
        if hits and m["first_obj_t"] is None:
            m["first_obj_t"], m["obj_range_m"] = round(r["t"], 2), round(gap, 1)
        if any(cls_ok(g[2], o[0]) for o in hits) and m["first_cls_t"] is None:
            m["first_cls_t"] = round(r["t"], 2)
    return m


def tier3():
    rows = []
    for d in sorted(glob.glob(f"{RAW}/n1_*")):
        rid = os.path.basename(d)
        s = json.load(open(f"{d}/summary.json")) if os.path.exists(f"{d}/summary.json") else {}
        cfg = json.load(open(f"{d}/config.json")) if os.path.exists(f"{d}/config.json") else {}
        died = []
        if os.path.exists(f"{d}/autoware.log"):
            died = sorted(set(re.findall(r"\[ERROR\] \[([a-z_0-9]+)-\d+\]: process has died", open(f"{d}/autoware.log", errors="ignore").read())))
            if cfg.get("mode") == "gt":
                died = [x for x in died if x != "empty_objects_publisher"]
        crashed = os.path.exists(f"{d}/carla_crashed.json")
        m = episode_metrics(d)
        inf = s.get("infractions", {})
        coll = sum(v for k, v in inf.items() if k.startswith("collision"))
        rows.append(dict(run=rid, valid=bool(s) and not died and not crashed, outcome=s.get("outcome", "no summary"),
                         collisions=coll, mrm=inf.get("mrm", 0), wall=s.get("wall_duration_s"), rtf=s.get("real_time_factor"),
                         vram=s.get("vram_peak_mib"), died=died, crashed=crashed, video=os.path.exists(f"{d}/video_full.mp4"), **m))
    return rows


def main():
    L = ["# Night 1 summary (MEASURED, generated by night1_summary.py)", "",
         "One seed per cell, exploratory (WP0). Times are simulation seconds; gaps are ego front to target centre.", "",
         "## Tier 3: camera value in Autoware (scenario episodes)", "",
         "| Run | Valid | Outcome | Collisions | Trigger s | First object s | Range at first object m | First right class s | Min gap m | Speed at min gap km/h | MRM | Wall s | RTF | Video |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in tier3():
        L.append(f"| {r['run']} | {'yes' if r['valid'] else 'NO' + (' (CARLA crash)' if r['crashed'] else '') + (' ' + ','.join(r['died']) if r['died'] else '')} | "
                 f"{r['outcome']} | {r['collisions']} | {r['trigger_t']} | {r['first_obj_t']} | {r['obj_range_m']} | {r['first_cls_t']} | "
                 f"{r['min_gap_m']} | {r['v_at_min_kmh']} | {r['mrm']} | {r['wall']} | {r['rtf']} | {'yes' if r['video'] else 'no'} |")
    L += ["", "Object recall and class accuracy by range: `runs/night1_wp0.md`.", "",
          "## Tier 2: AEB with the shared crossing prediction (A8)", "",
          "| Cell | Arm | Collision | Impact km/h | Brake command s | Min TTC s | Wall s |", "|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(f"{RUNS}/night1/aeb/*/*/outcome.json")):
        s = json.load(open(f))
        cell = os.path.basename(os.path.dirname(os.path.dirname(f)))
        L.append(f"| {cell} | {s['arm']} | {s['collision']} | {s['impact_speed_kmh']} | {s['brake_command_t']} | {s['min_ttc_s']} | {s['wall_s']} |")
    L += ["", "## Tier 1: open loop", ""]
    for f in sorted(glob.glob(f"{RUNS}/night1/S*/metrics.json")):
        L.append(f"- `{os.path.relpath(f, ROOT)}`")
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
