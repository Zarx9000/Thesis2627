#!/usr/bin/env python3
"""
coverage_by_phase.py -- is the scenario pedestrian in Autoware's final output, split by what it is doing? MEASURED.

Same data and gate as wp0_perception_eval.py (perception_eval.jsonl at 2 Hz; final object of any class within 1.5 m
of the walker centre, ASSUMED gate), restricted to the scenario walker within 36 m of the ego, and split into phases:
    walking          from the trigger until the walker stops (episode_actor_done)
    standing ahead   stopped, in front of the ego (projection on the ego heading > 0)
    standing behind  stopped, behind the ego (after the car has passed it)
Why: wp0's 0-18 / 18-36 m shares mix these phases; the phase split shows where cameras add coverage.

    python carla_checks/coverage_by_phase.py <run> [<run> ...]   (run ids under carla_autoware/results/raw or paths)
"""
import json
import math
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "carla_autoware" / "results" / "raw"
PHASES = ("walking", "standing ahead", "standing behind")


def phases(run):
    ev = [json.loads(l) for l in open(run / "events.jsonl")]
    t0 = next(e["sim_time"] for e in ev if e.get("type") == "episode_trigger" and e.get("actor") == "target")
    done = next((e["sim_time"] for e in ev if e.get("type") == "episode_actor_done" and e.get("actor") == "target"), 1e9)
    out = {p: [0, 0] for p in PHASES}
    for line in open(run / "perception_eval.jsonl"):
        r = json.loads(line)
        w = [g for g in r["gt"] if g[1] == "walker"]
        if not w or not r.get("ego_map") or r["t"] < t0:
            continue
        g = w[0]
        gx, gy = g[3], -g[4]
        ex, ey, yaw = r["ego_map"]
        if math.hypot(gx - ex, gy - ey) > 36:
            continue
        found = any(math.hypot(o[2] - gx, o[3] - gy) < 1.5 for o in r["obj"])
        ahead = (gx - ex) * math.cos(yaw) + (gy - ey) * math.sin(yaw) > 0
        p = "walking" if r["t"] < done else ("standing ahead" if ahead else "standing behind")
        out[p][0] += found
        out[p][1] += 1
    return out


def main():
    print("| run | " + " | ".join(PHASES) + " |")
    print("|---|" + "---|" * len(PHASES))
    for a in sys.argv[1:]:
        run = Path(a) if Path(a).exists() else RAW / a
        o = phases(run)
        cells = [f"{f}/{n} ({f / n:.2f})" if n else "-" for f, n in (o[p] for p in PHASES)]
        print(f"| {run.name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
