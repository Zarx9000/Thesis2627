#!/usr/bin/env python3
"""Run the baseline test matrix, resumable: a run whose summary.json exists is skipped.

Normally driven from Windows by scripts/run_matrix.ps1 (restarts CARLA before every run).
Run inside the container (CARLA must be running on Windows):
  python3 tools/run_matrix.py scenarios/matrix.json [--dry-run] [--only <substring>]

matrix.json:
{
  "routes": ["A", "B"],
  "modes": {"gt":   {"sensor_mapping": "nuscenes_no_cameras", "max_real_delta_s": 0.10},
            "full": {"sensor_mapping": "nuscenes_800x450",    "max_real_delta_s": 0.40}},
  "traffic": {"empty": [0, 0], "light": [20, 10], "dense": [60, 40]},
  "seeds": [0, 1, 2, 3, 4],
  "weather": "ClearNoon",
  "lockstep": false,
  "max_velocity": 0
}
"""
import argparse
import itertools
import json
import subprocess
import time
from pathlib import Path

B = Path("/home/aw/baseline")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="", help="substring filter on run ids")
    ap.add_argument("--exact", default="", help="run exactly this id")
    ap.add_argument("--list", action="store_true", help="print the ids still to do, one per line")
    a = ap.parse_args()
    m = json.load(open(a.matrix))
    runs = []
    for mode, route, (tname, (nv, nw)), seed in itertools.product(
            m["modes"], m["routes"], m["traffic"].items(), m["seeds"]):
        rid = f"{mode}_{route}_{tname}_s{seed}"
        if (a.only and a.only not in rid) or (a.exact and a.exact != rid):
            continue
        runs.append((rid, route, mode, nv, nw, seed))
    todo = [r for r in runs if not (B / "results/raw" / r[0] / "summary.json").exists()]
    if a.list:
        print(chr(10).join(r[0] for r in todo))
        return
    print(f"{len(runs)} runs in matrix, {len(todo)} to do")
    for i, (rid, route, mode, nv, nw, seed) in enumerate(todo):
        mc = m["modes"][mode]
        cmd = ["bash", str(B / "tools/run_one.sh"), rid, route, mode, mc["sensor_mapping"],
               str(mc["max_real_delta_s"]), str(nv), str(nw), str(seed), m.get("weather", "ClearNoon"),
               str(m.get("lockstep", False)).lower(), str(m.get("max_velocity", 0))]
        print(f"[{i + 1}/{len(todo)}] {rid}", flush=True)
        if a.dry_run:
            print("   ", " ".join(cmd))
            continue
        t0 = time.time()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        s = B / "results/raw" / rid / "summary.json"
        res = json.loads(s.read_text()) if s.exists() else {"outcome": "no_summary"}
        print(f"    {res.get('outcome')} RC={res.get('route_completion')} DS={res.get('driving_score')} "
              f"infr={res.get('infractions')} wall={time.time() - t0:.0f}s", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
