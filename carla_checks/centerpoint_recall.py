#!/usr/bin/env python3
"""
centerpoint_recall.py -- is the LiDAR-only detector (CenterPoint) equally good in camera and no-camera runs? MEASURED.
CenterPoint gets no camera input, so its recall against ground truth should not depend on the arm; a systematic gap
would point at the simulation (LiDAR timing, frames, TF) rather than at the fusion. Uses perception_eval.jsonl (2 Hz):
the centerpoint stage (base_link, transformed with ego_map) and the final output, against CARLA ground truth.
    python carla_checks/centerpoint_recall.py <run> [<run> ...]
"""
import json, math, os, sys
RAW = "D:/Uni/Node_Placement_Study/carla_autoware/results/raw"
CP = "/perception/object_recognition/detection/centerpoint/objects"
BANDS = [(0, 18), (18, 36), (36, 54)]

def main():
    print("| run | class | band | n | CenterPoint found | final found |\n|---|---|---|---|---|---|")
    for name in sys.argv[1:]:
        acc = {}
        for l in open(os.path.join(RAW, name, "perception_eval.jsonl")):
            r = json.loads(l)
            if not r.get("ego_map") or CP not in r.get("stages", {}):
                continue
            ex, ey, eyaw = r["ego_map"]
            c, s = math.cos(eyaw), math.sin(eyaw)
            cp = [(ex + c * o[1] - s * o[2], ey + s * o[1] + c * o[2]) for o in r["stages"][CP][1]]
            fin = [(o[2], o[3]) for o in r["obj"]]
            for g in r["gt"]:
                kind = g[1]
                if kind not in ("walker", "vehicle"):
                    continue
                gx, gy = g[3], -g[4]
                d = math.hypot(gx - ex, gy - ey)
                b = next((b for b in BANDS if b[0] <= d < b[1]), None)
                if b is None:
                    continue
                gate = 1.5 if kind == "walker" else 2.0
                k = (kind, b)
                a = acc.setdefault(k, [0, 0, 0])
                a[0] += 1
                a[1] += any(math.hypot(x - gx, y - gy) <= gate for x, y in cp)
                a[2] += any(math.hypot(x - gx, y - gy) <= gate for x, y in fin)
        for (kind, b), (n, f1, f2) in sorted(acc.items()):
            print(f"| {name} | {kind} | {b[0]}-{b[1]} m | {n} | {f1 / n:.2f} | {f2 / n:.2f} |")

if __name__ == "__main__":
    main()
