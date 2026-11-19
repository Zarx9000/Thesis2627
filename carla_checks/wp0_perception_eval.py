#!/usr/bin/env python3
"""
wp0_perception_eval.py -- WP0 camera value: Autoware's object output against CARLA ground truth, per run
(input <run_dir>/perception_eval.jsonl from carla_autoware/tools/perception_eval_recorder.py). MEASURED.

Frames: map = (CARLA x, -CARLA y). Autoware's final objects (/perception/object_recognition/objects) are in map.
A GT actor counts per sample when it is within 80 m of the ego and the ego is driving (engaged; samples before the
first Autoware object are skipped). Match: nearest Autoware object within 2.0 m (vehicles) or 1.5 m (walkers) of the
actor centre (ASSUMED gates), one-to-one, greedy by distance.
Reported per range bin (0-18, 18-36, 36-54 m as in literature anchor L1, plus 54-80 m) and class (vehicle / walker):
    found     share of GT samples with any matched object
    class_ok  share with a matched object of the right class (vehicle: car/truck/bus/trailer/motorcycle/bicycle
              for 2-wheelers; walker: pedestrian)
    unknown   share matched but labelled UNKNOWN
Also: false objects per sample (Autoware objects matching no GT actor within 3 m, ASSUMED).

    python carla_checks/wp0_perception_eval.py <run_dir> [<run_dir> ...]  -> table on stdout + <run_dir>/wp0_eval.json
"""
import json
import math
import os
import sys

BINS = [(0, 18), (18, 36), (36, 54), (54, 80)]   # L1 bands (SemanticBEVFusion Tab. 2: near 0-18, mid 18-36, far 36-54 m) + 54-80
VEH_OK = {1, 2, 3, 4}
TWO_WHEEL = ("bh.crossbike", "diamondback", "gazelle", "harley", "kawasaki", "yamaha", "vespa")
LAB = ["unknown", "car", "truck", "bus", "trailer", "motorcycle", "bicycle", "pedestrian"]


def gt_class_ok(kind, type_id, label):
    if kind == "walker":
        return label == 7
    if any(k in type_id for k in TWO_WHEEL):
        return label in (5, 6)
    return label in VEH_OK


def evaluate(run_dir):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "perception_eval.jsonl"))]
    first = next((i for i, r in enumerate(rows) if r.get("obj")), None)
    if first is None:
        return None
    acc = {}
    false_n, n_samples = 0, 0
    labels_seen = {}
    for r in rows[first:]:
        if r.get("ego_map") is None:
            continue
        n_samples += 1
        ex, ey = r["ego_carla"][0], -r["ego_carla"][1]
        gts = []
        for g in r["gt"]:
            gx, gy = g[3], -g[4]
            d = math.hypot(gx - ex, gy - ey)
            if d <= 80.0:
                gts.append((g, gx, gy, d))
        objs = r["obj"]
        pairs = []
        for gi, (g, gx, gy, d) in enumerate(gts):
            gate = 1.5 if g[1] == "walker" else 2.0
            for oi, o in enumerate(objs):
                dd = math.hypot(o[2] - gx, o[3] - gy)
                if dd <= gate:
                    pairs.append((dd, gi, oi))
        pairs.sort()
        used_g, used_o, match = set(), set(), {}
        for dd, gi, oi in pairs:
            if gi in used_g or oi in used_o:
                continue
            used_g.add(gi)
            used_o.add(oi)
            match[gi] = oi
        for gi, (g, gx, gy, d) in enumerate(gts):
            b = next(f"{lo}-{hi}" for lo, hi in BINS if lo <= d < hi or (hi == 80 and d <= 80))
            k = (g[1], b)
            a = acc.setdefault(k, dict(n=0, found=0, class_ok=0, unknown=0))
            a["n"] += 1
            if gi in match:
                lab = objs[match[gi]][0]
                a["found"] += 1
                a["class_ok"] += gt_class_ok(g[1], g[2], lab)
                a["unknown"] += lab == 0
                labels_seen[(g[1], LAB[lab] if lab < len(LAB) else str(lab))] = labels_seen.get((g[1], LAB[lab] if lab < len(LAB) else str(lab)), 0) + 1
        for oi, o in enumerate(objs):
            if oi in used_o:
                continue
            if all(math.hypot(o[2] - gx, o[3] - gy) > 3.0 for _, gx, gy, _ in gts):
                false_n += 1
    out = dict(run=os.path.basename(run_dir.rstrip("/\\")), samples=n_samples,
               false_objects_per_sample=round(false_n / max(n_samples, 1), 3),
               cells={f"{k[0]} {k[1]}": dict(v, found_rate=round(v["found"] / v["n"], 3), class_ok_rate=round(v["class_ok"] / v["n"], 3),
                                              unknown_rate=round(v["unknown"] / v["n"], 3)) for k, v in sorted(acc.items())},
               labels={f"{k[0]}->{k[1]}": n for k, n in sorted(labels_seen.items())})
    json.dump(out, open(os.path.join(run_dir, "wp0_eval.json"), "w"), indent=1)
    return out


def main():
    res = [r for r in (evaluate(d) for d in sys.argv[1:]) if r]
    cells = sorted({c for r in res for c in r["cells"]}, key=lambda c: (c.split()[0], int(c.split()[1].split("-")[0])))
    print("| Cell | " + " | ".join(r["run"] for r in res) + " |")
    print("|---|" + "---|" * len(res))
    for c in cells:
        vals = []
        for r in res:
            v = r["cells"].get(c)
            vals.append(f"n {v['n']}: found {v['found_rate']:.2f}, class ok {v['class_ok_rate']:.2f}, unknown {v['unknown_rate']:.2f}" if v else "-")
        print(f"| {c} m | " + " | ".join(vals) + " |")
    print("| false objects / sample | " + " | ".join(str(r["false_objects_per_sample"]) for r in res) + " |")
    print("| samples | " + " | ".join(str(r["samples"]) for r in res) + " |")
    for r in res:
        print(r["run"], "labels:", r["labels"])


if __name__ == "__main__":
    main()
