#!/usr/bin/env python3
"""
stage_rates.py -- live audit of Autoware's object-recognition pipeline (A15, 2026-11-20). Runs in the container
during a Tier 3 run: lists the perception nodes, then subscribes to every topic under /perception/object_recognition
(and the camera ROI / mask topics) for --seconds and reports per topic: messages per simulated second, mean objects per
message and the class histogram (Autoware labels). Shows which fusion stages run and where objects or classes are lost.

    python3 /home/aw/carla_checks/stage_rates.py --seconds 60 --out /home/aw/carla_checks/runs/<file>.json
"""
import argparse
import json
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message

LAB = {0: "unknown", 1: "car", 2: "truck", 3: "bus", 4: "trailer", 5: "motorcycle", 6: "bicycle", 7: "pedestrian"}
SKIP = ("debug", "/traffic_light", "/parameter_events", "/rosout")


def objects(m):
    if hasattr(m, "feature_objects"):
        return [f.object for f in m.feature_objects]
    if hasattr(m, "objects"):
        return list(m.objects)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node("stage_rates")
    time.sleep(3.0)
    nodes = sorted(f"{ns.rstrip('/')}/{nm}" for nm, ns in n.get_node_names_and_namespaces() if "perception" in ns or "fusion" in nm or "yolox" in nm)
    stats = {}
    for topic, types in n.get_topic_names_and_types():
        if not (topic.startswith("/perception/object_recognition") or "/rois" in topic) or any(s in topic for s in SKIP):
            continue
        try:
            cls = get_message(types[0])
        except Exception:
            continue
        st = stats.setdefault(topic, dict(type=types[0], stamps=set(), n_obj=0, n_msg=0, labels={}))

        def cb(m, st=st):
            st["n_msg"] += 1
            if hasattr(m, "header"):
                st["stamps"].add(round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 3))
            ob = objects(m)
            if ob is not None:
                st["n_obj"] += len(ob)
                for o in ob:
                    lab = LAB.get(max(o.classification, key=lambda c: c.probability).label if o.classification else 0, "other")
                    st["labels"][lab] = st["labels"].get(lab, 0) + 1
        for q in (QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT),):
            n.create_subscription(cls, topic, cb, q)
    end = time.time() + a.seconds
    while time.time() < end:
        rclpy.spin_once(n, timeout_sec=0.05)
    out = dict(nodes=nodes, topics={})
    for t, st in sorted(stats.items()):
        s = sorted(st["stamps"])
        span = (s[-1] - s[0]) if len(s) > 1 else 0.0
        out["topics"][t] = dict(type=st["type"].split("/")[-1], msgs=st["n_msg"],
                                rate_per_sim_s=round((len(s) - 1) / span, 2) if span else None,
                                mean_objects=round(st["n_obj"] / st["n_msg"], 2) if st["n_msg"] else None,
                                labels=dict(sorted(st["labels"].items(), key=lambda kv: -kv[1])))
    json.dump(out, open(a.out, "w"), indent=1)
    for t, v in out["topics"].items():
        print(f"{t:95s} {v['rate_per_sim_s']} Hz  obj {v['mean_objects']}  {v['labels']}")
    print(len(nodes), "perception nodes")


if __name__ == "__main__":
    main()
