#!/usr/bin/env python3
"""
stamp_audit.py -- timestamp audit of the camera-LiDAR fusion inputs (plan A, 2026-11-20). Runs in the container
during a Tier 3 run. Records the header stamp of every message on the LiDAR, cluster, ROI, camera_info and fusion
topics, then reports per topic the rate and the offset of each stamp to the nearest LiDAR (cluster) stamp, i.e.
what roi_cluster_fusion's collector sees.

    python3 /home/aw/carla_checks/stamp_audit.py --seconds 60 --out /home/aw/carla_checks/runs/<file>.json
"""
import argparse
import bisect
import json
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, PointCloud2
from tier4_perception_msgs.msg import DetectedObjectsWithFeature

P = "/perception/object_recognition/detection"
TOPICS = {
    "lidar_raw": ("/sensing/lidar/top/pointcloud_before_sync", PointCloud2),
    "lidar_concat": ("/sensing/lidar/concatenated/pointcloud", PointCloud2),
    "clusters": (f"{P}/clustering/clusters", DetectedObjectsWithFeature),
    "fusion_out": (f"{P}/clustering/camera_lidar_fusion/clusters", DetectedObjectsWithFeature),
}
for i in range(8):
    TOPICS[f"rois{i}"] = (f"{P}/rois{i}", DetectedObjectsWithFeature)
    TOPICS[f"caminfo{i}"] = (f"/sensing/camera/camera{i}/camera_info", CameraInfo)


class Audit(Node):
    def __init__(self):
        super().__init__("stamp_audit")
        self.st = {k: [] for k in TOPICS}
        self.clock = []
        for q in (QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT), QoSProfile(depth=50)):
            for k, (topic, cls) in TOPICS.items():
                self.create_subscription(cls, topic, lambda m, k=k: self.st[k].append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9), q)
        self.create_subscription(Clock, "/clock", lambda m: self.clock.append(m.clock.sec + m.clock.nanosec * 1e-9),
                                 QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rclpy.init()
    n = Audit()
    end = time.time() + a.seconds
    while time.time() < end:
        rclpy.spin_once(n, timeout_sec=0.05)
    ref = sorted(set(n.st["clusters"])) or sorted(set(n.st["lidar_concat"]))
    rep = {}
    for k, v in n.st.items():
        u = sorted(set(v))
        if not u:
            continue
        dups = len(v) - len(u)                       # the same stamp received twice (two QoS subscriptions -> /2 later)
        span = u[-1] - u[0] if len(u) > 1 else 0.0
        offs = []
        for t in u:
            j = bisect.bisect_left(ref, t)
            cand = [ref[x] for x in (j - 1, j) if 0 <= x < len(ref)]
            if cand:
                offs.append(round(min((t - c for c in cand), key=abs) * 1000, 1))
        hist = {}
        for o in offs:
            hist[o] = hist.get(o, 0) + 1
        rep[k] = dict(n=len(u), rate_hz=round((len(u) - 1) / span, 2) if span else None,
                      offset_ms_to_nearest_cluster_stamp=dict(sorted(hist.items(), key=lambda kv: -kv[1])[:6]))
    # per cluster stamp: how many ROI messages of each input fall within +-10 ms / +-50 ms
    per = {}
    for i in range(8):
        r = sorted(set(n.st[f"rois{i}"]))
        if not r:
            continue
        c10 = c50 = 0
        for t in ref:
            c10 += sum(1 for x in r if abs(x - t) <= 0.010)
            c50 += sum(1 for x in r if abs(x - t) <= 0.050)
        per[f"rois{i}"] = dict(per_cluster_within_10ms=round(c10 / max(len(ref), 1), 2), per_cluster_within_50ms=round(c50 / max(len(ref), 1), 2))
    clk = sorted(set(n.clock))
    out = dict(seconds=a.seconds, clock_rate_hz=round((len(clk) - 1) / (clk[-1] - clk[0]), 2) if len(clk) > 1 else None,
               topics=rep, rois_per_cluster_frame=per)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
