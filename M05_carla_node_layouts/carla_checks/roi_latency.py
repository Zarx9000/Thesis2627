#!/usr/bin/env python3
"""roi_latency.py -- wall-clock arrival delay of each camera's ROI message after the LiDAR cluster message with the same
stamp (A15): roi_cluster_fusion waits rois_timeout_sec for missing ROIs; if that timer runs on wall time, slow camera
paths lose their boxes. Runs in the container during a Tier 3 run.   python3 roi_latency.py --seconds 40"""
import argparse, statistics, time
import rclpy
from rclpy.qos import QoSProfile
from tier4_perception_msgs.msg import DetectedObjectsWithFeature
P = "/perception/object_recognition/detection"
ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=float, default=40); a = ap.parse_args()
rclpy.init(); n = rclpy.create_node("roi_latency")
arr = {}
key = lambda m: round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 3)
n.create_subscription(DetectedObjectsWithFeature, f"{P}/clustering/clusters", lambda m: arr.setdefault(key(m), {}).__setitem__("cl", time.time()), QoSProfile(depth=50))
n.create_subscription(DetectedObjectsWithFeature, f"{P}/clustering/camera_lidar_fusion/clusters", lambda m: arr.setdefault(key(m), {}).__setitem__("fused", time.time()), QoSProfile(depth=50))
for i in range(6):
    n.create_subscription(DetectedObjectsWithFeature, f"{P}/rois{i}", lambda m, i=i: arr.setdefault(key(m), {}).__setitem__(f"r{i}", time.time()), QoSProfile(depth=50))
end = time.time() + a.seconds
while time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.05)
for k in ["fused"] + [f"r{i}" for i in range(6)]:
    d = [v[k] - v["cl"] for v in arr.values() if "cl" in v and k in v]
    if d:
        print(f"{k:6s} n={len(d):3d}  delay after clusters (s): median {statistics.median(d):+.2f}  max {max(d):+.2f}  share > 0.5 s {sum(x > 0.5 for x in d) / len(d):.2f}")
