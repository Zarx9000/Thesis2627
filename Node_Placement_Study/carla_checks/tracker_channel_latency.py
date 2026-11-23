#!/usr/bin/env python3
"""
tracker_channel_latency.py -- live, read-only: latency in SIM time of every input channel of Autoware's
multi_object_tracker, plus the tracker's own debug latencies. MEASURED.

Why: the multi-channel tracker (autoware_multi_object_tracker, InputManager) picks the input channel with the largest
mean latency as its "target stream", processes measurements only when that channel delivers, and only up to
now - target latency. A slow or sparse channel therefore delays every track, also CenterPoint-only ones.

Run inside the container while a stack is up (CPU only):
    source /opt/autoware/setup.bash; python3 /home/aw/carla_checks/tracker_channel_latency.py --seconds 60 [--out f.json]
"""
import argparse
import json
import statistics as st
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile
from autoware_perception_msgs.msg import DetectedObjects, TrackedObjects
from autoware_internal_debug_msgs.msg import Float64Stamped

D = "/perception/object_recognition/detection"
CH = {"centerpoint": f"{D}/centerpoint/objects",
      "centerpoint_validated": f"{D}/centerpoint/validation/objects",
      "camera_lidar_fusion": f"{D}/clustering/camera_lidar_fusion/objects",
      "camera_lidar_fusion_irregular": f"{D}/irregular_object/objects",
      "radar_far": f"{D}/radar/far_objects",
      "camera_vru": f"{D}/camera_vru/objects"}
T = "/perception/object_recognition/tracking/multi_object_tracker"
DBG = ["input_latency_ms", "pipeline_latency_ms", "meas_to_tracked_object_ms", "processing_latency_ms"]


class Probe(Node):
    def __init__(self):
        super().__init__("tracker_channel_latency", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.lat = {k: [] for k in CH}
        self.arr = {k: [] for k in CH}
        self.dbg = {k: [] for k in DBG}
        self.out_lat = []
        for k, topic in CH.items():
            self.create_subscription(DetectedObjects, topic, lambda m, k=k: self.on(k, m), QoSProfile(depth=50))
        for k in DBG:
            self.create_subscription(Float64Stamped, f"{T}/debug/{k}", lambda m, k=k: self.dbg[k].append(m.data), 50)
        self.create_subscription(TrackedObjects, f"{T}/objects", self.on_out, 50)

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on(self, k, m):
        n = self.now_s()
        self.lat[k].append(n - (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))
        self.arr[k].append(n)

    def on_out(self, m):
        self.out_lat.append(self.now_s() - (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))


def summ(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return dict(n=len(xs), mean=round(st.mean(xs), 3), p50=round(xs[len(xs) // 2], 3), p90=round(xs[int(0.9 * (len(xs) - 1))], 3),
                max=round(xs[-1], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    rclpy.init()
    p = Probe()
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        rclpy.spin_once(p, timeout_sec=0.1)
    res = {"note": "latency = sim time at arrival - header stamp [s sim]; interval = sim time between arrivals [s sim]"}
    for k in CH:
        ar = p.arr[k]
        res[k] = dict(latency=summ(p.lat[k]), interval=summ([b - a_ for a_, b in zip(ar, ar[1:])]))
    res["tracker_output_age"] = summ(p.out_lat)
    res["tracker_debug_ms"] = {k: summ(v) for k, v in p.dbg.items()}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
