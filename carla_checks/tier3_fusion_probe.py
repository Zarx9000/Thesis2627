#!/usr/bin/env python3
"""
tier3_fusion_probe.py -- live check of the emulator geometry against Autoware's own view (run inside the container
during an emu run). For one pod: the LiDAR clusters (base_link) are projected into the pod's virtual camera with the
TF tree and camera_info, as roi_cluster_fusion does, and printed next to the emulator's ROI boxes of the same stamp,
with the best IoU per ROI.

    python3 /home/aw/carla_checks/tier3_fusion_probe.py --pod 5 --n 6
"""
import argparse

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from sensor_msgs_py import point_cloud2
from tier4_perception_msgs.msg import DetectedObjectsWithFeature
from tf2_ros import Buffer, TransformListener


def quat_mat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


class Probe(Node):
    def __init__(self, a):
        super().__init__("fusion_probe")
        self.a, self.info, self.rois, self.done = a, None, {}, 0
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self)
        self.create_subscription(CameraInfo, f"/sensing/camera/camera{a.pod}/camera_info", lambda m: setattr(self, "info", m), be)
        self.create_subscription(DetectedObjectsWithFeature, f"/perception/object_recognition/detection/rois{a.pod}", self.on_rois, be)
        self.create_subscription(DetectedObjectsWithFeature, "/perception/object_recognition/detection/clustering/clusters", self.on_clusters, be)

    def on_rois(self, m):
        st = (m.header.stamp.sec, m.header.stamp.nanosec)
        self.rois[st] = [(f.feature.roi.x_offset, f.feature.roi.y_offset, f.feature.roi.x_offset + f.feature.roi.width,
                          f.feature.roi.y_offset + f.feature.roi.height, f.object.classification[0].label) for f in m.feature_objects]

    def on_clusters(self, m):
        st = (m.header.stamp.sec, m.header.stamp.nanosec)
        if self.info is None or not self.rois.get(st):
            return
        try:
            tf = self.tfb.lookup_transform(self.info.header.frame_id, m.header.frame_id, rclpy.time.Time())
        except Exception as e:                                  # noqa: BLE001
            print("TF lookup failed:", self.info.header.frame_id, "<-", m.header.frame_id, e)
            return
        R, t = quat_mat(tf.transform.rotation), np.array([tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z])
        K = np.array(self.info.k).reshape(3, 3)
        boxes = []
        for f in m.feature_objects:
            pts = np.array([[p[0], p[1], p[2]] for p in point_cloud2.read_points(f.feature.cluster, ("x", "y", "z"), skip_nans=True)])
            if len(pts) < 5:
                continue
            c = pts @ R.T + t
            c = c[c[:, 2] > 0.5]
            if len(c) < 5:
                continue
            uv = (c @ K.T)
            uv = uv[:, :2] / uv[:, 2:3]
            box = (uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max())
            if box[2] < 0 or box[0] > self.info.width or box[3] < 0 or box[1] > self.info.height:
                continue
            boxes.append((box, float(np.linalg.norm(pts.mean(axis=0)[:2]))))
        print(f"stamp {st[0]}.{st[1]:09d} frame {m.header.frame_id} -> {self.info.header.frame_id}: "
              f"{len(self.rois[st])} ROIs, {len(boxes)} clusters in the image")
        for r in self.rois[st]:
            best = max(boxes, key=lambda b: iou(r[:4], b[0]), default=None)
            bi = iou(r[:4], best[0]) if best else 0.0
            print(f"  ROI label {r[4]} box {tuple(int(v) for v in r[:4])}; best cluster "
                  f"{tuple(int(v) for v in best[0]) if best else None} at {best[1] if best else 0:.1f} m, IoU {bi:.2f}")
        self.done += 1
        if self.done >= self.a.n:
            raise SystemExit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod", type=int, default=5)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    rclpy.init()
    node = Probe(a)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass


if __name__ == "__main__":
    main()
