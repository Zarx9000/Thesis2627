#!/usr/bin/env python3
"""
fusion_geometry_check.py -- why does roi_cluster_fusion not label a cluster? (A14, 2026-11-20). Runs in the container
during a Tier 3 run. For each LiDAR cluster and each camera input it reproduces roi_cluster_fusion's geometry: the
cluster points are moved into the camera's optical frame with TF, projected with camera_info's P, and their bounding
box is compared with every ROI of the same stamp: IoU, the "inside" gate (cluster box inside the ROI scaled by
roi_scale_factor 1.1, only_allow_inside_cluster) and the centre offset (a left-right mirror or shift shows directly).
Output: per camera and ROI class, the distribution of the best IoU, the inside-gate pass rate and the median offset.

    python3 /home/aw/carla_checks/fusion_geometry_check.py --seconds 90 --out /home/aw/carla_checks/runs/<file>.json
"""
import argparse
import json
import statistics
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener
from tier4_perception_msgs.msg import DetectedObjectsWithFeature

P = "/perception/object_recognition/detection"
LAB = {1: "car", 2: "truck", 3: "bus", 5: "motorcycle", 6: "bicycle", 7: "pedestrian", 0: "unknown"}


def quat_mat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def inside(outer, inner, s=1.1):
    w, h = outer[2] - outer[0], outer[3] - outer[1]
    ox, oy = (s - 1) * w / 2, (s - 1) * h / 2
    return inner[0] >= outer[0] - ox and inner[1] >= outer[1] - oy and inner[2] <= outer[2] + ox and inner[3] <= outer[3] + oy


class Check(Node):
    def __init__(self, n_cam):
        super().__init__("fusion_geometry_check")
        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self)
        self.info, self.rois, self.clusters = {}, {}, {}
        q = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        for i in range(n_cam):
            self.create_subscription(CameraInfo, f"/sensing/camera/camera{i}/camera_info", lambda m, i=i: self.info.__setitem__(i, m), q)
            self.create_subscription(DetectedObjectsWithFeature, f"{P}/rois{i}", lambda m, i=i: self.rois.setdefault(self.key(m), {}).__setitem__(i, m), q)
        self.create_subscription(DetectedObjectsWithFeature, f"{P}/clustering/clusters", lambda m: self.clusters.__setitem__(self.key(m), m), q)
        self.res = {}

    @staticmethod
    def key(m):
        return round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 3)

    def process(self):
        now = max(self.clusters, default=0.0)
        done = [k for k in self.clusters if k in self.rois and (len(self.rois[k]) >= len(self.info) or k < now - 0.5)]
        self.n_seen = getattr(self, "n_seen", 0) + len(done)
        for k in done[:5]:
            cl = self.clusters.pop(k)
            rois = self.rois.pop(k)
            for i, rm in rois.items():
                ci = self.info.get(i)
                if ci is None or not rm.feature_objects:
                    continue
                try:
                    t = self.tfb.lookup_transform(ci.header.frame_id, cl.header.frame_id, rclpy.time.Time())
                except Exception:
                    continue
                R, tr = quat_mat(t.transform.rotation), np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])
                Pm = np.array(ci.p).reshape(3, 4)
                boxes = []
                for f in cl.feature_objects:
                    pts = np.array([[p[0], p[1], p[2]] for p in point_cloud2.read_points(f.feature.cluster, field_names=("x", "y", "z"), skip_nans=True)], dtype=float)
                    if len(pts) == 0:
                        continue
                    c = pts @ R.T + tr
                    c = c[c[:, 2] > 0.5]
                    if len(c) == 0:
                        continue
                    uv = (Pm[:, :3] @ c.T).T
                    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
                    ok = (u >= 0) & (u < ci.width) & (v >= 0) & (v < ci.height)
                    if ok.sum() == 0:
                        continue
                    boxes.append((float(u[ok].min()), float(v[ok].min()), float(u[ok].max()), float(v[ok].max()), float(np.linalg.norm(pts.mean(0)))))
                for fo in rm.feature_objects:
                    r = fo.feature.roi
                    rb = (r.x_offset, r.y_offset, r.x_offset + r.width, r.y_offset + r.height)
                    lab = LAB.get(fo.object.classification[0].label if fo.object.classification else 0, "other")
                    a = self.res.setdefault(f"cam{i}/{lab}", dict(n=0, no_cluster=0, iou=[], inside=0, du=[], dv=[], dist=[], wr=[], ov=[]))
                    a["n"] += 1
                    if not boxes:
                        a["no_cluster"] += 1
                        continue
                    best = max(boxes, key=lambda b: iou(rb, b[:4]))
                    a["iou"].append(round(iou(rb, best[:4]), 3))
                    a["inside"] += inside(rb, best[:4])
                    a["du"].append(round((best[0] + best[2]) / 2 - (rb[0] + rb[2]) / 2, 1))
                    a["dv"].append(round((best[1] + best[3]) / 2 - (rb[1] + rb[3]) / 2, 1))
                    a["wr"].append(round((best[2] - best[0]) / max(1.0, rb[2] - rb[0]), 2))
                    a["dist"].append(round(best[4], 1))
                    rw, rh = max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1])
                    a["ov"].append(((rb[0] - best[0]) / rw, (rb[1] - best[1]) / rh, (best[2] - rb[2]) / rw, (best[3] - rb[3]) / rh))
        for k in [k for k in self.clusters if k < max(self.clusters, default=0) - 2.0]:
            del self.clusters[k]
        for k in [k for k in self.rois if k < max(self.rois, default=0) - 2.0]:
            del self.rois[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--cams", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rclpy.init()
    n = Check(a.cams)
    end = time.time() + a.seconds
    while time.time() < end:
        rclpy.spin_once(n, timeout_sec=0.05)
        n.process()
    out = {}
    for k, v in sorted(n.res.items()):
        q = lambda xs, p: round(float(np.percentile(xs, p)), 2) if xs else None
        out[k] = dict(rois=v["n"], no_cluster_in_view=v["no_cluster"], iou_p25_p50_p75=[q(v["iou"], 25), q(v["iou"], 50), q(v["iou"], 75)],
                      inside_gate_pass=round(v["inside"] / max(1, len(v["iou"])), 2),
                      centre_offset_px_median=[statistics.median(v["du"]) if v["du"] else None, statistics.median(v["dv"]) if v["dv"] else None],
                      width_ratio_cluster_to_roi_median=statistics.median(v["wr"]) if v["wr"] else None,
                      overflow_share_median_left_top_right_bottom=[round(statistics.median(o[j] for o in v["ov"]), 3) for j in range(4)] if v["ov"] else None,
                      worst_side_counts=dict(zip(("left", "top", "right", "bottom"), [int(sum(1 for o in v["ov"] if max(o) > 0.05 and int(np.argmax(o)) == j)) for j in range(4)])),
                      share_iou_over_0_2=round(sum(x > 0.2 for x in v["iou"]) / max(1, len(v["iou"])), 2),
                      share_iou_over_0_65=round(sum(x > 0.65 for x in v["iou"]) / max(1, len(v["iou"])), 2))
    out["_counts"] = dict(cluster_frames_matched=getattr(n, "n_seen", 0), camera_infos=sorted(n.info), clusters_buffered=len(n.clusters), roi_stamps_buffered=len(n.rois))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
