"""Scores every perception stage against nuScenes ground truth, live.

Input : /ground_truth/objects                              (2 Hz keyframes, base_link)
        /perception/object_recognition/detection/objects   (lifted, base_link)
        /perception/object_recognition/tracking/objects    (tracked, map)
        /perception/occupancy_grid_map/map                 (grid, map)
Output: /evaluation/summary  (std_msgs/String, JSON, read by the dashboard)
        ~/data/results/eval_<time>.csv   (one row per keyframe per stage)
        ~/data/results/eval_<time>.json  (running totals, same as /evaluation/summary)

HOW OBJECTS ARE SCORED
  Ground truth exists only at keyframes (2 Hz). For each keyframe we take, per stage, the
  output message whose timestamp is closest (within 0.1 s). Both are moved into the map
  frame using the car pose at their own timestamps, so ego motion between the two does
  not count as an error. Then Hungarian matching (scipy linear_sum_assignment) pairs
  GT and detections to minimise total BEV distance, rejecting pairs further than 2 m
  (+5% of range: far objects are allowed a bit more error).
    recall    = matched GT / all GT          "how much of the world did we see?"
    precision = matched det / all det        "how much of what we report is real?"
    error     = BEV distance of matched pairs, binned by range
  Only objects within 50 m are counted. GT excludes objects that are less than 40%
  visible, so detections of heavily occluded objects count as false positives.

HOW THE OCCUPANCY GRID IS SCORED (no LiDAR/Occ3D ground truth needed)
  occupied recall : of all grid cells under a GT box footprint (within 40 m), the fraction
                    the grid marks occupied (p > 0.65)
  false free      : the fraction of those cells the grid marks FREE (p < 0.35). For
                    planning this is the dangerous error: it would drive into them.
"""
import csv
import json
import math
import os
import time
from collections import deque

import numpy as np
import rclpy
import rclpy.executors
from autoware_perception_msgs.msg import DetectedObjects, TrackedObjects
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from scipy.optimize import linear_sum_assignment
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from . import geometry as geo
from . import labels as lab
from .common import on_time_jump_back

RANGE_BINS = [(0, 10), (10, 20), (20, 30), (30, 50)]
STAGES = ['lifted', 'tracked']


class Evaluator(Node):
    def __init__(self):
        super().__init__('evaluator')
        self.declare_parameter('results_dir', os.path.expanduser('~/data/results'))
        self.declare_parameter('max_range', 50.0)
        self.declare_parameter('gate', 2.0)
        self.results_dir = self.get_parameter('results_dir').value
        self.max_range = self.get_parameter('max_range').value
        self.gate = self.get_parameter('gate').value
        os.makedirs(self.results_dir, exist_ok=True)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.gt_queue = deque()                                 # GT messages waiting to be scored
        self.history = {s: deque(maxlen=60) for s in STAGES}    # recent stage outputs
        self.grids = deque(maxlen=20)
        self.reset()

        self.create_subscription(DetectedObjects, '/ground_truth/objects', lambda m: self.gt_queue.append(m), 10)
        self.create_subscription(DetectedObjects, '/perception/object_recognition/detection/objects',
                                 lambda m: self.history['lifted'].append(m), 10)
        self.create_subscription(TrackedObjects, '/perception/object_recognition/tracking/objects',
                                 lambda m: self.history['tracked'].append(m), 10)
        self.create_subscription(OccupancyGrid, '/perception/occupancy_grid_map/map', lambda m: self.grids.append(m), 2)
        self.pub = self.create_publisher(String, '/evaluation/summary', 1)
        self.create_timer(0.5, self.tick)
        on_time_jump_back(self, self.tf_buffer, self.reset)

    def reset(self):
        self.gt_queue.clear()
        for h in self.history.values():
            h.clear()
        self.grids.clear()
        self.totals = {s: {'gt': 0, 'det': 0, 'tp': 0,
                           'err': {b: [] for b in RANGE_BINS},
                           'gt_bin': {b: 0 for b in RANGE_BINS},
                           'tp_bin': {b: 0 for b in RANGE_BINS},
                           'gt_cls': {}, 'tp_cls': {}} for s in STAGES}
        self.grid_totals = {'cells': 0, 'occ': 0, 'free': 0}
        self.n_frames = 0
        self.csv_path = os.path.join(self.results_dir, time.strftime('eval_%Y%m%d_%H%M%S.csv'))
        self.csv_file = None

    # ---------------------------------------------------------------------------
    def to_map(self, header, xy):
        """Nx2 points in header.frame_id at header.stamp -> map frame."""
        if header.frame_id == 'map' or len(xy) == 0:
            return np.asarray(xy, dtype=float).reshape(-1, 2)
        t = self.tf_buffer.lookup_transform('map', header.frame_id, Time.from_msg(header.stamp))
        T = geo.transform_msg_to_T(t.transform)
        P = np.asarray(xy, dtype=float)
        return (T[:2, :2] @ P.T + T[:2, 3:4]).T

    @staticmethod
    def xy_labels(msg):
        xy, labels = [], []
        for o in msg.objects:
            p = o.kinematics.pose_with_covariance.pose.position
            xy.append((p.x, p.y))
            labels.append(o.classification[0].label if o.classification else 0)
        return xy, labels

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        while self.gt_queue:
            gt = self.gt_queue[0]
            t_gt = Time.from_msg(gt.header.stamp).nanoseconds * 1e-9
            if now - t_gt < 1.0:      # give the pipeline 1 s to produce outputs for it
                break
            self.gt_queue.popleft()
            try:
                self.score(gt, t_gt)
            except TransformException as e:
                self.get_logger().warn(f'skip keyframe: {e}', throttle_duration_sec=5.0)
        summary = json.dumps(self.summary())
        self.pub.publish(String(data=summary))
        if self.n_frames:
            with open(self.csv_path.replace('.csv', '.json'), 'w') as f:
                f.write(summary)

    def score(self, gt, t_gt):
        gt_xy_base, gt_labels = self.xy_labels(gt)
        rng = np.array([math.hypot(x, y) for x, y in gt_xy_base])
        keep = rng <= self.max_range
        gt_map = self.to_map(gt.header, gt_xy_base)[keep] if len(gt_xy_base) else np.zeros((0, 2))
        gt_rng = rng[keep]
        gt_lab = np.array(gt_labels)[keep] if len(gt_labels) else np.array([])
        self.n_frames += 1
        rows = []

        for stage in STAGES:
            cand = [m for m in self.history[stage]
                    if abs(Time.from_msg(m.header.stamp).nanoseconds * 1e-9 - t_gt) < 0.1]
            if not cand:
                continue
            det = min(cand, key=lambda m: abs(Time.from_msg(m.header.stamp).nanoseconds * 1e-9 - t_gt))
            d_xy, _ = self.xy_labels(det)
            d_map = self.to_map(det.header, d_xy)
            # only count detections within max_range of the ego car at GT time
            ego = self.to_map(gt.header, [(0.0, 0.0)])[0]
            if len(d_map):
                d_map = d_map[np.hypot(*(d_map - ego).T) <= self.max_range]

            tp, errs = 0, []
            matched_gt = np.zeros(len(gt_map), dtype=bool)
            if len(gt_map) and len(d_map):
                cost = np.linalg.norm(gt_map[:, None, :] - d_map[None, :, :], axis=2)
                gi, di = linear_sum_assignment(cost)
                for g, d in zip(gi, di):
                    if cost[g, d] <= self.gate + 0.05 * gt_rng[g]:
                        matched_gt[g] = True
                        errs.append((gt_rng[g], cost[g, d]))
                tp = int(matched_gt.sum())

            T = self.totals[stage]
            T['gt'] += len(gt_map)
            T['det'] += len(d_map)
            T['tp'] += tp
            for b in RANGE_BINS:
                in_b = (gt_rng >= b[0]) & (gt_rng < b[1])
                T['gt_bin'][b] += int(in_b.sum())
                T['tp_bin'][b] += int((in_b & matched_gt).sum())
            for r, e in errs:
                for b in RANGE_BINS:
                    if b[0] <= r < b[1]:
                        T['err'][b].append(e)
            for lbl, m in zip(gt_lab, matched_gt):
                name = lab.NAMES.get(int(lbl), 'unknown')
                T['gt_cls'][name] = T['gt_cls'].get(name, 0) + 1
                T['tp_cls'][name] = T['tp_cls'].get(name, 0) + int(m)
            rows.append([f'{t_gt:.3f}', stage, len(gt_map), len(d_map), tp,
                         f'{np.mean([e for _, e in errs]):.3f}' if errs else ''])

        self.score_grid(gt, t_gt)
        self.write_csv(rows)

    def score_grid(self, gt, t_gt):
        if not self.grids:
            return
        g = min(self.grids, key=lambda m: abs(Time.from_msg(m.header.stamp).nanoseconds * 1e-9 - t_gt))
        if abs(Time.from_msg(g.header.stamp).nanoseconds * 1e-9 - t_gt) > 0.3:
            return
        n, res = g.info.width, g.info.resolution
        ox, oy = g.info.origin.position.x, g.info.origin.position.y
        grid = np.array(g.data, dtype=np.int16).reshape(g.info.height, n)
        t = self.tf_buffer.lookup_transform('map', gt.header.frame_id, Time.from_msg(gt.header.stamp))
        T = geo.transform_msg_to_T(t.transform)
        import cv2
        fp = np.zeros_like(grid, dtype=np.uint8)
        for o in gt.objects:
            p = o.kinematics.pose_with_covariance.pose
            if math.hypot(p.position.x, p.position.y) > 40.0:
                continue
            yaw = geo.quat_to_yaw(geo.ros_to_quat(p.orientation))
            corners = geo.box_corners_bev(p.position.x, p.position.y, yaw,
                                          o.shape.dimensions.x, o.shape.dimensions.y)
            cells = np.array([[((T @ [x, y, 0, 1])[0] - ox) / res, ((T @ [x, y, 0, 1])[1] - oy) / res]
                              for x, y in corners], dtype=np.int32)
            cv2.fillConvexPoly(fp, cells, 1)
        vals = grid[fp > 0]
        self.grid_totals['cells'] += int(vals.size)
        self.grid_totals['occ'] += int((vals > 65).sum())
        self.grid_totals['free'] += int((vals < 35).sum())

    def write_csv(self, rows):
        if self.csv_file is None:
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(['stamp', 'stage', 'n_gt', 'n_det', 'n_tp', 'mean_err_m'])
        self.csv_writer.writerows(rows)
        self.csv_file.flush()

    def summary(self):
        out = {'frames': self.n_frames, 'csv': self.csv_path, 'stages': {}}
        for s, T in self.totals.items():
            out['stages'][s] = {
                'recall': T['tp'] / T['gt'] if T['gt'] else None,
                'precision': T['tp'] / T['det'] if T['det'] else None,
                'by_range': [{'bin': f'{b[0]}-{b[1]} m',
                              'recall': T['tp_bin'][b] / T['gt_bin'][b] if T['gt_bin'][b] else None,
                              'err': float(np.mean(T['err'][b])) if T['err'][b] else None,
                              'n': T['gt_bin'][b]} for b in RANGE_BINS],
                'by_class': {c: {'recall': T['tp_cls'].get(c, 0) / n, 'n': n} for c, n in T['gt_cls'].items()},
            }
        G = self.grid_totals
        out['grid'] = {'occupied_recall': G['occ'] / G['cells'] if G['cells'] else None,
                       'false_free': G['free'] / G['cells'] if G['cells'] else None,
                       'cells': G['cells']}
        return out

    def print_summary(self):
        import functools
        global print
        print = functools.partial(print, flush=True)  # noqa: A001  (launch kills us right after)
        s = self.summary()
        print(f"\n=== evaluation over {s['frames']} keyframes ({s['csv']}) ===")
        for name, st in s['stages'].items():
            if st['recall'] is None:
                continue
            print(f"{name:8s} recall {st['recall']:.2f}  precision {st['precision'] or 0:.2f}")
            for b in st['by_range']:
                r = f"{b['recall']:.2f}" if b['recall'] is not None else '  - '
                e = f"{b['err']:.2f} m" if b['err'] is not None else '   -  '
                print(f"    {b['bin']:>8s}: recall {r}  mean error {e}  (n={b['n']})")
        g = s['grid']
        if g['cells']:
            print(f"grid     occupied recall {g['occupied_recall']:.2f}  false free {g['false_free']:.2f}")


def main():
    rclpy.init()
    node = Evaluator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.print_summary()


if __name__ == '__main__':
    main()
