"""Scores every perception stage against nuScenes ground truth, live.

Input : /ground_truth/objects                              (2 Hz keyframes, base_link)
        /perception/object_recognition/detection/objects   (lifted, base_link)
        /perception/object_recognition/tracking/objects    (tracked, map)
        /perception/occupancy_grid_map/map                 (grid, map)
        /perception/object_recognition/detection/rois{i}   (YOLOX 2D boxes, for the 2D metric)
        /sensing/camera/camera{i}/camera_info              (to project GT into the images)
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

DIAGNOSTICS: WHERE DOES THE ERROR COME FROM? (extra keys; the numbers above are unchanged)
  by_threshold  The same matching repeated with fixed gates of 0.5 / 1 / 2 / 4 m (the
                nuScenes detection thresholds) and a range-relative gate of 10% of the
                range (at least 1 m). Here Hungarian matching only considers pairs inside
                the gate, so a far pair cannot steal a detection from a near one. Per
                range bin: recall, precision (detections binned by their own range) and
                mean error. Recall that keeps climbing from 2 m to 4 m means "we saw it,
                but put it in the wrong place": a range problem, not a detection problem.
  error_split   For pairs matched within 4 m, the error vector split into
                  radial  : along the line of sight from the car (signed, + = too far)
                  lateral : across it
                Flat-ground lifting should be almost purely radial.
  image_2d      The 2D detector scored on its own: GT 3D boxes are projected into each
                camera image (geometry.project_box_2d) and matched to YOLOX boxes by IoU
                (Hungarian, class-agnostic like the 3D metric) at IoU 0.3 and 0.5. Per range
                bin: recall over (GT, camera) pairs, and the signed bottom-edge error in
                pixels of IoU >= 0.5 matches (+ = YOLOX box ends lower in the image). That
                edge is what flat-ground lifting turns into range (1 px is ~5 cm at 10 m
                but ~1.3 m at 50 m).
  decomposition Per GT object (within range, visible in at least one image):
                  p_2d          found in 2D (IoU >= 0.5 in any camera)
                  p_3d_given_2d of those, matched in 3D by the lifted stage (default gate)
                Low p_2d = detection failure; low p_3d_given_2d = lifting failure.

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
import yaml
import rclpy.executors
from autoware_perception_msgs.msg import DetectedObjects, TrackedObjects
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.optimize import linear_sum_assignment
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from tier4_perception_msgs.msg import DetectedObjectsWithFeature

from . import geometry as geo
from . import labels as lab
from .common import on_time_jump_back

RANGE_BINS = [(0, 10), (10, 20), (20, 30), (30, 50)]
STAGES = ['lifted', 'tracked']
THRESHOLDS = [0.5, 1.0, 2.0, 4.0]   # [m] fixed BEV gates, as in the nuScenes detection metric
REL_GATE = 0.10                     # range-relative gate: 10% of the range ...
REL_GATE_MIN = 1.0                  # ... but at least 1 m
GATES = [f'{t:g} m' for t in THRESHOLDS] + ['10% range']
IOU_THRESHOLDS = [0.3, 0.5]


def bin_of(r):
    for b in RANGE_BINS:
        if b[0] <= r < b[1]:
            return b
    return None


def match_within(cost, gate):
    """Hungarian matching that only allows pairs with cost <= gate (one gate per row).

    Pairs outside the gate get a prohibitive cost, so the assignment first maximises the
    number of pairs inside the gate and only then minimises their total distance.
    Returns a list of (row, col).
    """
    if cost.size == 0:
        return []
    allowed = cost <= gate[:, None]
    gi, di = linear_sum_assignment(np.where(allowed, cost, 1e6))
    return [(g, d) for g, d in zip(gi, di) if allowed[g, d]]


class Evaluator(Node):
    def __init__(self):
        super().__init__('evaluator')
        self.declare_parameter('results_dir', os.path.expanduser('~/data/results'))
        self.declare_parameter('max_range', 50.0)
        self.declare_parameter('gate', 2.0)
        self.declare_parameter('min_score_2d', 0.35)   # same score cut as the lifter
        self.results_dir = self.get_parameter('results_dir').value
        self.max_range = self.get_parameter('max_range').value
        self.gate = self.get_parameter('gate').value
        self.min_score_2d = self.get_parameter('min_score_2d').value
        cfg_path = get_package_share_directory('nusc_perception_sim') + '/config/cameras.yaml'
        with open(cfg_path) as f:
            self.cameras = list(yaml.safe_load(f)['cameras'].keys())
        os.makedirs(self.results_dir, exist_ok=True)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.gt_queue = deque()                                 # GT messages waiting to be scored
        self.history = {s: deque(maxlen=60) for s in STAGES}    # recent stage outputs
        self.grids = deque(maxlen=20)
        self.rois = {c: deque(maxlen=30) for c in self.cameras}   # recent YOLOX outputs per camera
        self.K, self.img_size = {}, {}
        self.reset()

        self.create_subscription(DetectedObjects, '/ground_truth/objects', lambda m: self.gt_queue.append(m), 10)
        self.create_subscription(DetectedObjects, '/perception/object_recognition/detection/objects',
                                 lambda m: self.history['lifted'].append(m), 10)
        self.create_subscription(TrackedObjects, '/perception/object_recognition/tracking/objects',
                                 lambda m: self.history['tracked'].append(m), 10)
        self.create_subscription(OccupancyGrid, '/perception/occupancy_grid_map/map', lambda m: self.grids.append(m), 2)
        for cam in self.cameras:
            idx = cam.replace('camera', '')
            self.create_subscription(DetectedObjectsWithFeature, f'/perception/object_recognition/detection/rois{idx}',
                                     lambda m, c=cam: self.rois[c].append(m), 10)
            self.create_subscription(CameraInfo, f'/sensing/camera/{cam}/camera_info',
                                     lambda m, c=cam: self.on_info(c, m), qos_profile_sensor_data)
        self.pub = self.create_publisher(String, '/evaluation/summary', 1)
        self.create_timer(0.5, self.tick)
        on_time_jump_back(self, self.tf_buffer, self.reset)

    def reset(self):
        self.gt_queue.clear()
        for h in list(self.history.values()) + list(self.rois.values()):
            h.clear()
        self.grids.clear()
        self.totals = {s: {'gt': 0, 'det': 0, 'tp': 0,
                           'err': {b: [] for b in RANGE_BINS},
                           'gt_bin': {b: 0 for b in RANGE_BINS},
                           'tp_bin': {b: 0 for b in RANGE_BINS},
                           'gt_cls': {}, 'tp_cls': {}} for s in STAGES}
        self.grid_totals = {'cells': 0, 'occ': 0, 'free': 0}
        zeros = lambda: {b: 0 for b in RANGE_BINS}  # noqa: E731
        self.gate_totals = {s: {g: {'gt': zeros(), 'tp': zeros(), 'det': zeros(), 'tp_det': zeros(),
                                    'err': {b: [] for b in RANGE_BINS}} for g in GATES} for s in STAGES}
        self.split_totals = {s: {b: {'radial': [], 'lateral': []} for b in RANGE_BINS} for s in STAGES}
        self.img_totals = {'gt': zeros(), 'det': 0, 'tp': {t: zeros() for t in IOU_THRESHOLDS},
                           'tp_det': {t: 0 for t in IOU_THRESHOLDS}, 'bottom': {b: [] for b in RANGE_BINS}}
        self.dec_totals = {'visible': zeros(), 'hit2d': zeros(), 'hit3d': zeros(), 'both': zeros()}
        self.n_frames = 0
        self.csv_path = os.path.join(self.results_dir, time.strftime('eval_%Y%m%d_%H%M%S.csv'))
        self.csv_file = None

    def on_info(self, cam, msg):
        self.K[cam] = np.array(msg.k, dtype=float).reshape(3, 3)
        self.img_size[cam] = (msg.width, msg.height)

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
        lifted_hit = None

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
            self.score_gates(stage, gt_map, gt_rng, d_map, ego)
            if stage == 'lifted':
                lifted_hit = matched_gt

        self.score_grid(gt, t_gt)
        try:
            self.score_2d(gt, t_gt, keep, gt_rng, lifted_hit)
        except TransformException as e:
            self.get_logger().warn(f'skip 2D scoring of keyframe: {e}', throttle_duration_sec=5.0)
        self.write_csv(rows)

    def score_gates(self, stage, gt_map, gt_rng, d_map, ego):
        """by_threshold and error_split totals of one stage at one keyframe."""
        d_rng = np.hypot(*(d_map - ego).T) if len(d_map) else np.zeros(0)
        cost = np.linalg.norm(gt_map[:, None, :] - d_map[None, :, :], axis=2) if len(d_map) \
            else np.zeros((len(gt_map), 0))
        for name, thr in zip(GATES, THRESHOLDS + [None]):
            gate = np.full(len(gt_map), thr) if thr is not None \
                else np.maximum(REL_GATE_MIN, REL_GATE * gt_rng)
            pairs = match_within(cost, gate)
            T = self.gate_totals[stage][name]
            for r in gt_rng:
                if bin_of(r):
                    T['gt'][bin_of(r)] += 1
            for r in d_rng:
                if bin_of(r):
                    T['det'][bin_of(r)] += 1
            for g, d in pairs:
                if bin_of(gt_rng[g]):
                    T['tp'][bin_of(gt_rng[g])] += 1
                    T['err'][bin_of(gt_rng[g])].append(cost[g, d])
                if bin_of(d_rng[d]):
                    T['tp_det'][bin_of(d_rng[d])] += 1
            if thr == max(THRESHOLDS):
                for g, d in pairs:
                    b = bin_of(gt_rng[g])
                    if b is None:
                        continue
                    los = (gt_map[g] - ego) / max(1e-6, np.linalg.norm(gt_map[g] - ego))  # line of sight
                    e = d_map[d] - gt_map[g]
                    self.split_totals[stage][b]['radial'].append(float(e @ los))
                    self.split_totals[stage][b]['lateral'].append(abs(float(e[0] * los[1] - e[1] * los[0])))

    def score_2d(self, gt, t_gt, keep, gt_rng, lifted_hit):
        """YOLOX boxes vs GT boxes projected into every camera, and the 2D/3D decomposition.

        For each camera, the YOLOX output closest to the keyframe (within 80 ms; the
        cameras fire within ~50 ms of the LiDAR keyframe) is used. GT boxes are moved to
        that camera's capture time with their GT velocity and projected with the car pose
        at that time, so neither ego motion nor object motion counts as detector error.
        """
        objs = [o for o, k in zip(gt.objects, keep) if k]
        if not objs:
            return
        t = self.tf_buffer.lookup_transform('map', gt.header.frame_id, Time.from_msg(gt.header.stamp))
        T_map_gt = geo.transform_msg_to_T(t.transform)
        boxes3d = []
        for o in objs:
            T_map_obj = T_map_gt @ geo.pose_msg_to_T(o.kinematics.pose_with_covariance.pose)
            v = np.zeros(3)
            if o.kinematics.has_twist:  # GT twist is in the object's own frame
                tw = o.kinematics.twist_with_covariance.twist.linear
                v = T_map_obj[:3, :3] @ np.array([tw.x, tw.y, 0.0])
            d = o.shape.dimensions
            boxes3d.append((T_map_obj, v, (d.x, d.y, d.z)))

        I = self.img_totals
        visible = np.zeros(len(objs), dtype=bool)
        hit2d = np.zeros(len(objs), dtype=bool)
        for cam in self.cameras:
            if cam not in self.K or not self.rois[cam]:
                continue
            stamp_of = lambda m: Time.from_msg(m.header.stamp).nanoseconds * 1e-9  # noqa: E731
            msg = min(self.rois[cam], key=lambda m: abs(stamp_of(m) - t_gt))
            t_cam = stamp_of(msg)
            if abs(t_cam - t_gt) > 0.08:
                continue
            t_bc = self.tf_buffer.lookup_transform('base_link', msg.header.frame_id or f'{cam}/camera_optical_link', Time())
            t_mb = self.tf_buffer.lookup_transform('map', 'base_link', Time.from_msg(msg.header.stamp))
            T_cam_map = geo.invert_T(geo.transform_msg_to_T(t_bc.transform)) @ \
                geo.invert_T(geo.transform_msg_to_T(t_mb.transform))
            gt_boxes, gt_idx = [], []
            for i, (T_map_obj, v, dims) in enumerate(boxes3d):
                T = T_map_obj.copy()
                T[:3, 3] += v * (t_cam - t_gt)
                b = geo.project_box_2d(self.K[cam], T_cam_map, T, dims, self.img_size[cam])
                if b is not None:
                    gt_boxes.append(b)
                    gt_idx.append(i)
            det_boxes = []
            for fo in msg.feature_objects:
                cls = fo.object.classification
                if not cls or cls[0].probability < self.min_score_2d or cls[0].label not in lab.NAMES:
                    continue
                r = fo.feature.roi
                det_boxes.append((r.x_offset, r.y_offset, r.x_offset + r.width, r.y_offset + r.height))
            I['det'] += len(det_boxes)
            for i in gt_idx:
                visible[i] = True
                if bin_of(gt_rng[i]):
                    I['gt'][bin_of(gt_rng[i])] += 1
            if not gt_boxes or not det_boxes:
                continue
            iou = geo.iou_matrix(gt_boxes, det_boxes)
            gi, di = linear_sum_assignment(-iou)
            for g, d in zip(gi, di):
                b = bin_of(gt_rng[gt_idx[g]])
                for thr in IOU_THRESHOLDS:
                    if iou[g, d] >= thr:
                        I['tp_det'][thr] += 1
                        if b:
                            I['tp'][thr][b] += 1
                if iou[g, d] >= 0.5:
                    hit2d[gt_idx[g]] = True
                    # bottom edge, unless the GT box is cut off by the bottom of the image
                    if b and gt_boxes[g][3] < self.img_size[cam][1] - 2:
                        I['bottom'][b].append(det_boxes[d][3] - gt_boxes[g][3])

        D = self.dec_totals
        for i in np.flatnonzero(visible):
            b = bin_of(gt_rng[i])
            if b is None:
                continue
            D['visible'][b] += 1
            D['hit2d'][b] += int(hit2d[i])
            if lifted_hit is not None:
                D['hit3d'][b] += int(lifted_hit[i])
                D['both'][b] += int(hit2d[i] and lifted_hit[i])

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
        ratio = lambda a, b: a / b if b else None  # noqa: E731
        for s, gates in self.gate_totals.items():
            by_thr = {}
            for name, T in gates.items():
                gt_n, tp_n = sum(T['gt'].values()), sum(T['tp'].values())
                det_n, tpd_n = sum(T['det'].values()), sum(T['tp_det'].values())
                by_thr[name] = {
                    'recall': ratio(tp_n, gt_n), 'precision': ratio(tpd_n, det_n),
                    'by_range': [{'bin': f'{b[0]}-{b[1]} m', 'recall': ratio(T['tp'][b], T['gt'][b]),
                                  'precision': ratio(T['tp_det'][b], T['det'][b]),
                                  'err': float(np.mean(T['err'][b])) if T['err'][b] else None,
                                  'n': T['gt'][b]} for b in RANGE_BINS]}
            out['stages'][s]['by_threshold'] = by_thr
            out['stages'][s]['error_split'] = [
                {'bin': f'{b[0]}-{b[1]} m',
                 'radial_bias': float(np.mean(v['radial'])) if v['radial'] else None,
                 'radial_abs': float(np.mean(np.abs(v['radial']))) if v['radial'] else None,
                 'lateral_abs': float(np.mean(v['lateral'])) if v['lateral'] else None,
                 'n': len(v['radial'])}
                for b, v in self.split_totals[s].items()]
        I = self.img_totals
        gt2d = sum(I['gt'].values())
        out['image_2d'] = {
            f'iou_{t:g}': {'recall': ratio(sum(I['tp'][t].values()), gt2d), 'precision': ratio(I['tp_det'][t], I['det']),
                           'by_range': [{'bin': f'{b[0]}-{b[1]} m', 'recall': ratio(I['tp'][t][b], I['gt'][b]),
                                         'n': I['gt'][b]} for b in RANGE_BINS]}
            for t in IOU_THRESHOLDS}
        out['image_2d']['n_gt_boxes'] = gt2d
        out['image_2d']['n_det_boxes'] = I['det']
        out['image_2d']['bottom_edge_px'] = [
            {'bin': f'{b[0]}-{b[1]} m', 'mean': float(np.mean(v)) if v else None,
             'mean_abs': float(np.mean(np.abs(v))) if v else None, 'n': len(v)} for b, v in I['bottom'].items()]
        D = self.dec_totals
        out['decomposition'] = [
            {'bin': f'{b[0]}-{b[1]} m', 'n_visible': D['visible'][b],
             'p_2d': ratio(D['hit2d'][b], D['visible'][b]),
             'p_3d_given_2d': ratio(D['both'][b], D['hit2d'][b]),
             'p_3d': ratio(D['hit3d'][b], D['visible'][b])} for b in RANGE_BINS]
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
        f = lambda x: f'{x:5.2f}' if x is not None else '   - '  # noqa: E731
        for name, st in s['stages'].items():
            if st['recall'] is None:
                continue
            print(f"{name}: recall / precision per gate   " + '  '.join(f"{b['bin']:>11s}" for b in st['by_threshold'][GATES[0]]['by_range']))
            for gname, g in st['by_threshold'].items():
                print(f"    {gname:>10s}: {f(g['recall'])} / {f(g['precision'])}   " +
                      '  '.join(f"{f(b['recall'])}/{f(b['precision'])}" for b in g['by_range']))
            print('    error within 4 m, radial bias / |radial| / |lateral| [m]: ' +
                  '  '.join(f"{e['bin']}: {f(e['radial_bias'])}/{f(e['radial_abs'])}/{f(e['lateral_abs'])}"
                            for e in st['error_split']))
        im = s['image_2d']
        if im['n_gt_boxes']:
            for t in IOU_THRESHOLDS:
                k = im[f'iou_{t:g}']
                print(f"2D IoU>={t:g}: recall {f(k['recall'])} precision {f(k['precision'])}   by range: " +
                      '  '.join(f"{b['bin']}: {f(b['recall'])}" for b in k['by_range']))
            print('2D bottom edge error (YOLOX - GT) [px], mean / mean abs: ' +
                  '  '.join(f"{b['bin']}: {f(b['mean'])}/{f(b['mean_abs'])}" for b in im['bottom_edge_px']))
            print('decomposition p_2d / p_3d|2d / p_3d: ' +
                  '  '.join(f"{d['bin']}: {f(d['p_2d'])}/{f(d['p_3d_given_2d'])}/{f(d['p_3d'])}"
                            for d in s['decomposition']))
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
