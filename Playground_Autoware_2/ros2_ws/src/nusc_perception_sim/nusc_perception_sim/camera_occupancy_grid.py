"""Camera-only occupancy grid: "where around the car is free, blocked, or unknown?"

Input : /perception/object_recognition/detection/mask{i}  (YOLOX semantic mask, class id per pixel)
        /sensing/camera/camera{i}/camera_info
        /perception/object_recognition/detection/objects  (lifted 3D boxes, also marked occupied)
        /tf, /tf_static
Output: /perception/occupancy_grid_map/map  (nav_msgs/OccupancyGrid, map frame, 0=free 100=occupied 50=unknown)

Same topic, frame and value convention as Autoware's LiDAR-based
probabilistic_occupancy_grid_map, so planning cannot tell which one produced it.

STEP 1  Inverse perspective mapping (IPM), computed once per camera
  Every pixel below the horizon is a ray that hits the flat ground somewhere (the same
  ray-ground intersection as the lifter). We store, per pixel, the ground point (x, y)
  in base_link in a lookup table. Only correct for things that really lie ON the ground:
  the roof of a car would "project" far behind the car. That is why step 2 only trusts
  ground-level evidence.

STEP 2  Evidence per image column (like a LiDAR beam, but in image space)
  Walk each image column from the bottom (near) upward (far):
    - road / sidewalk / road paint / crosswalk pixels   -> that ground point is FREE
    - the first obstacle-class pixel (vehicle, person, wall, ...) -> its ground point is
      where the obstacle touches the road -> OCCUPIED
    - everything above that first obstacle is hidden behind it -> no evidence (UNKNOWN)

STEP 3  Bayesian update in log-odds
  Each cell keeps l = log(p / (1 - p)), starting at 0 (p = 0.5, unknown). A free
  observation adds a negative amount, an occupied one a positive amount. Adding is the
  same as multiplying probabilities (Bayes) but cheap and numerically safe. The grid is
  stored in the fixed map frame and shifted as the car drives, so evidence from a few
  frames ago stays in place even when no camera currently sees that cell. A slow decay
  pulls old cells back towards unknown so moving objects do not leave permanent ghosts.
"""
import json
import math
import time
from collections import deque

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from autoware_perception_msgs.msg import DetectedObjects
from nav_msgs.msg import OccupancyGrid
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from . import geometry as geo
from .common import TfRetryQueue, on_time_jump_back

# YOLOX seg16cls classes (semseg_color_map.csv):
# 0 others 1 building 2 wall 3 obstacle 4 traffic_light 5 traffic_sign 6 person 7 vehicle
# 8 bike 9 road 10 sidewalk 11 roadPaint 12 curbstone 13 crosswalk 14 vegetation 15 sky
FREE_CLASSES = [9, 10, 11, 13]
OBSTACLE_CLASSES = [1, 2, 3, 6, 7, 8, 12, 14]


_RLE = np.dtype([('value', 'u1'), ('count', '<i4')])


def decode_mask(msg):
    """Class-id image from Autoware YOLOX's ~/out/mask.

    The message says mono8, but to save bandwidth YOLOX fills `data` with a run-length
    encoding (perception_utils::runLengthEncoder): 5-byte records (uint8 class id,
    int32 run length), row by row. A 960x540 mask (518 kB) becomes ~50 kB: a 10x saving
    on a topic every fusion node subscribes to. Same idea as the thesis' compact node outputs.
    """
    n = msg.height * msg.width
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if data.size == n:                       # plain, uncompressed mono8
        return data.reshape(msg.height, msg.width)
    if data.size % 5:
        return None
    rle = data.view(_RLE)
    if int(rle['count'].sum()) != n:
        return None
    return np.repeat(rle['value'], rle['count']).reshape(msg.height, msg.width)


class CameraOccupancyGrid(Node):
    def __init__(self):
        super().__init__('camera_occupancy_grid')
        cfg_path = get_package_share_directory('nusc_perception_sim') + '/config/cameras.yaml'
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        self.declare_parameter('cameras', list(cfg['cameras'].keys()))
        self.declare_parameter('resolution', 0.5)     # [m/cell]
        self.declare_parameter('size', 100.0)         # [m] grid edge length, centred on the car
        self.declare_parameter('max_range', 40.0)     # [m] IPM beyond this is too inaccurate
        self.declare_parameter('l_free', -0.4)        # log-odds added per free observation
        self.declare_parameter('l_occ', 0.85)         # log-odds added per occupied observation
        self.declare_parameter('l_min', -2.0)
        self.declare_parameter('l_max', 3.5)
        self.declare_parameter('decay_per_s', 0.5)    # fraction of log-odds kept after 1 s
        self.declare_parameter('work_width', 200)     # masks are subsampled to ~this width [px]
        self.declare_parameter('publish_rate', 10.0)  # [Hz]
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.cameras = list(gp('cameras'))
        self.res, self.max_range = gp('resolution'), gp('max_range')
        self.n = int(round(gp('size') / self.res))
        self.l_free, self.l_occ = gp('l_free'), gp('l_occ')
        self.l_min, self.l_max = gp('l_min'), gp('l_max')
        self.decay = gp('decay_per_s')
        self.work_width = gp('work_width')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.K, self.img_size, self.lut = {}, {}, {}
        self.logodds = np.zeros((self.n, self.n), dtype=np.float32)  # [row = y, col = x]
        self.origin = None        # map (x, y) of cell [0, 0]'s corner, multiple of res
        self.last_t = None
        self.last_stamp = None

        for cam in self.cameras:
            idx = cam.replace('camera', '')
            self.create_subscription(CameraInfo, f'/sensing/camera/{cam}/camera_info',
                                     lambda m, c=cam: self.on_info(c, m), qos_profile_sensor_data)
            self.create_subscription(Image, f'/perception/object_recognition/detection/mask{idx}',
                                     lambda m, c=cam: self.on_mask(c, m), 5)
        self.create_timer(1.0, self.publish_mask_stats, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.create_subscription(DetectedObjects, '/perception/object_recognition/detection/objects',
                                 self.on_objects, 10)
        self.pub = self.create_publisher(OccupancyGrid, '/perception/occupancy_grid_map/map', 1)
        # small copies of the class masks, only for the dashboard (a full mask is 0.5 MB)
        self.small_pub = {c: self.create_publisher(Image, f'/debug/occupancy/mask_small/{c}', 1)
                          for c in self.cameras}
        self.mask_bytes = deque()         # (wall time, bytes, latency) of received masks
        self.stats_pub = self.create_publisher(String, '/debug/occupancy/mask_stats', 1)
        self.last_small = {}
        self.disabled = set()
        self.create_subscription(String, '/sim/disabled_cameras',
                                 lambda m: setattr(self, 'disabled', {c for c in m.data.split(',') if c}), 1)
        self.create_timer(1.0 / gp('publish_rate'), self.publish)
        self.pending = TfRetryQueue(self, self.retry_mask)
        on_time_jump_back(self, self.tf_buffer, self.reset)

    def publish_mask_stats(self):
        """Rate / bandwidth of the YOLOX masks, for the dashboard (saves it ~70 messages/s)."""
        now = time.monotonic()
        while self.mask_bytes and now - self.mask_bytes[0][0] > 2.0:
            self.mask_bytes.popleft()
        lat = [e[2] for e in self.mask_bytes if e[2] > 0]
        self.stats_pub.publish(String(data=json.dumps({
            'hz': len(self.mask_bytes) / 2.0, 'bytes_per_s': sum(e[1] for e in self.mask_bytes) / 2.0,
            'latency_ms': float(np.median(lat) * 1000) if lat else None})))

    def reset(self):
        self.pending.clear()
        self.logodds[:] = 0
        self.origin = self.last_t = self.last_stamp = None

    # ---------------------------------------------------------------- inputs
    def on_info(self, cam, msg):
        if cam not in self.K:
            self.K[cam] = np.array(msg.k, dtype=float).reshape(3, 3)
            self.img_size[cam] = (msg.width, msg.height)

    def build_lut(self, cam, mask_w, mask_h, frame_id):
        """Ground point (x, y) in base_link for every pixel of the subsampled mask."""
        t = self.tf_buffer.lookup_transform('base_link', frame_id, Time())
        T = geo.transform_msg_to_T(t.transform)
        W, H = self.img_size[cam]
        if abs(mask_w / mask_h - W / H) > 0.01:
            self.get_logger().warn(f'{cam}: mask {mask_w}x{mask_h} has a different aspect ratio '
                                   f'than the image {W}x{H}; IPM will be wrong')
        step = max(1, mask_w // self.work_width)
        cols = np.arange(0, mask_w, step)
        rows = np.arange(0, mask_h, step)
        uu, vv = np.meshgrid((cols + 0.5) * W / mask_w, (rows + 0.5) * H / mask_h)
        pix = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
        d = T[:3, :3] @ np.linalg.solve(self.K[cam], pix)       # ray directions in base_link
        c = T[:3, 3:4]
        with np.errstate(divide='ignore', invalid='ignore'):
            s = -c[2] / d[2]
        g = c + s * d
        valid = (d[2] < -1e-6) & (np.hypot(g[0], g[1]) < self.max_range)
        gx = np.where(valid, g[0], np.nan).reshape(len(rows), len(cols))
        gy = np.where(valid, g[1], np.nan).reshape(len(rows), len(cols))
        self.lut[cam] = (step, gx, gy)
        self.get_logger().info(f'{cam}: IPM table {len(cols)}x{len(rows)} px, '
                               f'{np.isfinite(gx).mean() * 100:.0f}% of pixels hit the ground within {self.max_range} m')

    def on_mask(self, cam, msg):
        lat = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
        self.mask_bytes.append((time.monotonic(), len(msg.data), lat))
        if cam not in self.K or cam in self.disabled:
            return
        try:
            if cam not in self.lut:
                self.build_lut(cam, msg.width, msg.height, msg.header.frame_id or f'{cam}/camera_optical_link')
            t_mb = self.tf_buffer.lookup_transform('map', 'base_link', Time.from_msg(msg.header.stamp))
        except TransformException:
            self.pending.add(cam, msg)   # TF for this instant not received yet: retry shortly
            return
        self.process_mask(cam, msg, t_mb)

    def retry_mask(self, cam, msg):
        t_mb = self.tf_buffer.lookup_transform('map', 'base_link', Time.from_msg(msg.header.stamp))
        self.process_mask(cam, msg, t_mb)

    def process_mask(self, cam, msg, t_mb):
        T_map_base = geo.transform_msg_to_T(t_mb.transform)
        self.recentre(T_map_base[0, 3], T_map_base[1, 3])
        self.apply_decay(Time.from_msg(msg.header.stamp).nanoseconds * 1e-9)
        self.last_stamp = msg.header.stamp

        step, gx, gy = self.lut[cam]
        mask = decode_mask(msg)
        if mask is None:
            self.get_logger().warn(f'{cam}: cannot decode mask', throttle_duration_sec=5.0)
            return
        mask = mask[::step, ::step][:gx.shape[0], :gx.shape[1]]
        if time.monotonic() - self.last_small.get(cam, 0) > 0.5:   # previews for the dashboard, 2 Hz
            self.last_small[cam] = time.monotonic()
            small = Image(header=msg.header, height=mask.shape[0], width=mask.shape[1],
                          encoding='mono8', step=mask.shape[1])
            small.data = np.ascontiguousarray(mask).tobytes()
            self.small_pub[cam].publish(small)

        free = np.isin(mask, FREE_CLASSES) & np.isfinite(gx)
        obst = np.isin(mask, OBSTACLE_CLASSES)
        # per column: the lowest (nearest) obstacle row; -1 if the column has none
        rows = np.arange(mask.shape[0])[:, None]
        first_obst = np.where(obst, rows, -1).max(axis=0)
        below = rows > first_obst[None, :]          # pixels nearer than the first obstacle
        free &= below
        cols = np.nonzero(first_obst >= 0)[0]
        contact_r = first_obst[cols]
        ok = np.isfinite(gx[contact_r, cols])
        occ_x, occ_y = gx[contact_r[ok], cols[ok]], gy[contact_r[ok], cols[ok]]

        self.add_evidence(T_map_base, gx[free], gy[free], self.l_free)
        self.add_evidence(T_map_base, occ_x, occ_y, self.l_occ)

    def on_objects(self, msg):
        """Lifted 3D boxes: their footprint is occupied."""
        if self.origin is None:
            return
        try:
            t_mb = self.tf_buffer.lookup_transform('map', msg.header.frame_id, Time.from_msg(msg.header.stamp))
        except TransformException:
            return
        T = geo.transform_msg_to_T(t_mb.transform)
        poly_mask = np.zeros((self.n, self.n), dtype=np.uint8)
        for o in msg.objects:
            p = o.kinematics.pose_with_covariance.pose
            yaw = geo.quat_to_yaw(geo.ros_to_quat(p.orientation))
            corners = geo.box_corners_bev(p.position.x, p.position.y, yaw,
                                          o.shape.dimensions.x, o.shape.dimensions.y)
            pts = [(T @ np.array([x, y, 0, 1]))[:2] for x, y in corners]
            cells = np.array([[(x - self.origin[0]) / self.res, (y - self.origin[1]) / self.res]
                              for x, y in pts], dtype=np.int32)
            cv2.fillConvexPoly(poly_mask, cells, 1)
        self.logodds[poly_mask > 0] = np.clip(self.logodds[poly_mask > 0] + self.l_occ, self.l_min, self.l_max)

    # ---------------------------------------------------------------- grid bookkeeping
    def recentre(self, ex, ey):
        """Keep the car in the middle: shift the array by whole cells when it moves."""
        half = self.n * self.res / 2
        new_origin = (math.floor((ex - half) / self.res) * self.res,
                      math.floor((ey - half) / self.res) * self.res)
        if self.origin is None:
            self.origin = new_origin
            return
        dx = int(round((new_origin[0] - self.origin[0]) / self.res))
        dy = int(round((new_origin[1] - self.origin[1]) / self.res))
        if dx == 0 and dy == 0:
            return
        shifted = np.zeros_like(self.logodds)
        src = self.logodds[max(0, dy):self.n + min(0, dy), max(0, dx):self.n + min(0, dx)]
        shifted[max(0, -dy):max(0, -dy) + src.shape[0], max(0, -dx):max(0, -dx) + src.shape[1]] = src
        self.logodds = shifted
        self.origin = new_origin

    def apply_decay(self, t):
        if self.last_t is not None and t > self.last_t:
            self.logodds *= self.decay ** (t - self.last_t)
        self.last_t = t

    def add_evidence(self, T_map_base, xs, ys, delta):
        if xs.size == 0:
            return
        P = T_map_base @ np.vstack([xs, ys, np.zeros_like(xs), np.ones_like(xs)])
        ci = np.floor((P[0] - self.origin[0]) / self.res).astype(int)
        ri = np.floor((P[1] - self.origin[1]) / self.res).astype(int)
        ok = (ci >= 0) & (ci < self.n) & (ri >= 0) & (ri < self.n)
        # one update per cell per frame, however many pixels landed in it
        flat = np.unique(ri[ok] * self.n + ci[ok])
        lo = self.logodds.ravel()
        lo[flat] = np.clip(lo[flat] + delta, self.l_min, self.l_max)

    def publish(self):
        if self.origin is None or self.last_stamp is None:
            return
        g = OccupancyGrid()
        g.header.stamp = self.last_stamp
        g.header.frame_id = 'map'
        g.info.resolution = float(self.res)
        g.info.width = g.info.height = self.n
        g.info.origin.position.x, g.info.origin.position.y = map(float, self.origin)
        g.info.origin.orientation.w = 1.0
        p = 1.0 / (1.0 + np.exp(-self.logodds))          # log-odds -> probability
        g.data = np.round(p * 100).astype(np.int8).ravel().tolist()
        self.pub.publish(g)


def main():
    rclpy.init()
    rclpy.spin(CameraOccupancyGrid())


if __name__ == '__main__':
    main()
