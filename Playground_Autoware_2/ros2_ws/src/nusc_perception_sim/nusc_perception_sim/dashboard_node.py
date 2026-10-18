"""Live web dashboard: http://localhost:8080

Two halves in one process:
  * a ROS 2 node (spun in a background thread) that listens to every pipeline stage,
    measures rate / latency / bandwidth, keeps the latest objects and the grid, and
    owns the `ros2 bag play` process so the browser can pause, seek and switch scenes;
  * an aiohttp web server (asyncio, main thread) that serves dashboard/static/ and
    pushes state to the browser over one WebSocket.

WebSocket protocol (server -> browser)
  text   {"type": "state", ...}        ~10 Hz: stats, objects, ego pose, player, eval
  text   {"type": "scenes", ...}       list of nuScenes scenes + which have a bag
  binary 0x01 <json len u32><json><jpeg>  one camera frame + its overlays
  binary 0x02 <json len u32><json><png>   occupancy grid image + its placement
(browser -> server)  {"cmd": "pause" | "resume" | "rate" | "seek" | "scene" | "restart"
                      | "cameras" | "loop", ...}
"""
import asyncio
import json
import re
import math
import os
import shutil
import signal
import struct
import subprocess
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
import yaml
from aiohttp import WSMsgType, web
from ament_index_python.packages import get_package_share_directory
from autoware_perception_msgs.msg import DetectedObjects, PredictedObjects, TrackedObjects
from builtin_interfaces.msg import Time as TimeMsg
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from rosbag2_interfaces.srv import Pause, Resume, Seek, SetRate
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from tier4_perception_msgs.msg import DetectedObjectsWithFeature

from . import geometry as geo
from . import labels as lab
from .camera_occupancy_grid import decode_mask  # noqa: F401  (re-exported for experiments)
from .common import on_time_jump_back

SHARE = get_package_share_directory('nusc_perception_sim')


def box_corners_batch(objs):
    """8 corners of every box at once, (N, 8, 3), same corner order as geo.box_corners_3d."""
    a = np.array([[o['x'], o['y'], o['z'], o['yaw'], o['l'], o['w'], o['h']] for o in objs])
    sx = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * 0.5
    sy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * 0.5
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * 0.5
    lx, ly, lz = a[:, 4:5] * sx, a[:, 5:6] * sy, a[:, 6:7] * sz
    c, s = np.cos(a[:, 3:4]), np.sin(a[:, 3:4])
    return np.stack([a[:, 0:1] + c * lx - s * ly, a[:, 1:2] + s * lx + c * ly, a[:, 2:3] + lz], axis=2)


_NAN = re.compile(r'\bNaN\b|-?Infinity')


def to_json(o):
    """json.dumps, with NaN / inf (invalid JSON, e.g. a tracker's unknown score) turned into null."""
    return _NAN.sub('null', json.dumps(o))


def raw_stamp(raw):
    """header.stamp of a serialized message without deserializing it.

    Every message here starts with std_msgs/Header, and in CDR (the DDS wire format) that
    is: 4 bytes encapsulation, int32 sec, uint32 nanosec. Decoding a full message in
    Python costs ~1 ms; this costs ~1 us. Matters at ~250 messages/s.
    """
    sec, nsec = struct.unpack_from('<iI', raw, 4)
    return TimeMsg(sec=sec, nanosec=nsec)


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class StageStats:
    """Rate, latency and bandwidth of one pipeline stage over a sliding window."""

    def __init__(self, window=2.0):
        self.window = window
        self.events = deque()   # (wall time, latency s, bytes)
        self.count = 0
        self.last_wall = 0.0
        # written by the ROS thread, read by the web-server thread
        self.lock = threading.Lock()

    def add(self, latency, nbytes):
        now = time.monotonic()
        with self.lock:
            self.events.append((now, latency, nbytes))
            self.count += 1
            self.last_wall = now

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            while self.events and now - self.events[0][0] > self.window:
                self.events.popleft()
            events = list(self.events)
        n = len(events)
        lat = [e[1] for e in events if e[1] is not None]
        return {
            'hz': n / self.window,
            'latency_ms': float(np.median(lat) * 1000) if lat else None,
            'bytes_per_s': sum(e[2] for e in events) / self.window,
            'count': self.count,
            'age_s': now - self.last_wall if self.last_wall else None,
        }


class DashboardNode(Node):
    def __init__(self):
        super().__init__('dashboard')
        with open(os.path.join(SHARE, 'config', 'cameras.yaml')) as f:
            cfg = yaml.safe_load(f)
        self.cam_cfg = cfg['cameras']
        self.declare_parameter('bag', os.path.expanduser('~/data/bags/scene-0061'))
        self.declare_parameter('rate', 1.0)
        self.declare_parameter('cameras', list(self.cam_cfg.keys()))
        self.declare_parameter('start_delay', 15.0)
        self.declare_parameter('port', 8080)
        self.declare_parameter('image_hz', 5.0)
        self.declare_parameter('dataroot', os.path.expanduser('~/data/nuscenes'))
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.bag = os.path.expanduser(gp('bag'))
        self.rate = float(gp('rate'))
        self.cameras = list(gp('cameras'))
        self.start_delay = float(gp('start_delay'))
        self.port = int(gp('port'))
        self.image_period = 1.0 / float(gp('image_hz'))
        self.dataroot = gp('dataroot')

        self.lock = threading.Lock()
        self.tf_buffer = Buffer(cache_time=Duration(seconds=30))
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.stats = {k: StageStats() for k in
                      ['replay', 'decompress', 'yolox', 'mask', 'lifter', 'tracker', 'predictor', 'grid', 'evaluator']}
        self.K, self.img_wh = {}, {}
        self.rois_raw = {}                 # cam -> latest serialized rois
        self.pending_raw = {}              # key -> (serialized msg, type), not yet decoded
        self.grid_raw = None
        self.objects = {'gt': None, 'lifted': None, 'tracked': None, 'predicted': None}
        self.ego = None                    # (x, y, yaw) in map, latest
        self.sim_now = None
        self.clock_ref = None              # (wall time received, sim time) of the latest /clock
        self.eval_summary = None
        self.gpu = None
        self.frame_queue = deque(maxlen=12)  # binary frames waiting for the websocket
        self.grid_dirty = False
        self.last_img_sent = {}
        self.mask_small = {}
        self.last_frames = {}
        self.last_grid_frame = None
        self.mask_stats = None
        self.disabled = set()
        self.player = None
        self.tracker = None
        self.player_state = {'paused': False, 'rate': self.rate, 'status': 'starting', 'loop': True}
        self.bag_info = self.read_bag_info(self.bag)

        best_effort = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        # Callbacks in one group run one at a time. /clock gets its own group so it is never
        # stuck behind image callbacks (a stale clock makes every latency read 0).
        self.clock_group = MutuallyExclusiveCallbackGroup()
        self.image_group = MutuallyExclusiveCallbackGroup()   # heavy: JPEG + overlays
        self.light_group = ReentrantCallbackGroup()            # small messages, run in parallel
        self.info_subs = {}
        for cam in self.cameras:
            i = cam.replace('camera', '')
            self.create_subscription(CompressedImage, f'/sensing/camera/{cam}/image_raw/compressed',
                                     lambda m, c=cam: self.on_image(c, m), best_effort, raw=True,
                                     callback_group=self.image_group)
            self.info_subs[cam] = self.create_subscription(
                CameraInfo, f'/sensing/camera/{cam}/camera_info', lambda m, c=cam: self.on_info(c, m), best_effort)
            self.create_subscription(DetectedObjectsWithFeature, f'/perception/object_recognition/detection/rois{i}',
                                     lambda m, info, c=cam: self.on_rois(c, m, info), 10, raw=True, callback_group=self.light_group)
            self.create_subscription(Image, f'/debug/occupancy/mask_small/{cam}',
                                     lambda m, c=cam: self.mask_small.__setitem__(c, m), 1, callback_group=self.light_group)
        self.create_subscription(DetectedObjects, '/ground_truth/objects',
                                 lambda m: self.on_objects('gt', m), 10, callback_group=self.light_group)
        self.create_subscription(DetectedObjects, '/perception/object_recognition/detection/objects',
                                 lambda m, info: self.on_generic('lifter', DetectedObjects, m, 'lifted', info), 10, raw=True, callback_group=self.light_group)
        self.create_subscription(TrackedObjects, '/perception/object_recognition/tracking/objects',
                                 lambda m, info: self.on_generic('tracker', TrackedObjects, m, 'tracked', info), 10, raw=True, callback_group=self.light_group)
        self.create_subscription(PredictedObjects, '/perception/object_recognition/objects',
                                 lambda m, info: self.on_generic('predictor', PredictedObjects, m, 'predicted', info), 10, raw=True, callback_group=self.light_group)
        self.create_subscription(OccupancyGrid, '/perception/occupancy_grid_map/map',
                                 lambda m, info: self.on_generic('grid', OccupancyGrid, m, 'grid', info), 1, raw=True, callback_group=self.light_group)
        self.create_subscription(String, '/evaluation/summary', self.on_eval, 1, callback_group=self.light_group)
        # mask bandwidth is measured by the grid node, which receives the masks anyway
        self.create_subscription(String, '/debug/occupancy/mask_stats', self.on_mask_stats, 1,
                                 callback_group=self.light_group)
        self.create_subscription(Clock, '/clock', self.on_clock, best_effort, callback_group=self.clock_group)
        self.disabled_pub = self.create_publisher(String, '/sim/disabled_cameras',
                                                  QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.srv = {
            'pause': self.create_client(Pause, '/rosbag2_player/pause'),
            'resume': self.create_client(Resume, '/rosbag2_player/resume'),
            'rate': self.create_client(SetRate, '/rosbag2_player/set_rate'),
            'seek': self.create_client(Seek, '/rosbag2_player/seek'),
        }
        # poll_gpu / watch_player run from the web server loop on WALL time: a ROS timer
        # would follow sim time, which stops when the bag ends (and then nobody restarts it)
        # Switching to a scene recorded earlier makes sim time jump back. tf2 then rejects the
        # new poses as "data from the past" (TF_OLD_DATA) and nothing can be placed on screen.
        on_time_jump_back(self, self.tf_buffer, self.reset_view)
        self.start_player(delay=self.start_delay)

    # ------------------------------------------------------------------ helpers
    def sim_latency(self, stamp, info=None):
        """Time from sensor capture (header.stamp) until this message reached us, in sim seconds.

        Uses the DDS *reception* timestamp, not "now": if this Python process is busy and
        handles the callback late, that delay is ours, not the pipeline's.
        """
        if self.clock_ref is None:
            return None
        wall0, sim0 = self.clock_ref
        recv = info['received_timestamp'] * 1e-9 if info else time.time()
        rate = 0.0 if self.player_state['paused'] else self.player_state['rate']
        return max(0.0, sim0 + (recv - wall0) * rate - stamp_s(stamp))

    def T_map(self, frame, stamp):
        """4x4 frame -> map at stamp, or None."""
        if frame == 'map':
            return np.eye(4)
        try:
            t = self.tf_buffer.lookup_transform('map', frame, Time.from_msg(stamp))
        except TransformException:
            return None
        return geo.transform_msg_to_T(t.transform)

    @staticmethod
    def read_bag_info(uri):
        try:
            import rosbag2_py
            meta = rosbag2_py.Info().read_metadata(uri, 'mcap')
            return {'start': meta.starting_time.nanoseconds * 1e-9, 'duration': meta.duration.nanoseconds * 1e-9}
        except Exception:  # noqa: BLE001 (bag missing or unreadable: just no progress bar)
            return {'start': None, 'duration': None}

    # ------------------------------------------------------------------ callbacks
    def on_clock(self, msg, info):
        self.sim_now = stamp_s(msg.clock)
        self.clock_ref = (info['received_timestamp'] * 1e-9, self.sim_now)

    def on_info(self, cam, msg):
        if cam in self.K:
            return
        self.K[cam] = np.array(msg.k).reshape(3, 3)
        self.img_wh[cam] = (msg.width, msg.height)


    def on_image(self, cam, raw):
        # count bytes for every image, but only decode the ones we forward to the browser
        self.stats['replay'].add(0.0, len(raw))
        w, h = self.img_wh.get(cam, (1600, 900))
        # the decompressor turns each JPEG into raw BGR8: this is the bandwidth it creates
        self.stats['decompress'].add(None, w * h * 3)
        now = time.monotonic()
        if now - self.last_img_sent.get(cam, 0) < self.image_period:
            return
        self.last_img_sent[cam] = now
        msg = deserialize_message(raw, CompressedImage)
        self.materialize()
        try:
            ego = self.ego_at(msg.header.stamp)
            if ego is not None:
                self.ego = ego
            meta = {'cam': cam, 'stamp': stamp_s(msg.header.stamp), 'overlays': self.overlays(cam, msg.header.stamp)}
        except Exception as e:  # noqa: BLE001 (never let a drawing problem kill the stream)
            self.get_logger().warn(f'overlay failed: {e}', throttle_duration_sec=5.0)
            meta = {'cam': cam, 'stamp': stamp_s(msg.header.stamp), 'overlays': {}}
        mask = self.mask_small.get(cam)
        if mask is not None:
            m = np.frombuffer(mask.data, dtype=np.uint8).reshape(mask.height, mask.width)
            meta['mask'] = {'w': mask.width, 'h': mask.height,
                            'rle': self.rle(m)}
        j = to_json(meta).encode()
        frame = b'\x01' + struct.pack('<I', len(j)) + j + bytes(msg.data)
        self.last_frames[cam] = frame      # a page opened while paused still sees the cameras
        self.frame_queue.append(frame)

    @staticmethod
    def rle(m):
        """Run-length encode a small class mask for the browser: [value, count, value, count, ...]."""
        flat = m.ravel()
        idx = np.flatnonzero(np.diff(flat)) + 1
        starts = np.concatenate([[0], idx])
        counts = np.diff(np.concatenate([starts, [flat.size]]))
        return np.stack([flat[starts], counts], 1).ravel().tolist()

    def ego_at(self, stamp):
        T = self.T_map('base_link', stamp)
        if T is None:
            return None
        return (T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0]))

    def on_rois(self, cam, raw, info):
        self.stats['yolox'].add(self.sim_latency(raw_stamp(raw), info), len(raw))
        self.rois_raw[cam] = raw     # decoded only when this camera's frame is sent

    def decode_rois(self, cam):
        raw = self.rois_raw.get(cam)
        if raw is None:
            return []
        msg = deserialize_message(raw, DetectedObjectsWithFeature)
        boxes = []
        for fo in msg.feature_objects:
            r = fo.feature.roi
            c = fo.object.classification[0] if fo.object.classification else None
            boxes.append([r.x_offset, r.y_offset, r.width, r.height,
                          lab.NAMES.get(c.label, 'other') if c else 'other', round(c.probability, 2) if c else 0])
        return boxes

    def on_generic(self, stage, msg_type, raw, key=None, info=None):
        self.stats[stage].add(self.sim_latency(raw_stamp(raw), info), len(raw))
        with self.lock:
            if key == 'grid':
                self.grid_raw = raw
                self.grid_dirty = True
            elif key is not None:
                self.pending_raw[key] = (raw, msg_type)   # decoded at most ~10x/s in materialize()

    def materialize(self):
        """Decode the newest pending object messages (called when something needs them)."""
        with self.lock:
            pending, self.pending_raw = self.pending_raw, {}
        for key, (raw, msg_type) in pending.items():
            self.on_objects(key, deserialize_message(raw, msg_type))

    def on_objects(self, key, msg):
        """Store objects in the map frame, as plain dicts the browser can draw."""
        T = self.T_map(msg.header.frame_id, msg.header.stamp)
        if T is None:
            return
        out = []
        for o in msg.objects:
            if key == 'predicted':
                k = o.kinematics
                pose, twist = k.initial_pose_with_covariance.pose, k.initial_twist_with_covariance.twist
            else:
                pose, twist = o.kinematics.pose_with_covariance.pose, o.kinematics.twist_with_covariance.twist
            p = T @ np.array([pose.position.x, pose.position.y, pose.position.z, 1.0])
            yaw = geo.quat_to_yaw(geo.ros_to_quat(pose.orientation)) + math.atan2(T[1, 0], T[0, 0])
            d = {'x': round(p[0], 2), 'y': round(p[1], 2), 'z': round(p[2], 2), 'yaw': round(yaw, 3),
                 'l': round(o.shape.dimensions.x, 2), 'w': round(o.shape.dimensions.y, 2),
                 'h': round(o.shape.dimensions.z, 2),
                 'label': lab.NAMES.get(o.classification[0].label, '?') if o.classification else '?',
                 'score': round(float(o.existence_probability), 2)}
            if key in ('tracked', 'predicted'):
                d['id'] = bytes(o.object_id.uuid).hex()[:6]
                v = math.hypot(twist.linear.x, twist.linear.y)
                d['v'] = round(v, 2)
                d['vyaw'] = round(yaw + math.atan2(twist.linear.y, twist.linear.x), 3)
            if key == 'predicted' and o.kinematics.predicted_paths:
                d['path'] = [[round(q.position.x, 2), round(q.position.y, 2)]
                             for q in o.kinematics.predicted_paths[0].path]
            if key == 'lifted':
                cov = o.kinematics.pose_with_covariance.covariance
                d['sigma'] = round(math.sqrt(max(cov[0], cov[7])), 2)
            out.append(d)
        with self.lock:
            self.objects[key] = {'stamp': stamp_s(msg.header.stamp), 'objects': out}

    def on_mask_stats(self, msg):
        self.mask_stats = json.loads(msg.data)

    def on_eval(self, msg):
        self.stats['evaluator'].add(None, len(msg.data))
        self.eval_summary = json.loads(msg.data)

    # ------------------------------------------------------------------ overlays
    def overlays(self, cam, stamp):
        """Project 3D boxes (map frame) into one camera image at its capture time."""
        if cam not in self.K:
            return {}
        T_map_cam = self.T_map(f'{cam}/camera_optical_link', stamp)
        if T_map_cam is None:
            return {}
        T_cam_map = geo.invert_T(T_map_cam)
        K = self.K[cam]
        W, H = self.img_wh[cam]
        out = {}
        with self.lock:
            sets = {k: v for k, v in self.objects.items() if k in ('gt', 'lifted', 'tracked') and v}
        out['rois'] = self.decode_rois(cam)
        for key, s in sets.items():
            objs = s['objects']
            if not objs:
                out[key] = []
                continue
            corners = box_corners_batch(objs)                       # (N, 8, 3) in map
            uv, depth = geo.project_points(K, T_cam_map, corners.reshape(-1, 3).T)
            uv = uv.T.reshape(-1, 8, 2)
            depth = depth.reshape(-1, 8)
            ok = (depth > 0.5).all(1) & (uv[..., 0].max(1) > 0) & (uv[..., 0].min(1) < W)                 & (uv[..., 1].max(1) > 0) & (uv[..., 1].min(1) < H)
            polys = [{'uv': np.round(uv[n], 1).tolist(), 'label': objs[n]['label'], 'id': objs[n].get('id')}
                     for n in np.nonzero(ok)[0]]
            out[key] = polys
        return out

    # ------------------------------------------------------------------ state for the browser
    def state(self):
        self.materialize()
        with self.lock:
            objs = {k: v for k, v in self.objects.items()}
        start, dur = self.bag_info['start'], self.bag_info['duration']
        prog = None
        if self.sim_now is not None and start:
            prog = min(max(self.sim_now - start, 0.0), dur or 0.0)
        return {
            'type': 'state',
            'sim_time': self.sim_now,
            'ego': self.ego,
            'stats': self.all_stats(),
            'objects': objs,
            'eval': self.eval_summary,
            'gpu': self.gpu,
            'player': {**self.player_state, 'bag': os.path.basename(self.bag),
                       'progress': prog, 'duration': dur},
            'cameras': self.cameras,
            'cam_grid': {c: self.cam_cfg[c]['grid'] for c in self.cameras},
            'cam_channel': {c: self.cam_cfg[c]['nuscenes_channel'] for c in self.cameras},
            'disabled': sorted(self.disabled),
            'cam_fov': self.cam_fov(),
        }

    def cam_fov(self):
        """Viewing direction (yaw relative to the car) and horizontal FoV of each camera."""
        out = {}
        for cam in self.cameras:
            if cam not in self.K:
                continue
            try:
                t = self.tf_buffer.lookup_transform('base_link', f'{cam}/camera_optical_link', Time())
            except TransformException:
                continue
            R = geo.transform_msg_to_T(t.transform)[:3, :3]
            W = self.img_wh[cam][0]
            out[cam] = {'yaw': math.atan2(R[1, 2], R[0, 2]),          # optical z axis = viewing direction
                        'hfov': 2 * math.atan(W / (2 * self.K[cam][0, 0]))}
        return out

    def all_stats(self):
        out = {k: v.snapshot() for k, v in self.stats.items()}
        if self.mask_stats:
            out['mask'].update(self.mask_stats)
        return out

    def grid_frame(self):
        """Occupancy grid -> small RGBA PNG (free green, occupied red, unknown transparent)."""
        with self.lock:
            raw, self.grid_dirty = self.grid_raw, False
        if raw is None:
            return None
        g = deserialize_message(raw, OccupancyGrid)
        n = g.info.width
        p = np.array(g.data, dtype=np.int16).reshape(g.info.height, n)
        rgba = np.zeros((g.info.height, n, 4), dtype=np.uint8)
        occ = np.clip((p - 50) / 50.0, 0, 1)
        free = np.clip((50 - p) / 50.0, 0, 1)
        rgba[..., 0] = (230 * occ + 40 * free).astype(np.uint8)
        rgba[..., 1] = (60 * occ + 200 * free).astype(np.uint8)
        rgba[..., 2] = (60 * occ + 120 * free).astype(np.uint8)
        rgba[..., 3] = (np.maximum(occ, free) * 200).astype(np.uint8)
        ok, png = cv2.imencode('.png', cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        meta = {'ox': g.info.origin.position.x, 'oy': g.info.origin.position.y,
                'res': g.info.resolution, 'w': n, 'h': g.info.height}
        j = json.dumps(meta).encode()
        return b'\x02' + struct.pack('<I', len(j)) + j + png.tobytes()

    # ------------------------------------------------------------------ GPU
    def poll_gpu(self):
        if not shutil.which('nvidia-smi'):
            return
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2).stdout
            u, m, t = [float(x) for x in out.strip().split(',')]
            self.gpu = {'util': u, 'mem_mb': m, 'mem_total_mb': t}
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ bag player
    def start_tracker(self):
        """(Re)start Autoware's tracker: it keeps old tracks when sim time jumps back."""
        self.stop_proc(self.tracker)
        self.tracker = subprocess.Popen(['ros2', 'launch', 'nusc_perception_sim', 'tracker.launch.py'],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        stdin=subprocess.DEVNULL, start_new_session=True)

    @staticmethod
    def stop_proc(proc):
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)

    def start_player(self, delay=0.0):
        self.stop_player()
        self.start_tracker()
        delay = max(delay, 2.0)   # give the fresh tracker time to start
        if not os.path.isdir(self.bag):
            self.player_state['status'] = f'no bag at {self.bag}'
            return
        self.bag_info = self.read_bag_info(self.bag)
        self.tf_buffer.clear()   # also on restarts within a scene; static transforms are kept
        self.reset_view()
        cmd = ['ros2', 'bag', 'play', self.bag, '--clock', '50', '--rate', str(self.player_state['rate'])]
        if delay > 0:
            cmd += ['--delay', str(delay)]
        self.player = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        self.player_state.update(status=f'starting in {delay:.0f} s (tracker, detectors)', paused=False)
        self.player_started = time.monotonic()
        self.player_delay = delay

    def stop_player(self):
        self.stop_proc(self.player)
        self.player = None

    def drop_info_subs(self):
        """Intrinsics never change: stop receiving 12 camera_info messages/s per camera."""
        for cam in [c for c in self.info_subs if c in self.K]:
            self.destroy_subscription(self.info_subs.pop(cam))

    def watch_player(self):
        self.drop_info_subs()
        if self.player is None:
            return
        if self.player.poll() is not None:
            if self.player_state['loop']:
                self.player_state['status'] = 'restarting (loop)'
                self.start_player(delay=1.0)
            else:
                self.player_state['status'] = 'finished'
                self.player = None
        elif self.player_state['status'].startswith('starting in') and \
                time.monotonic() - self.player_started > self.player_delay:
            self.player_state['status'] = 'paused' if self.player_state['paused'] else 'playing'

    def call(self, name, req):
        cli = self.srv[name]
        if not cli.service_is_ready():
            return False
        cli.call_async(req)
        return True

    def handle_command(self, cmd):
        c = cmd.get('cmd')
        if c == 'pause' and self.call('pause', Pause.Request()):
            self.player_state.update(paused=True, status='paused')
        elif c == 'resume' and self.call('resume', Resume.Request()):
            self.player_state.update(paused=False, status='playing')
        elif c == 'rate':
            r = float(cmd['value'])
            self.player_state['rate'] = r
            self.call('rate', SetRate.Request(rate=r))
        elif c == 'seek' and self.bag_info['start']:
            t = self.bag_info['start'] + float(cmd['value'])
            if self.sim_now is not None and t < self.sim_now:
                self.start_tracker()   # going back in time: old tracks would be wrong
            self.call('seek', Seek.Request(time=TimeMsg(sec=int(t), nanosec=int((t % 1) * 1e9))))
        elif c == 'restart':
            self.start_player(delay=1.0)
        elif c == 'loop':
            self.player_state['loop'] = bool(cmd['value'])
        elif c == 'scene':
            self.switch_scene(cmd['value'])
        elif c == 'cameras':
            self.disabled = set(cmd['disabled'])
            self.disabled_pub.publish(String(data=','.join(sorted(self.disabled))))

    def reset_view(self):
        """Forget everything shown from the previous scene / time line."""
        with self.lock:
            for k in self.objects:
                self.objects[k] = None
            self.grid_raw = None
            self.rois_raw.clear()
            self.pending_raw.clear()
        self.last_frames.clear()
        self.last_grid_frame = None
        self.ego = None

    def switch_scene(self, name):
        bag = os.path.join(os.path.dirname(self.bag), name)
        self.bag = bag
        if not os.path.isdir(bag):
            self.player_state['status'] = f'converting {name} (about 15 s)...'
            self.stop_player()

            def convert():
                subprocess.run(['ros2', 'run', 'nusc_perception_sim', 'nuscenes_to_bag', '--dataroot',
                                self.dataroot, '--scene', name, '--out', bag],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.start_player(delay=1.0)
            threading.Thread(target=convert, daemon=True).start()
        else:
            self.start_player(delay=1.0)

    def scenes(self):
        path = os.path.join(self.dataroot, 'v1.0-mini', 'scene.json')
        try:
            with open(path) as f:
                rows = json.load(f)
        except OSError:
            rows = []
        bags_dir = os.path.dirname(self.bag)
        return {'type': 'scenes', 'current': os.path.basename(self.bag),
                'scenes': [{'name': s['name'], 'description': s['description'],
                            'has_bag': os.path.isdir(os.path.join(bags_dir, s['name']))} for s in rows]}


# ====================================================================== web server
async def run_server(node):
    static = os.path.join(SHARE, 'dashboard', 'static')
    clients = set()

    async def index(_request):
        return web.FileResponse(os.path.join(static, 'index.html'))

    async def ws_handler(request):
        ws = web.WebSocketResponse(max_msg_size=0, compress=False)
        await ws.prepare(request)
        clients.add(ws)
        await ws.send_str(json.dumps(node.scenes()))
        await ws.send_str(to_json(node.state()))
        for frame in list(node.last_frames.values()) + ([node.last_grid_frame] if node.last_grid_frame else []):
            await ws.send_bytes(frame)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        cmd = json.loads(msg.data)
                        node.handle_command(cmd)
                        if cmd.get('cmd') == 'scene':
                            await asyncio.sleep(0.2)
                            await ws.send_str(json.dumps(node.scenes()))
                    except Exception as e:  # noqa: BLE001
                        node.get_logger().warn(f'bad command {msg.data}: {e}')
        finally:
            clients.discard(ws)
        return ws

    async def broadcast(data):
        for ws in list(clients):
            try:
                if isinstance(data, bytes):
                    await ws.send_bytes(data)
                else:
                    await ws.send_str(data)
            except Exception:  # noqa: BLE001  (client went away)
                clients.discard(ws)

    async def housekeeping():
        loop = asyncio.get_running_loop()
        while True:
            node.watch_player()
            await loop.run_in_executor(None, node.poll_gpu)   # nvidia-smi takes ~100 ms
            await asyncio.sleep(0.5)

    async def pump():
        last_state = last_grid = 0.0
        asyncio.get_running_loop().create_task(housekeeping())
        while True:
            while node.frame_queue:
                await broadcast(node.frame_queue.popleft())
            now = time.monotonic()
            try:
                if now - last_state > 0.1:
                    last_state = now
                    await broadcast(to_json(node.state()))
                if node.grid_dirty and now - last_grid > 0.25:
                    last_grid = now
                    g = node.grid_frame()
                    if g:
                        node.last_grid_frame = g
                        await broadcast(g)
            except Exception as e:  # noqa: BLE001  (one bad update must never stop the dashboard)
                node.get_logger().warn(f'state update failed: {e!r}', throttle_duration_sec=5.0)
            await asyncio.sleep(0.02)

    app = web.Application()
    app.router.add_get('/', index)
    app.router.add_get('/ws', ws_handler)
    async def static_file(request):
        # only the files that exist in dashboard/static (they may be symlinks with --symlink-install)
        name = request.match_info['name']
        if name not in os.listdir(static):
            raise web.HTTPNotFound()
        return web.FileResponse(os.path.realpath(os.path.join(static, name)))

    app.router.add_get('/static/{name}', static_file)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, '0.0.0.0', node.port).start()
    node.get_logger().info(f'dashboard on http://localhost:{node.port}')
    await pump()


def main():
    rclpy.init()
    node = DashboardNode()
    # Single-threaded on purpose: with Python's GIL extra executor threads add overhead,
    # not speed. (rclpy.experimental.EventsExecutor would be faster but crashes here.)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        asyncio.run(run_server(node))
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_player()
        node.stop_proc(node.tracker)
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
