#!/usr/bin/env python3
"""nuScenes CARLA bridge: the upstream autoware_carla_interface (Autoware 0.52) plus patches.

Nothing upstream is edited; this module patches it at import time and then runs the
upstream main loop. What the patches add:

1. Calibration in ROS convention. Our sensor kit stores base_link poses with y LEFT (the
   same file feeds the URDF/TF). Upstream assumes CARLA coordinates (y right) in that file.
2. Generic blueprint attributes. Every key in a sensor's `parameters` that the CARLA
   blueprint knows is applied (sensor_tick, radar FOV/range, ...).
3. Radar. CARLA radar returns of all radars are ego-motion compensated, clustered and
   published as autoware_perception_msgs/DetectedObjects on /sensing/radar/detected_objects.
4. Ground truth. Optional PredictedObjects of all CARLA vehicles/walkers (GT perception mode)
   and, always, TrafficLightGroupArray from CARLA light states (ids from
   maps/<town>/traffic_light_id_map.json).
5. Scenario world setup inside this process (the only CARLA client): weather, seeded
   background vehicles (Traffic Manager, sync mode) and walkers, ego spawn point.
6. Event sensors: collisions, lane invasions, red-light crossings, published as JSON on
   /baseline/events, plus per-tick timing on /baseline/tick_stats.
7. Lockstep (optional): before each tick, wait (wall clock, bounded) until the listed
   Autoware outputs are no older than a max lag in SIM time. This emulates "Autoware on a
   computer fast enough to keep that latency", independent of laptop load.
"""
import json
import math
import os
import random
import threading
import time
import uuid

import carla
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from autoware_carla_interface import carla_autoware as ca
from autoware_carla_interface import carla_ros as cr
from autoware_carla_interface.modules import carla_wrapper as cw
from autoware_carla_interface.modules import sensor_kit_loader as skl
from autoware_carla_interface.modules.carla_data_provider import CarlaDataProvider
from autoware_carla_interface.modules.carla_data_provider import GameTime

from autoware_perception_msgs.msg import (
    DetectedObject, DetectedObjects, ObjectClassification, PredictedObject,
    PredictedObjects, PredictedPath, Shape, TrafficLightElement, TrafficLightGroup,
    TrafficLightGroupArray)
from autoware_planning_msgs.msg import Trajectory
from autoware_control_msgs.msg import Control
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from transforms3d.euler import euler2quat

EXT = None  # the single BridgeExtension instance


def _stamp(t):
    s = int(t)
    return Time(sec=s, nanosec=int((t - s) * 1e9))


def _quat_yaw(yaw):
    w, x, y, z = euler2quat(0.0, 0.0, yaw)
    from geometry_msgs.msg import Quaternion
    return Quaternion(w=w, x=x, y=y, z=z)


def compensated_radial_speed(carla_velocity, ray_dirs, v_ego, sign=1.0):
    """Radial speed of the reflecting object over ground, per radar detection [m/s].

    carla_velocity: CARLA RadarDetection.velocity = range rate (MEASURED in the node-placement copy:
                    static returns give -(u . v_ego) when the radar fires every world tick), sign +1.
    ray_dirs:       (N, 3) unit vectors sensor -> detection, world frame.
    v_ego:          (3,) ego velocity, world frame (sensor velocity, ego rotation ignored).
    range_rate = (v_obj - v_ego) . u   =>   v_obj . u = range_rate + v_ego . u
    A static object therefore gives ~0, whatever the ego speed.
    """
    return sign * np.asarray(carla_velocity) + np.asarray(ray_dirs) @ np.asarray(v_ego)


# --------------------------------------------------------------------------- patch 1
def _ros_baselink_to_carla_center(self, t):
    """ROS base_link (y left, rad) -> CARLA vehicle centre (y right, deg)."""
    return {
        "x": t["x"] - self.wheelbase / 2.0,
        "y": -t["y"],
        "z": t["z"],
        "roll": math.degrees(t["roll"]),
        "pitch": -math.degrees(t["pitch"]),
        "yaw": -math.degrees(t["yaw"]),
    }


skl.SensorKitLoader._carla_baselink_to_vehicle_center_transform = _ros_baselink_to_carla_center

# --------------------------------------------------------------------------- patch 2
_orig_configure = cw.SensorWrapper._configure_sensor_blueprint


def _configure(self, bp, sensor_type, spec):
    ok = _orig_configure(self, bp, sensor_type, spec)
    for k, v in spec.items():
        if k in ("type", "id", "spawn_point"):
            continue
        if bp.has_attribute(k):
            bp.set_attribute(k, str(v))
    return ok


cw.SensorWrapper._configure_sensor_blueprint = _configure

_orig_callback = cw.CallBack.__call__


def _callback(self, data):
    if isinstance(data, carla.RadarMeasurement):
        self._data_provider.update_sensor(self._tag, data, data.frame)
    else:
        _orig_callback(self, data)


cw.CallBack.__call__ = _callback

# --------------------------------------------------------------------------- patch 8 (A14, 2026-11-20)
# Capture-time stamps. Upstream collects sensor data without blocking and stamps every message with the CURRENT
# tick, so a camera image that arrives one or two ticks after capture (rendering is slower than the LiDAR) was
# stamped 50-100 ms late (MEASURED: 19-74 % of camera frames off the LiDAR stamp, stamp_audit.py). On a real
# vehicle the driver stamps with the exposure / sweep time; here every camera and LiDAR message carries the
# interface's simulation time of the tick it was captured in: current tick time minus (current frame - capture
# frame) x tick length. (carla.SensorData.timestamp cannot be used directly: it counts from the world load, the
# interface's clock from its own first tick; using it put the sensor stamps 5.6 s ahead of /clock, MEASURED, and NDT
# rejected every scan.) A frame captured in the current tick gets exactly the interface's own stamp.
_orig_submit = cr.carla_ros2_interface._submit_to_publish_worker
_tick_dt = []
LIDAR_FRAME = [None]                                           # CARLA frame of the latest LiDAR capture


def _submit_capture_stamp(self, key, fn, *args):
    if len(args) == 3 and hasattr(args[0], "frame") and hasattr(args[0], "raw_data") and self.timestamp is not None:
        if not _tick_dt:
            _tick_dt.append(float(CarlaDataProvider.get_world().get_settings().fixed_delta_seconds or 0.05))
        if self.id_to_sensor_type_map.get(key, "").startswith("sensor.lidar"):
            LIDAR_FRAME[0] = int(args[0].frame)                  # capture phase for the silhouette cameras (A14)
        k = max(0, GameTime.get_frame() - int(args[0].frame))
        args = (args[0], args[1], self.timestamp - k * _tick_dt[0] if k else self.timestamp)
    return _orig_submit(self, key, fn, *args)


cr.carla_ros2_interface._submit_to_publish_worker = _submit_capture_stamp

# patch 10 (A14): lossless sensor publishing. Upstream converts the LiDAR with a Python loop over every point
# (create_cloud, struct.pack_into per point) and 128 successive vstack calls, about 0.2-0.4 s for a 211k-point
# sweep, and its publish worker keeps only the newest frame, so sweeps were silently dropped (MEASURED: LiDAR at
# 6-7.7 Hz instead of 10 in simulation time). The vectorised conversion below writes the identical byte layout
# (x, y, z float32, intensity uint8, return_type uint8, channel uint16; y negated, intensity = clip(i, 0, 1) * 255
# truncated) in one numpy call, and the workers wait for a free slot instead of dropping a frame (the tick loop
# then waits, which only lowers the real-time factor).
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402
from autoware_carla_interface.modules import sensor_publish_worker as spw  # noqa: E402

_PC_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("return_type", "u1"), ("channel", "<u2")])
_PC_FIELDS = [PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
              PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
              PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
              PointField(name="intensity", offset=12, datatype=PointField.UINT8, count=1),
              PointField(name="return_type", offset=13, datatype=PointField.UINT8, count=1),
              PointField(name="channel", offset=14, datatype=PointField.UINT16, count=1)]


def _fast_lidar(self, meas, id_, timestamp=None):
    config = self.sensor_registry.get_sensor(id_)
    publisher = self.pub_lidar.get(id_)
    if not config or publisher is None or publisher.get_subscription_count() == 0:
        return
    header = self.get_msg_header(frame_id=config.frame_id or "base_link", timestamp=timestamp)
    d = np.frombuffer(meas.raw_data, dtype=np.float32).reshape(-1, 4)
    n_ch = int(config.parameters.get("channels", 32))
    ch = np.repeat(np.arange(n_ch, dtype=np.uint16), [meas.get_point_count(i) for i in range(n_ch)])
    s = np.zeros(len(d), dtype=_PC_DTYPE)
    s["x"], s["y"], s["z"] = d[:, 0], -d[:, 1], d[:, 2]
    s["intensity"] = (np.clip(d[:, 3], 0, 1) * 255).astype(np.uint8)
    s["channel"][: len(ch)] = ch[: len(d)]
    publisher.publish(PointCloud2(header=header, height=1, width=len(s), is_dense=False, is_bigendian=False,
                                  fields=_PC_FIELDS, point_step=16, row_step=16 * len(s), data=s.tobytes()))


cr.carla_ros2_interface.lidar = _fast_lidar


def _submit_wait(self, fn, args):
    try:
        self._queue.put((fn, args), timeout=10.0)            # wait for the previous frame to be published
    except Exception:
        self._dropped += 1                                     # wedged publisher: drop as upstream does


spw.SensorPublishWorker.submit = _submit_wait


# patch 11 (A15): upstream SensorInterface.get_data keeps only the newest frame per sensor when two are queued in one
# step (dict overwrite); at 1600 x 900 images arrive later and frames were lost (MEASURED: LiDAR 8.4 Hz, cameras
# 7.1-9.4 Hz instead of 10 in simulation time, carla_checks/stage_rates.py). The extra frame now stays queued and is
# published in the next step, with its own capture stamp (patch 8).
def _get_data_keep(self):
    from queue import Empty
    data, carry = {}, []
    while True:
        try:
            item = self._new_data_buffers.get(block=False)
        except Empty:
            break
        if item[0] in data:
            carry.append(item)
        else:
            data[item[0]] = (item[1], item[2])
    for item in carry:
        self._new_data_buffers.put(item)
    return data


cw.SensorInterface.get_data = _get_data_keep

# patch 9 (A14): LiDAR intensity from the surface class for LiDARs with `intensity_model: semantic` (semantic_lidar.py)
from nusc_carla_bridge import semantic_lidar  # noqa: E402

semantic_lidar.install(cw, cr)

# --------------------------------------------------------------------------- patch 3-6
_CLASS = {
    "car": ObjectClassification.CAR, "van": ObjectClassification.CAR,
    "truck": ObjectClassification.TRUCK, "bus": ObjectClassification.BUS,
    "motorcycle": ObjectClassification.MOTORCYCLE, "bicycle": ObjectClassification.BICYCLE,
}


class BridgeExtension:
    def __init__(self, iface):
        self.iface = iface
        node = iface.ros2_node
        self.node = node
        p = lambda name, default: node.declare_parameter(name, default).value
        self.publish_gt_objects = p("publish_gt_objects", False)
        self.gt_range = p("gt_range", 120.0)
        self.tl_map_file = p("traffic_light_id_map", "")
        self.scenario_file = p("scenario_file", "")
        self.lockstep = p("lockstep", False)
        # A15: lockstep holds the simulation clock only for the camera-LiDAR fusion output by default. Planning and
        # control run on wall-clock timers far faster than the simulation (RTF about 0.09); waiting for them stalled
        # every tick for the 5 s timeout whenever they published rarely (ego standing in SPROBE, MEASURED
        # 2026-11-20). A negative lag disables a topic; the launch file passes -1 for objects / trajectory / control.
        self.lockstep_max_lag = {
            "/perception/object_recognition/objects": p("lockstep_lag_objects", 0.30),
            "/planning/trajectory": p("lockstep_lag_trajectory", 0.30),
            "/control/command/control_cmd": p("lockstep_lag_control", 0.10),
            # A15: the camera-LiDAR fusion output of the previous LiDAR frame must exist before the next tick, so the
            # slow (wall-clock) camera path cannot fall behind in simulated time; ignored if never published (no cameras)
            # 0.25 s: each frame's camera ROIs arrive only after the next tick started, so the fused output is always
            # about 0.2 s behind; 0.15 s made every tick wait for the 5 s timeout (MEASURED 2026-11-20, RTF 0.009)
            "/perception/object_recognition/detection/clustering/camera_lidar_fusion/clusters": p("lockstep_lag_fusion", 0.25),
        }
        self.lockstep_timeout = p("lockstep_timeout", 5.0)
        self.radar_min_speed = p("radar_min_speed", 1.0)
        self.radar_cluster_radius = p("radar_cluster_radius", 2.5)
        # CARLA radar 'velocity' is the range rate: for static world returns it equals -(u . v_ego)
        # to 0.015 m/s (MEASURED 2026-11-18, carla_checks/radar_check.py), so the sign is +1.
        # The original baseline switched to -1 on 2026-11-17 after seeing static clutter as moving
        # objects with +1; that clutter came from sensor_tick 0.0769 s in a 0.05 s world, which
        # scales CARLA's static-return velocity by sensor_tick / world dt (slope -1.587, MEASURED).
        # In this copy the radars fire every world tick (sensor_tick 0.05) and the sign is +1.
        self.radar_velocity_sign = p("radar_velocity_sign", 1.0)
        # demo / visualisation (not used in baseline runs)
        self.demo_dir = p("demo_dir", "")          # save passenger + chase camera JPEGs here
        self.spectator = str(p("spectator", "none"))   # none | chase: CARLA window follows the ego
        self.time_offset = None                    # CARLA episode time - bridge game time
        self.demo_queue = None

        rel = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_radar = node.create_publisher(DetectedObjects, "/sensing/radar/detected_objects", rel)
        self.pub_gt = node.create_publisher(PredictedObjects, "/perception/object_recognition/objects", rel) \
            if self.publish_gt_objects else None
        self.pub_tl = node.create_publisher(
            TrafficLightGroupArray, "/perception/traffic_light_recognition/traffic_signals", rel)
        self.pub_events = node.create_publisher(String, "/baseline/events", QoSProfile(depth=100))
        self.pub_stats = node.create_publisher(String, "/baseline/tick_stats", QoSProfile(depth=10))
        self.pub_scenario = node.create_publisher(String, "/baseline/scenario", latched)
        self.pub_gt_actors = node.create_publisher(String, "/baseline/gt_actors", QoSProfile(depth=20))
        # A14: per tick, the interface's simulation time (stamp) and the CARLA frame number (frame_id), so other
        # CARLA clients (node_roi_emulator.py instance-segmentation cameras) can stamp their sensor data exactly
        from std_msgs.msg import Header as _Header
        self._Header = _Header
        self.pub_tick = node.create_publisher(_Header, "/baseline/tick", QoSProfile(depth=50))
        # A14: instance-segmentation cameras for the node ROI emulator's silhouette boxes (silhouettes.py)
        from nusc_carla_bridge.silhouettes import SilhouetteCams
        self.sil = SilhouetteCams(node, lambda s: node.get_logger().info(s))
        self._dt = None

        self.tl_map = json.load(open(self.tl_map_file)) if self.tl_map_file else {}
        self.scenario = json.load(open(self.scenario_file)) if self.scenario_file else {}
        self.latest = {}  # lockstep topic -> latest stamp (sim s)
        if self.lockstep:
            node.create_subscription(PredictedObjects, "/perception/object_recognition/objects",
                                     lambda m: self._seen("/perception/object_recognition/objects", m.header.stamp), 1)
            node.create_subscription(Trajectory, "/planning/trajectory",
                                     lambda m: self._seen("/planning/trajectory", m.header.stamp), 1)
            node.create_subscription(Control, "/control/command/control_cmd",
                                     lambda m: self._seen("/control/command/control_cmd", m.stamp), 1)
            from tier4_perception_msgs.msg import DetectedObjectsWithFeature as _DOWF
            _fu = "/perception/object_recognition/detection/clustering/camera_lidar_fusion/clusters"
            node.create_subscription(_DOWF, _fu, lambda m: self._seen(_fu, m.header.stamp), 1)
        self.world = None
        self.ego = None
        self.event_sensors = []
        self.npcs = []
        self.walker_ctrls = []
        self.lights = []
        self.light_stop = []  # (light, [(location, forward vec, road_id, lane_id)])
        self.prev_red_side = {}
        self.last_tick_wall = None
        self.tick_count = 0
        # scenario episode (node-placement copy, tools/make_episode.py): scripted actors triggered by the ego position
        self.episode = json.load(open(self.scenario["episode_file"])) if self.scenario.get("episode_file") else None
        self.ep_actors = []      # (spec, actor, state dict)
        self.stop_after_hit = False
        self.stop_after_hit_t = 0.0
        self.mrm_client = None
        self.mrm_pending = False
        self.wall_in_lockstep = 0.0
        self._last_stats_pub = 0.0

    def _seen(self, topic, stamp):
        self.latest[topic] = stamp.sec + stamp.nanosec * 1e-9

    def event(self, kind, sim_t=None, **kw):
        # all times are bridge game time (= ROS /clock), not CARLA episode time
        if sim_t is None:
            sim_t = GameTime.get_time()
        kw.update(type=kind, sim_time=round(sim_t, 3))
        self.pub_events.publish(String(data=json.dumps(kw)))

    # ---------------------------------------------------------------- world setup
    def setup_world(self, client, world, ego):
        self.world, self.ego = world, ego
        sc = self.scenario
        w = sc.get("weather", "ClearNoon")
        if hasattr(carla.WeatherParameters, w):
            world.set_weather(getattr(carla.WeatherParameters, w))
        seed = int(sc.get("seed", 0))
        random.seed(seed)
        n_veh, n_walk = int(sc.get("vehicles", 0)), int(sc.get("walkers", 0))
        bpl = world.get_blueprint_library()
        if n_veh:
            tm = client.get_trafficmanager(8000)
            tm.set_synchronous_mode(True)
            tm.set_random_device_seed(seed)
            tm.set_global_distance_to_leading_vehicle(2.5)
            tm.set_hybrid_physics_mode(False)
            bps = [b for b in bpl.filter("vehicle.*")
                   if b.has_attribute("base_type") and b.get_attribute("base_type").as_str() in _CLASS]
            spawns = world.get_map().get_spawn_points()
            ego_loc = ego.get_location()
            spawns = [s for s in spawns if s.location.distance(ego_loc) > 15.0]
            random.shuffle(spawns)
            for s in spawns[:n_veh]:
                bp = random.choice(bps)
                bp.set_attribute("role_name", "npc")
                a = world.try_spawn_actor(bp, s)
                if a:
                    a.set_autopilot(True, 8000)
                    self.npcs.append(a)
        if n_walk:
            wbps = list(bpl.filter("walker.pedestrian.*"))
            ctrl_bp = bpl.find("controller.ai.walker")
            world.set_pedestrians_seed(seed)
            world.set_pedestrians_cross_factor(float(sc.get("walker_cross_factor", 0.1)))
            for _ in range(n_walk * 3):
                if len(self.walker_ctrls) >= n_walk:
                    break
                loc = world.get_random_location_from_navigation()
                if loc is None:
                    continue
                bp = random.choice(wbps)
                if bp.has_attribute("is_invincible"):
                    bp.set_attribute("is_invincible", "false")
                wk = world.try_spawn_actor(bp, carla.Transform(loc + carla.Location(z=1.0)))
                if not wk:
                    continue
                c = world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=wk)
                self.npcs.append(wk)
                self.walker_ctrls.append(c)
            world.tick()
            for c in self.walker_ctrls:
                c.start()
                c.go_to_location(world.get_random_location_from_navigation())
                c.set_max_speed(1.2 + random.random() * 0.4)  # m/s (ASSUMED walking speeds)
        # event sensors on the ego
        bp = bpl.find("sensor.other.collision")
        col = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
        col.listen(self._on_collision)
        bp = bpl.find("sensor.other.lane_invasion")
        lane = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
        lane.listen(self._on_lane_invasion)
        self.event_sensors = [col, lane]
        if self.demo_dir:
            self._setup_demo_cameras(world, ego, bpl)
        if self.episode:
            self._setup_episode(world, bpl)
        # CARLA recorder (server side, no rendering): every actor's motion, so the episode can be replayed later with
        # any camera set attached (multi-view videos of node layouts that run on emulated ROIs in the loop)
        self.client = client
        if self.scenario.get("carla_log"):
            try:
                client.start_recorder(self.scenario["carla_log"], True)
                self.iface.logger.info(f"[nusc_bridge] CARLA recorder -> {self.scenario['carla_log']}")
            except Exception as e:          # never fail a run for the recorder
                self.iface.logger.error(f"[nusc_bridge] CARLA recorder failed: {e}")
        # traffic lights and their stop waypoints (red-light infraction check)
        self.lights = list(world.get_actors().filter("traffic.traffic_light"))
        for tl in self.lights:
            stops = []
            for wp in tl.get_stop_waypoints():
                stops.append((wp.transform.location, wp.transform.get_forward_vector(),
                              wp.road_id, wp.lane_id))
            self.light_stop.append((tl, stops))
        info = dict(seed=seed, vehicles_spawned=sum(1 for a in self.npcs if a.type_id.startswith("vehicle")),
                    walkers_spawned=len(self.walker_ctrls), weather=w,
                    ego_type=ego.type_id, map=world.get_map().name)
        self.pub_scenario.publish(String(data=json.dumps(info)))
        self.iface.logger.info(f"[nusc_bridge] scenario ready: {info}")

    # ---------------------------------------------------------------- scenario episode
    @staticmethod
    def _tf(v):
        return carla.Transform(carla.Location(x=v[0], y=v[1], z=v[2]), carla.Rotation(roll=v[3], pitch=v[4], yaw=v[5]))

    @staticmethod
    def _interp(path, s, step=0.5):
        i = max(0.0, min(s / step, len(path) - 1.000001))
        k = int(i)
        f = i - k
        a, b = path[k], path[min(k + 1, len(path) - 1)]
        yaw = a[5] + ((b[5] - a[5] + 180) % 360 - 180) * f
        return carla.Transform(carla.Location(x=a[0] + (b[0] - a[0]) * f, y=a[1] + (b[1] - a[1]) * f, z=a[2] + (b[2] - a[2]) * f + 0.05),
                               carla.Rotation(yaw=yaw))

    def _setup_episode(self, world, bpl):
        for spec in self.episode["actors"]:
            bp = bpl.find(spec["bp"])
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "episode_" + spec["id"])
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            tf0 = self._tf(spec["tf"] if "tf" in spec else spec["path"][0])
            if spec["kind"] == "walker":
                x = world.try_spawn_actor(bp, tf0)
            else:
                x = world.try_spawn_actor(bp, carla.Transform(carla.Location(tf0.location.x, tf0.location.y, tf0.location.z + 150.0 + 10.0 * len(self.ep_actors)), tf0.rotation))
                if x:
                    x.set_simulate_physics(False)
                    # scenario poses carry +0.3 m spawn clearance: moving vehicles are placed on the road (-0.28 m), statics
                    # drop to the ground once physics is on
                    dz = -0.28 if spec["kind"] == "vehicle" else 0.05
                    x.set_transform(carla.Transform(carla.Location(tf0.location.x, tf0.location.y, tf0.location.z + dz), tf0.rotation))
            if x is not None and spec["kind"] == "static":
                # parked / stationary vehicles: physics on with the handbrake, so a collision is physical (a
                # physics-off actor acts as infinite mass: the ego stopped from 26 km/h in one tick, smoke 2026-11-19)
                x.set_simulate_physics(True)
                x.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            if x is None:
                self.iface.logger.error(f"[nusc_bridge] episode actor {spec['id']} ({spec['bp']}) could not be spawned")
                self.event("episode_spawn_failed", 0.0, actor=spec["id"])
                continue
            self.ep_actors.append((spec, x, dict(t_start=None, walked=0.0)))
        # all traffic lights green and frozen in episodes: light phases would otherwise depend on each arm's engagement
        # time and could stop one arm on its run-up but not another (the scenarios themselves are on straight roads)
        for tl in world.get_actors().filter("traffic.traffic_light"):
            tl.set_state(carla.TrafficLightState.Green)
            tl.freeze(True)
        world.tick()
        self.iface.logger.info(f"[nusc_bridge] episode {self.episode['id']} {self.episode['params']}: {len(self.ep_actors)} actors, lights frozen green")

    def episode_step(self, sim_t):
        if not self.ep_actors:
            return
        etf = self.ego.get_transform()
        ev = self.ego.get_velocity()
        v = math.hypot(ev.x, ev.y)
        fwd = etf.get_forward_vector()
        front = etf.transform(carla.Location(x=2.257))     # ego front bumper (MEASURED, scenarios.EGO_FRONT_FROM_ORIGIN)
        conf = self.episode.get("conflict")
        dt = 0.05
        # distance ego front -> conflict point, only on the final approach (heading within 20 deg of the conflict
        # point): the run-up passes a junction turn, where a projection on the current heading is meaningless (a
        # pedestrian was started with the ego still about 140 m away, before the turn; smoke 2026-11-19)
        d_conf = None
        if conf is not None:
            vx_, vy_ = conf[0] - front.x, conf[1] - front.y
            dist_ = math.hypot(vx_, vy_)
            if dist_ > 0.01 and (vx_ * fwd.x + vy_ * fwd.y) / dist_ > math.cos(math.radians(20.0)):
                d_conf = dist_
        for spec, x, st in self.ep_actors:
            trg = spec.get("trigger", {"kind": "none"})
            if st["t_start"] is None and trg["kind"] != "none":
                fire = False
                if trg["kind"] == "moving":
                    st.setdefault("t_moving", None)
                    if v > 0.5 and st["t_moving"] is None:
                        st["t_moving"] = sim_t
                    fire = st["t_moving"] is not None and sim_t - st["t_moving"] >= trg.get("delay", 0.0)
                elif trg["kind"] == "ttc" and d_conf is not None and v > 1.0:
                    d = d_conf
                    # timing at the episode's set speed (A12): with the momentary speed the actor started too late
                    # when Autoware was still accelerating (SFP smoke: the pedestrian missed the lane by 4 m)
                    v_ref = max(v, float(self.episode.get("v_ego", v)))
                    fire = d > 0 and d / v_ref <= trg["t_actor"] - trg.get("jitter", 0.0)
                    if fire:
                        st["d_at_trigger"], st["v_at_trigger"] = round(d, 2), round(v, 2)
                if fire:
                    st["t_start"] = sim_t
                    self.event("episode_trigger", sim_t, actor=spec["id"], ego_speed=round(v, 2),
                               ego_set_speed=self.episode.get("v_ego"), ego_front_to_conflict=st.get("d_at_trigger"))
            if st["t_start"] is None:
                continue
            # synchronisation with the ego (as Euro NCAP target systems are synchronised with the test vehicle): until
            # 0.5 s before the meeting, the actor's speed is set so that it reaches the conflict point when the ego
            # front does (+ the seed's jitter); clamped to a plausible range (walker 0.7-2.5 m/s, cyclist 2-7 m/s,
            # ASSUMED); nominal speed when the ego is (nearly) stopped or after the meeting. A one-shot trigger missed
            # the conflict when Autoware's speed varied (smoke 2026-11-19: SFP and S1E gaps of 2 to 4 m)
            vcur = spec["speed"]
            if trg["kind"] == "ttc" and conf is not None and not st.get("hit"):
                prog = st["walked"] if spec["kind"] == "walker" else st.get("s", 0.0)
                rem = trg["t_actor"] * spec["speed"] - prog
                d = d_conf if d_conf is not None else -1.0
                if rem > 0.3 and d > 0 and v > 1.0 and d / v > 0.5:
                    # lower bound 0: the VRU may wait (at the kerb) while the ego is slowed, e.g. by an MRM stall
                    lo, hi = (0.0, 2.5) if spec["kind"] == "walker" else (0.0, 7.0)
                    vcur = min(hi, max(lo, rem / max(d / v + trg.get("jitter", 0.0), 0.1)))
                st.setdefault("v_min", vcur)
                st["v_min"], st["v_max"] = min(st["v_min"], vcur), max(st.get("v_max", vcur), vcur)
            if spec["kind"] == "walker":
                # stop on the distance actually covered along the walking direction since the start: the CARLA walker
                # lags the commanded speed when it starts and when the synchronisation changes it, so the integrated
                # command overstated the walk by about 7 % and the S1E pedestrian stopped inside the ego lane
                # (baseline1 review 2026-11-23, FUSION_FIX problem 12). The synchronisation keeps using "walked".
                loc = x.get_location()
                st.setdefault("p0", (loc.x, loc.y))
                covered = (loc.x - st["p0"][0]) * spec["direction"][0] + (loc.y - st["p0"][1]) * spec["direction"][1]
                st["covered"] = covered
                on = covered < spec["walk_s"] and not st.get("hit")           # a pedestrian that was hit stops walking
                x.apply_control(carla.WalkerControl(direction=carla.Vector3D(spec["direction"][0], spec["direction"][1], 0.0),
                                                    speed=vcur if on else 0.0))
                if on:
                    st["walked"] += vcur * dt
                elif not st.get("sync_logged"):
                    st["sync_logged"] = True
                    self.event("episode_actor_done", sim_t, actor=spec["id"], v_min=round(st.get("v_min", vcur), 2), v_max=round(st.get("v_max", vcur), 2),
                               covered=round(st.get("covered", 0.0), 2))
            elif spec["kind"] == "vehicle" and "path" in spec:
                # kinematic on its exact path (on the road surface), switched to physics just before contact with
                # the ego, with its current velocity: the impact is physical instead of an immovable wall (a
                # physics-off actor stopped the ego from 26 km/h in one tick; physics during the whole crossing made
                # the bicycle fly, both smoke 2026-11-19)
                if st.get("hit"):
                    # 0.3 s after the release (the push is transferred) the bicycle brakes and stays where it ends up
                    if not st.get("braked") and sim_t - st.get("t_release", sim_t) >= 0.3:
                        x.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                        st["braked"] = True
                    continue
                st["s"] = st.get("s", 0.0) + vcur * dt
                sd = st["s"]
                want = self._interp(spec["path"], sd)
                ahead = self._interp(spec["path"], sd + 0.5)
                wp = self.world.get_map().get_waypoint(want.location, project_to_road=True, lane_type=carla.LaneType.Any)
                z = wp.transform.location.z + 0.02 if wp and abs(wp.transform.location.z - want.location.z) < 1.0 else want.location.z - 0.3
                bl = x.get_location()
                ebb = self.ego.bounding_box
                M = np.array(self.ego.get_transform().get_inverse_matrix())
                rx, ry = (M @ np.array([bl.x, bl.y, bl.z, 1.0]))[:2]       # bicycle centre in the ego actor frame
                xb = x.bounding_box.extent
                close = (abs(rx - ebb.location.x) <= ebb.extent.x + max(xb.x, xb.y) + 0.4 and
                         abs(ry - ebb.location.y) <= ebb.extent.y + max(xb.x, xb.y) + 0.4)
                if close or sd >= 0.5 * (len(spec["path"]) - 1):
                    st["hit"] = True
                    st["t_release"] = sim_t
                    x.set_simulate_physics(True)
                    dx, dy = ahead.location.x - want.location.x, ahead.location.y - want.location.y
                    nrm = math.hypot(dx, dy) or 1.0
                    moving = sd < 0.5 * (len(spec["path"]) - 1)
                    x.set_target_velocity(carla.Vector3D(vcur * dx / nrm if moving else 0.0, vcur * dy / nrm if moving else 0.0, 0.0))
                    self.event("episode_release", sim_t, actor=spec["id"], reason="contact" if close else "path_end",
                               v_min=round(st.get("v_min", vcur), 2), v_max=round(st.get("v_max", vcur), 2))
                    continue
                x.set_transform(carla.Transform(carla.Location(want.location.x, want.location.y, z), want.rotation))

    def _setup_demo_cameras(self, world, ego, bpl):
        """Two extra RGB cameras for the demo video, 10 Hz sim, saved as JPEG named by game time.
        Passenger: driver's eye position of the Prius (ASSUMED x 0.0, y -0.36 (left), z 1.2 m
        from the vehicle centre). Chase: 7 m behind, 3 m up."""
        import queue
        import cv2
        self.demo_queue = queue.Queue(maxsize=200)
        views = {"passenger": carla.Transform(carla.Location(x=0.0, y=-0.36, z=1.2), carla.Rotation(pitch=-3)),
                 "chase": carla.Transform(carla.Location(x=-7.0, z=3.0), carla.Rotation(pitch=-15))}
        for name, tf in views.items():
            os.makedirs(os.path.join(self.demo_dir, name), exist_ok=True)
            bp = bpl.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", "960")
            bp.set_attribute("image_size_y", "540")
            bp.set_attribute("fov", "90")
            bp.set_attribute("sensor_tick", "0.1")
            cam = world.spawn_actor(bp, tf, attach_to=ego)
            cam.listen(lambda img, n=name: self._demo_frame(n, img))
            self.event_sensors.append(cam)

        def writer():
            while True:
                item = self.demo_queue.get()
                if item is None:
                    return
                path, arr = item
                cv2.imwrite(path, arr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        threading.Thread(target=writer, daemon=True).start()

    def _demo_frame(self, name, img):
        if self.time_offset is None or self.demo_queue is None:
            return
        t = img.timestamp - self.time_offset
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
        try:
            self.demo_queue.put_nowait((os.path.join(self.demo_dir, name, f"{t:010.3f}.jpg"), arr))
        except Exception:
            pass  # writer behind: drop a demo frame rather than stall the simulation

    def update_spectator(self):
        if self.spectator != "chase" or self.world is None:
            return
        tf = self.ego.get_transform()
        back = tf.transform(carla.Location(x=-9.0, z=4.0))
        self.world.get_spectator().set_transform(
            carla.Transform(back, carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)))

    def _on_collision(self, e):
        other = e.other_actor
        for spec, x, st in self.ep_actors:          # release a scripted actor after contact (physical impact)
            if other is not None and x.id == other.id:
                st["hit"] = True
                st.setdefault("t_release", GameTime.get_time())
                if spec["id"] in self.episode.get("targets", []) and not self.stop_after_hit:
                    # post-collision rule: stock Autoware has no collision detection and would drive on. The bridge acts
                    # as the collision sensor and requests a minimal-risk manoeuvre through Autoware's AD API
                    # (/api/fail_safe/mrm_request/send, strategy DELEGATE); Autoware then stops the car with its own
                    # MRM emergency stop (-2.5 m/s^2, jerk -1.5 m/s^3, mrm_emergency_stop_operator.param.yaml)
                    self.stop_after_hit = True
                    self.stop_after_hit_t = GameTime.get_time()
                    self.event("episode_target_hit", None, actor=spec["id"])
                    self.mrm_pending = True              # sent from on_tick (the ROS thread), not this CARLA callback
        imp = e.normal_impulse
        self.event("collision", None,other_type=other.type_id if other else "static",
                   other_id=other.id if other else -1,
                   impulse=round(math.sqrt(imp.x ** 2 + imp.y ** 2 + imp.z ** 2), 1))

    def request_mrm(self):
        try:
            from autoware_adapi_v1_msgs.msg import MrmRequest
            from autoware_adapi_v1_msgs.srv import SendMrmRequest
            if self.mrm_client is None:
                self.mrm_client = self.node.create_client(SendMrmRequest, "/api/fail_safe/mrm_request/send")
            req = SendMrmRequest.Request()
            req.request = MrmRequest(sender="episode_collision_detector", strategy=MrmRequest.DELEGATE)
            self.mrm_client.call_async(req)
            self.event("mrm_requested", None, sender="episode_collision_detector")
        except Exception as ex:                      # never fail the run for this
            self.iface.logger.error(f"[nusc_bridge] MRM request failed: {ex}")

    def _on_lane_invasion(self, e):
        kinds = sorted({str(m.type) for m in e.crossed_lane_markings})
        self.event("lane_invasion", None,markings=kinds)

    def cleanup(self):
        if getattr(self, "client", None) is not None and self.scenario.get("carla_log"):
            try:
                self.client.stop_recorder()
            except Exception:
                pass
        if self.demo_queue is not None:
            self.demo_queue.put(None)
        self.sil.destroy()
        for s in self.event_sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        for c in self.walker_ctrls:
            try:
                c.stop()
                c.destroy()
            except Exception:
                pass
        for a in self.npcs + [x for _, x, _ in self.ep_actors]:
            try:
                a.destroy()
            except Exception:
                pass

    # ---------------------------------------------------------------- per tick
    def on_tick(self, radar_data, sim_t):
        if self.world is None:
            return
        self.pub_tick.publish(self._Header(stamp=_stamp(sim_t), frame_id=str(GameTime.get_frame())))
        if self._dt is None:
            self._dt = float(self.world.get_settings().fixed_delta_seconds or 0.05)
        self.sil.step(self.world, self.ego, sim_t, GameTime.get_frame(), self._dt, LIDAR_FRAME[0])
        if radar_data:
            self.publish_radar(radar_data, sim_t)
        if self.pub_gt is not None:
            self.publish_gt(sim_t)
        if self.tl_map and self.tick_count % 2 == 0:  # 10 Hz in sim time
            self.publish_lights(sim_t)
        self.check_red_lights(sim_t)
        if self.episode:
            self.episode_step(sim_t)
        if self.mrm_pending:
            self.mrm_pending = False
            self.request_mrm()
        if self.tick_count % 10 == 0:     # 2 Hz sim: CARLA ground truth for tools/perception_eval_recorder.py (no extra CARLA client)
            self.publish_gt_actors(sim_t)
        self.tick_count += 1

    def publish_gt_actors(self, sim_t):
        et = self.ego.get_transform()
        gt = []
        for a in self.world.get_actors():
            tid = a.type_id
            if a.id == self.ego.id or not (tid.startswith("vehicle.") or tid.startswith("walker.")):
                continue
            tf = a.get_transform()
            if tf.location.distance(et.location) > 120.0:
                continue
            e, v = a.bounding_box.extent, a.get_velocity()
            gt.append([a.id, "walker" if tid.startswith("walker.") else "vehicle", tid, round(tf.location.x, 2), round(tf.location.y, 2),
                       round(tf.location.z, 2), round(tf.rotation.yaw, 1), round(e.x, 2), round(e.y, 2), round(e.z, 2), round(math.hypot(v.x, v.y), 2)])
        self.pub_gt_actors.publish(String(data=json.dumps(dict(
            t=round(sim_t, 3), ego_carla=[round(et.location.x, 3), round(et.location.y, 3), round(et.location.z, 3), round(et.rotation.yaw, 2)], gt=gt))))

    def publish_radar(self, radar_data, sim_t):
        ego_tf = self.ego.get_transform()
        ego_inv = np.array(ego_tf.get_inverse_matrix())
        v = self.ego.get_velocity()
        v_ego = np.array([v.x, v.y, v.z])
        w = self.ego.get_angular_velocity()                    # deg/s, CARLA axes
        omega = np.radians([w.x, w.y, w.z])
        ego_pos = np.array([ego_tf.location.x, ego_tf.location.y, ego_tf.location.z])
        pts, vrad, dirs = [], [], []
        for _, (_, meas) in radar_data.items():
            raw = np.frombuffer(meas.raw_data, dtype=np.float32).reshape(-1, 4)
            if raw.size == 0:
                continue
            vel, az, alt, depth = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
            local = np.c_[depth * np.cos(alt) * np.cos(az), depth * np.cos(alt) * np.sin(az),
                          depth * np.sin(alt), np.ones(len(raw))]
            M = np.array(meas.transform.get_matrix())
            world_pts = (M @ local.T).T[:, :3]
            sensor_pos = np.array([meas.transform.location.x, meas.transform.location.y,
                                   meas.transform.location.z])
            u = world_pts - sensor_pos
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
            # rigid-body velocity of the sensor (ego linear velocity + omega x lever arm): without the
            # rotation term 7.0 % of static returns were 'moving' while turning, with it 0.0 % (MEASURED,
            # carla_checks/radar_check.py, empty Town01, 90 s autopilot)
            v_sensor = v_ego + np.cross(omega, sensor_pos - ego_pos)
            v_obj_r = compensated_radial_speed(vel, u, v_sensor, self.radar_velocity_sign)
            pts.append(world_pts)
            vrad.append(v_obj_r)
            dirs.append(u)
        if not pts:
            return
        P, VR, U = np.vstack(pts), np.concatenate(vrad), np.vstack(dirs)
        moving = np.abs(VR) > self.radar_min_speed
        out = DetectedObjects()
        out.header.stamp = _stamp(sim_t)
        out.header.frame_id = "base_link"
        if moving.any():
            P, VR, U = P[moving], VR[moving], U[moving]
            # world (CARLA) -> CARLA vehicle centre -> ROS base_link
            loc = (ego_inv @ np.c_[P, np.ones(len(P))].T).T[:, :3]
            R = ego_inv[:3, :3]
            vvec = (R @ (U * VR[:, None]).T).T
            wb = self.iface.sensor_loader.wheelbase
            xy = np.c_[loc[:, 0] + wb / 2.0, -loc[:, 1]]
            vxy = np.c_[vvec[:, 0], -vvec[:, 1]]
            z = loc[:, 2]
            unassigned = list(range(len(xy)))
            while unassigned:
                seed = unassigned.pop(0)
                members, frontier = [seed], [seed]
                while frontier:
                    i = frontier.pop()
                    near = [j for j in unassigned if np.linalg.norm(xy[j] - xy[i]) < self.radar_cluster_radius]
                    for j in near:
                        unassigned.remove(j)
                    members += near
                    frontier += near
                c = xy[members].mean(axis=0)
                vel = vxy[members].mean(axis=0)
                speed = float(np.linalg.norm(vel))
                o = DetectedObject()
                o.existence_probability = min(0.9, 0.3 + 0.1 * len(members))
                o.classification = [ObjectClassification(label=ObjectClassification.CAR, probability=0.5)]
                k = o.kinematics
                k.pose_with_covariance.pose.position.x = float(c[0])
                k.pose_with_covariance.pose.position.y = float(c[1])
                k.pose_with_covariance.pose.position.z = float(z[members].mean())
                k.pose_with_covariance.pose.orientation = _quat_yaw(math.atan2(vel[1], vel[0]))
                k.orientation_availability = 0  # UNAVAILABLE: radar gives no heading
                k.has_twist = True
                k.twist_with_covariance.twist.linear.x = speed
                o.shape.type = Shape.BOUNDING_BOX
                o.shape.dimensions.x, o.shape.dimensions.y, o.shape.dimensions.z = 4.5, 1.8, 1.6
                out.objects.append(o)
        self.pub_radar.publish(out)

    def publish_gt(self, sim_t):
        ego_loc = self.ego.get_location()
        out = PredictedObjects()
        out.header.stamp = _stamp(sim_t)
        out.header.frame_id = "map"
        for a in self.world.get_actors():
            tid = a.type_id
            if a.id == self.ego.id or not (tid.startswith("vehicle.") or tid.startswith("walker.pedestrian")):
                continue
            tf = a.get_transform()
            if tf.location.distance(ego_loc) > self.gt_range:
                continue
            bb = a.bounding_box
            centre = tf.transform(bb.location)
            yaw = -math.radians(tf.rotation.yaw)
            v = a.get_velocity()
            vx, vy = v.x, -v.y
            speed_fwd = vx * math.cos(yaw) + vy * math.sin(yaw)
            speed_lat = -vx * math.sin(yaw) + vy * math.cos(yaw)
            o = PredictedObject()
            o.object_id.uuid = list(uuid.uuid5(uuid.NAMESPACE_OID, str(a.id)).bytes)
            o.existence_probability = 1.0
            if tid.startswith("walker"):
                label = ObjectClassification.PEDESTRIAN
            else:
                bt = a.attributes.get("base_type", "car")
                label = _CLASS.get(bt, ObjectClassification.CAR)
            o.classification = [ObjectClassification(label=label, probability=1.0)]
            k = o.kinematics
            pose = k.initial_pose_with_covariance.pose
            pose.position.x, pose.position.y, pose.position.z = centre.x, -centre.y, centre.z
            pose.orientation = _quat_yaw(yaw)
            k.initial_twist_with_covariance.twist.linear.x = speed_fwd
            k.initial_twist_with_covariance.twist.linear.y = speed_lat
            # constant-velocity prediction, 5 s at 0.5 s
            path = PredictedPath()
            path.time_step = Duration(sec=0, nanosec=500_000_000)
            path.confidence = 1.0
            for i in range(11):
                t = 0.5 * i
                q = Pose()
                q.position.x = centre.x + vx * t
                q.position.y = -centre.y + vy * t
                q.position.z = centre.z
                q.orientation = pose.orientation
                path.path.append(q)
            k.predicted_paths = [path]
            o.shape.type = Shape.BOUNDING_BOX
            o.shape.dimensions.x = 2 * bb.extent.x
            o.shape.dimensions.y = 2 * bb.extent.y
            o.shape.dimensions.z = 2 * bb.extent.z
            out.objects.append(o)
        self.pub_gt.publish(out)

    def publish_lights(self, sim_t):
        out = TrafficLightGroupArray()
        out.stamp = _stamp(sim_t)
        colour = {carla.TrafficLightState.Red: TrafficLightElement.RED,
                  carla.TrafficLightState.Yellow: TrafficLightElement.AMBER,
                  carla.TrafficLightState.Green: TrafficLightElement.GREEN}
        for tl in self.lights:
            m = self.tl_map.get(str(tl.get_opendrive_id()))
            if not m:
                continue
            g = TrafficLightGroup(traffic_light_group_id=m["reg_elem_id"])
            c = colour.get(tl.get_state(), TrafficLightElement.UNKNOWN)
            g.elements = [TrafficLightElement(color=c, shape=TrafficLightElement.CIRCLE,
                                              status=TrafficLightElement.SOLID_ON, confidence=1.0)]
            out.traffic_light_groups.append(g)
        self.pub_tl.publish(out)

    def check_red_lights(self, sim_t):
        """Red-light infraction: the ego front crosses a stop waypoint of its own lane
        while that light is red (simplified CARLA Leaderboard rule)."""
        tf = self.ego.get_transform()
        front = tf.transform(carla.Location(x=self.ego.bounding_box.extent.x))
        wp = self.world.get_map().get_waypoint(tf.location)
        for tl, stops in self.light_stop:
            for i, (loc, fwd, road, lane) in enumerate(stops):
                key = (tl.id, i)
                if front.distance(loc) > 8.0:
                    self.prev_red_side.pop(key, None)
                    continue
                if wp is None or (wp.road_id, wp.lane_id) != (road, lane):
                    if front.distance(loc) > 3.0:
                        continue
                d = (front.x - loc.x) * fwd.x + (front.y - loc.y) * fwd.y
                prev = self.prev_red_side.get(key)
                self.prev_red_side[key] = d
                if prev is not None and prev < 0.0 <= d and tl.get_state() == carla.TrafficLightState.Red:
                    self.event("red_light", sim_t, light_opendrive_id=tl.get_opendrive_id())

    # ---------------------------------------------------------------- lockstep
    def wait_for_autoware(self, sim_t):
        if not self.lockstep:
            return
        t0 = time.time()
        while time.time() - t0 < self.lockstep_timeout:
            lagging = [tp for tp, lag in self.lockstep_max_lag.items()
                       if lag >= 0 and tp in self.latest and self.latest[tp] < sim_t - lag]
            if not lagging:
                break
            time.sleep(0.002)
        self.wall_in_lockstep += time.time() - t0

    def stats(self, sim_t, wall_dt):
        now = time.time()
        if now - self._last_stats_pub < 1.0:
            return
        self._last_stats_pub = now
        lags = {tp: round(sim_t - s, 3) for tp, s in self.latest.items()}
        self.pub_stats.publish(String(data=json.dumps(dict(
            sim_time=round(sim_t, 3), wall_ms_per_tick=round(1000 * wall_dt, 1),
            rtf=round(0.05 / wall_dt, 3) if wall_dt > 0 else None, lockstep_lags=lags,
            lockstep_wait_s=round(self.wall_in_lockstep, 1)))))


_orig_init = cr.carla_ros2_interface.__init__


def _iface_init(self):
    global EXT
    _orig_init(self)
    EXT = BridgeExtension(self)


cr.carla_ros2_interface.__init__ = _iface_init

_orig_run_step = cr.carla_ros2_interface.run_step


def _run_step(self, input_data, timestamp):
    radar = {k: v for k, v in input_data.items()
             if self.id_to_sensor_type_map.get(k) == "sensor.other.radar"}
    for k in radar:
        input_data.pop(k)
    control = _orig_run_step(self, input_data, timestamp)
    if EXT is not None:
        EXT.on_tick(radar, timestamp)
    return control


cr.carla_ros2_interface.run_step = _run_step

# ego spawn from the scenario file (CARLA coordinates) and world setup after load
_orig_load_world = ca.InitializeInterface.load_world


def _load_world(self):
    sc = EXT.scenario if EXT else {}
    if "ego_spawn_carla" in sc:
        self.spawn_point = ",".join(str(v) for v in sc["ego_spawn_carla"])
    # CARLA is restarted before every run (scripts/run_matrix.ps1): reloading a world in a
    # running server with sensors of an earlier client still registered crashed CARLA
    # (EXCEPTION_ACCESS_VIOLATION, 2026-11-17). Here we only wait until the fresh server answers.
    client = carla.Client(self.local_host, self.port)
    client.set_timeout(10.0)
    t0 = time.time()
    while True:
        try:
            world = client.get_world()
            break
        except RuntimeError:
            if time.time() - t0 > 300:
                raise
            time.sleep(5)
    s = world.get_settings()
    if s.synchronous_mode:  # a crashed earlier client may have left sync mode on
        s.synchronous_mode, s.fixed_delta_seconds = False, None
        world.apply_settings(s)
    _orig_load_world(self)
    world = CarlaDataProvider.get_world()
    EXT.setup_world(CarlaDataProvider.get_client(), world, self.ego_actor)


ca.InitializeInterface.load_world = _load_world

_orig_tick_sensor = ca.SensorLoop._tick_sensor


def _tick_sensor(self, timestamp):
    if EXT is not None and self.running:
        EXT.wait_for_autoware(GameTime.get_time())
    _orig_tick_sensor(self, timestamp)
    if EXT is not None:
        if EXT.time_offset is None and GameTime.get_time() > 0:
            EXT.time_offset = timestamp.elapsed_seconds - GameTime.get_time()
        EXT.update_spectator()
        now = time.time()
        if EXT.last_tick_wall is not None:
            EXT.stats(GameTime.get_time(), now - EXT.last_tick_wall)
        EXT.last_tick_wall = now


ca.SensorLoop._tick_sensor = _tick_sensor

_orig_cleanup = ca.InitializeInterface._cleanup


def _cleanup(self):
    if EXT is not None:
        EXT.cleanup()
    _orig_cleanup(self)


ca.InitializeInterface._cleanup = _cleanup


def main():
    ca.main()


if __name__ == "__main__":
    main()
