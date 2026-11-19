#!/usr/bin/env python3
"""Drive one closed-loop scenario through Autoware's AD API and record what happens.

Runs inside the container while tools/stack.sh has started bridge + Autoware. It is a pure
ROS node (no CARLA client): the bridge publishes collisions / lane invasions / red-light
crossings on /baseline/events and timing on /baseline/tick_stats.

Steps: wait for a stationary ego -> /api/localization/initialize -> optional velocity
limit -> /api/routing/set_route_points (route goal) -> /api/operation_mode/change_to_autonomous
-> monitor until ARRIVED, stuck, timeout or Autoware leaving autonomous mode.

Outputs in <run_dir>: summary.json, events.jsonl, track.csv, gpu.csv

Metrics follow the CARLA Leaderboard [1]: route completion (RC), infraction penalties
multiplied into an infraction score (IS), driving score DS = RC * IS. Penalty values are
SOURCED from [1]: pedestrian collision 0.50, vehicle 0.60, static 0.65, red light 0.70.

[1] CARLA Team, "CARLA Autonomous Driving Leaderboard," https://leaderboard.carla.org/
"""
import argparse
import json
import math
import subprocess
import threading
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from autoware_adapi_v1_msgs.msg import (LocalizationInitializationState, MrmState,
                                        OperationModeState, RouteState)
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, InitializeLocalization, SetRoutePoints
from autoware_internal_planning_msgs.msg import VelocityLimit
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

PENALTY = {"collision_pedestrian": 0.50, "collision_vehicle": 0.60, "collision_static": 0.65,
           "red_light": 0.70}


class Runner(Node):
    def __init__(self, a, route):
        super().__init__("baseline_scenario_runner", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a, self.route = a, route
        self.poly = route["polyline_map"]
        self.lock = threading.Lock()
        self.sim_t = None
        self.pose = None
        self.speed = 0.0
        self.loc_state = None
        self.route_state = None
        self.op_mode = None
        self.auto_available = False
        self.mrm = None
        self.events = []
        self.stats = []
        self.scenario_info = {}
        self.track = []
        self.progress_idx = 0
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Clock, "/clock", self.on_clock, 10)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_odom, 10)
        self.create_subscription(LocalizationInitializationState,
                                 "/api/localization/initialization_state",
                                 lambda m: setattr(self, "loc_state", m.state), latched)
        self.create_subscription(RouteState, "/api/routing/state",
                                 lambda m: setattr(self, "route_state", m.state), latched)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", self.on_mode, latched)
        self.create_subscription(MrmState, "/api/fail_safe/mrm_state", self.on_mrm, 10)
        self.create_subscription(String, "/baseline/events", self.on_event, 100)
        self.create_subscription(String, "/baseline/tick_stats",
                                 lambda m: self.stats.append(json.loads(m.data)), 10)
        self.create_subscription(String, "/baseline/scenario",
                                 lambda m: setattr(self, "scenario_info", json.loads(m.data)), latched)
        self.pub_vlim = self.create_publisher(VelocityLimit, "/planning/scenario_planning/max_velocity_default",
                                              latched)
        self.cli_init = self.create_client(InitializeLocalization, "/api/localization/initialize")
        self.cli_route = self.create_client(SetRoutePoints, "/api/routing/set_route_points")
        self.cli_auto = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_autonomous")

    # ------------------------------------------------------------------ callbacks
    def on_clock(self, m):
        self.sim_t = m.clock.sec + m.clock.nanosec * 1e-9

    def on_odom(self, m):
        p = m.pose.pose.position
        self.pose = (p.x, p.y)
        self.speed = m.twist.twist.linear.x
        # route progress: furthest route point reached (monotonic, within 4 m, look-ahead 40 pts)
        hi = min(len(self.poly), self.progress_idx + 40)
        for i in range(self.progress_idx, hi):
            if math.dist(self.poly[i], self.pose) < 4.0:
                self.progress_idx = i

    def on_mode(self, m):
        self.op_mode = m.mode
        self.auto_available = m.is_autonomous_mode_available

    def on_mrm(self, m):
        if self.mrm is not None and m.state != self.mrm and m.state != MrmState.NORMAL:
            self.add_event(dict(type="mrm", state=int(m.state), behavior=int(m.behavior)))
        self.mrm = m.state

    def on_event(self, m):
        self.add_event(json.loads(m.data))

    def add_event(self, e):
        e.setdefault("sim_time", self.sim_t)
        if self.pose:
            e["x"], e["y"] = round(self.pose[0], 2), round(self.pose[1], 2)
        e["route_completion"] = round(self.completion(), 4)
        with self.lock:
            self.events.append(e)
        self.get_logger().info(f"event: {e}")

    def completion(self):
        return self.progress_idx / max(1, len(self.poly) - 1)

    # ------------------------------------------------------------------ helpers
    def spin_until(self, cond, timeout_wall, what):
        t0 = time.time()
        while time.time() - t0 < timeout_wall:
            rclpy.spin_once(self, timeout_sec=0.1)
            if cond():
                return True
        self.get_logger().error(f"timeout waiting for {what}")
        return False

    def call(self, cli, req, timeout=60.0):
        if not cli.wait_for_service(timeout_sec=timeout):
            return None
        fut = cli.call_async(req)
        self.spin_until(fut.done, timeout, cli.srv_name)
        return fut.result()

    # ------------------------------------------------------------------ run
    def run(self):
        a = self.a
        res = dict(route=a.route, mode=a.mode, outcome="setup_failed")
        if not self.spin_until(lambda: self.sim_t is not None and self.pose is not None, 600, "localization output"):
            return res
        # stationary ego (it is dropped from 2 m at spawn)
        still_since = [None]

        def still():
            if abs(self.speed) < 0.05:
                still_since[0] = still_since[0] or self.sim_t
                return self.sim_t - still_since[0] > 2.0
            still_since[0] = None
            return False
        self.spin_until(still, 300, "stationary ego")
        for attempt in range(5):
            if self.loc_state == LocalizationInitializationState.INITIALIZED:
                break
            r = self.call(self.cli_init, InitializeLocalization.Request())
            self.get_logger().info(f"localization init attempt {attempt}: {r.status if r else None}")
            self.spin_until(lambda: self.loc_state == LocalizationInitializationState.INITIALIZED, 30, "init")
        if self.loc_state != LocalizationInitializationState.INITIALIZED:
            res["outcome"] = "localization_failed"
            return res
        if a.observe_s > 0:
            # detection-range probe (A13): no route, no engagement; the stack runs and the recorders record
            t0 = self.sim_t
            wall0 = time.time()
            self.spin_until(lambda: self.sim_t - t0 >= a.observe_s, a.observe_s * 30 + 120, "observation window")
            res.update(outcome="observed", sim_duration_s=round(self.sim_t - t0, 1), wall_duration_s=round(time.time() - wall0, 1),
                       real_time_factor=round((self.sim_t - t0) / max(time.time() - wall0, 1e-3), 3), scenario=self.scenario_info)
            return res
        if a.max_velocity > 0:
            v = VelocityLimit()
            v.stamp = self.get_clock().now().to_msg()
            v.max_velocity = a.max_velocity
            v.sender = "baseline_runner"
            self.pub_vlim.publish(v)
        gx, gy, gyaw = self.route["goal_map"]
        req = SetRoutePoints.Request()
        req.header.frame_id = "map"
        req.goal.position.x, req.goal.position.y = gx, gy
        req.goal.orientation.z, req.goal.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
        # Force Autoware onto the same path as the reference polyline (CARLA route planner):
        # without waypoints Autoware may pick another route to the goal and route completion
        # against the polyline is meaningless (seen in demo1, 2026-11-17).
        from geometry_msgs.msg import Pose
        step = max(1, int(a.waypoint_spacing_m / 2.0))  # polyline is sampled every 2 m
        # Waypoints only on straight stretches (heading within 5 deg over +-20 m): a waypoint inside a junction can
        # snap to a crossing lanelet and the mission planner then returns an empty route (MEASURED 2026-11-18)
        hd = [math.atan2(self.poly[j + 1][1] - self.poly[j][1], self.poly[j + 1][0] - self.poly[j][0])
              for j in range(len(self.poly) - 1)]
        def straight(i, w=10):
            seg = hd[max(0, i - w):min(len(hd), i + w)]
            return all(abs(math.remainder(h - hd[i], math.tau)) < math.radians(5) for h in seg)
        for i in (range(step, len(self.poly) - step, step) if a.waypoint_spacing_m > 0 else []):   # <= 0: goal only
            if not straight(i):
                continue
            (x0, y0), (x1, y1) = self.poly[i], self.poly[min(i + 1, len(self.poly) - 1)]
            yaw = math.atan2(y1 - y0, x1 - x0)
            p = Pose()
            p.position.x, p.position.y = x0, y0
            p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            req.waypoints.append(p)
        r = self.call(self.cli_route, req)
        if not (r and r.status.success):
            res["outcome"] = f"route_failed: {r.status.message if r else 'no service'}"
            return res
        if not self.spin_until(lambda: self.auto_available, 300, "autonomous mode available"):
            res["outcome"] = "autonomous_unavailable"
            return res
        r = self.call(self.cli_auto, ChangeOperationMode.Request())
        if not (r and r.status.success):
            res["outcome"] = f"engage_failed: {r.status.message if r else 'no service'}"
            return res
        # the latched mode state is still the old one right after the service call
        if not self.spin_until(lambda: self.op_mode == OperationModeState.AUTONOMOUS, 60, "AUTONOMOUS mode state"):
            res["outcome"] = "engage_not_confirmed"
            return res
        t_start, wall_start = self.sim_t, time.time()
        self.get_logger().info(f"engaged at sim {t_start:.1f}")
        limit = self.route["length_m"] / a.min_avg_speed + 60.0
        stuck_since, last_track = None, -1.0
        outcome = None
        gpu_log = Path(a.run_dir) / "gpu.csv"
        gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits", "-l", "2"],
                               stdout=open(gpu_log, "w"), stderr=subprocess.DEVNULL)
        try:
            while outcome is None:
                rclpy.spin_once(self, timeout_sec=0.1)
                t = self.sim_t - t_start
                if self.sim_t - last_track >= 1.0 and self.pose:
                    last_track = self.sim_t
                    self.track.append((round(t, 2), round(self.pose[0], 2), round(self.pose[1], 2),
                                       round(self.speed, 2), round(self.completion(), 4)))
                hit = next((e for e in self.events if e.get("type") == "episode_target_hit"), None)
                if self.route_state == RouteState.ARRIVED:
                    outcome = "arrived"
                elif hit is not None and a.end_after_hit_s > 0 and self.sim_t - hit["sim_time"] >= a.end_after_hit_s:
                    outcome = "target_hit"                     # scenario episode: ended after the target was hit
                elif self.op_mode != OperationModeState.AUTONOMOUS:
                    outcome = "left_autonomous"
                elif t > limit:
                    outcome = "timeout"
                else:
                    if abs(self.speed) < 0.1:
                        stuck_since = stuck_since if stuck_since is not None else self.sim_t
                        if self.sim_t - stuck_since > a.stuck_s:
                            outcome = "stuck"
                    else:
                        stuck_since = None
                if time.time() - wall_start > a.wall_limit_s:
                    outcome = "wall_timeout"
        finally:
            gpu.terminate()
        rc = 1.0 if outcome == "arrived" else self.completion()
        counts = {}
        for e in self.events:
            k = e["type"]
            if k == "collision":
                ot = e.get("other_type", "")
                k = "collision_pedestrian" if ot.startswith("walker") else \
                    "collision_vehicle" if ot.startswith("vehicle") else "collision_static"
            counts[k] = counts.get(k, 0) + 1
        is_ = 1.0
        for k, n in counts.items():
            is_ *= PENALTY.get(k, 1.0) ** n
        wall = time.time() - wall_start
        sim = self.sim_t - t_start
        vram = [float(l.split(",")[1]) for l in open(gpu_log) if l.count(",") >= 2]
        odo = sum(math.dist(p[1:3], q[1:3]) for p, q in zip(self.track, self.track[1:]))
        res.update(outcome=outcome, route_completion=round(rc, 4), route_completion_ref_measured=round(self.completion(), 4), infraction_score=round(is_, 4),
                   driving_score=round(rc * is_, 4), infractions=counts,
                   km_driven=round(odo / 1000, 3),  # odometer from the 1 Hz pose track
                   sim_duration_s=round(sim, 1), wall_duration_s=round(wall, 1),
                   real_time_factor=round(sim / wall, 3) if wall else None,
                   vram_peak_mib=max(vram) if vram else None,
                   vram_mean_mib=round(sum(vram) / len(vram)) if vram else None,
                   scenario=self.scenario_info,
                   tick_stats_last=self.stats[-1] if self.stats else None)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="A")
    ap.add_argument("--routes", default="/home/aw/baseline/scenarios/routes.json")
    ap.add_argument("--mode", default="gt")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-velocity", type=float, default=0.0, help="m/s, 0 = Autoware default")
    ap.add_argument("--min-avg-speed", type=float, default=2.0, help="m/s for the sim-time limit")
    ap.add_argument("--stuck-s", type=float, default=120.0, help="sim s below 0.1 m/s = stuck")
    ap.add_argument("--observe-s", type=float, default=0.0, help="probe: observe this many sim s without route or engagement (0 = off)")
    ap.add_argument("--end-after-hit-s", type=float, default=0.0, help="episodes: end this many sim s after the scenario target was hit (0 = off)")
    ap.add_argument("--wall-limit-s", type=float, default=7200.0)
    ap.add_argument("--waypoint-spacing-m", type=float, default=40.0,
                    help="route waypoints along the reference polyline, so Autoware takes the same path")
    a = ap.parse_args()
    Path(a.run_dir).mkdir(parents=True, exist_ok=True)
    route = json.load(open(a.routes))[a.route]
    rclpy.init()
    n = Runner(a, route)
    res = n.run()
    d = Path(a.run_dir)
    (d / "summary.json").write_text(json.dumps(res, indent=1))
    with open(d / "events.jsonl", "w") as f:
        for e in n.events:
            f.write(json.dumps(e) + "\n")
    with open(d / "track.csv", "w") as f:
        f.write("t_sim,x,y,speed,route_completion\n")
        for row in n.track:
            f.write(",".join(map(str, row)) + "\n")
    print(json.dumps(res, indent=1))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
