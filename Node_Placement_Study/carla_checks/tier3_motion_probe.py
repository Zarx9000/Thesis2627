#!/usr/bin/env python3
"""
tier3_motion_probe.py -- live diagnosis of an ego that is engaged but does not move (run inside the container during
a Tier 3 run). Prints once per second of wall time: sim time, ego speed, operation mode, MRM state, the planned
trajectory's speed over its first 20 points and its first zero-speed point, the control command (speed, accel),
the actuation command (throttle, brake) and every velocity factor (behavior, status, distance).

    python3 /home/aw/carla_checks/tier3_motion_probe.py --seconds 120
"""
import argparse
import time

import rclpy
from autoware_adapi_v1_msgs.msg import MrmState, OperationModeState, VelocityFactorArray
from autoware_control_msgs.msg import Control
from autoware_planning_msgs.msg import Trajectory
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tier4_vehicle_msgs.msg import ActuationCommandStamped


class Probe(Node):
    def __init__(self):
        super().__init__("motion_probe")
        self.s = {}
        be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        rel = QoSProfile(depth=5)
        lat = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Odometry, "/localization/kinematic_state", lambda m: self.s.update(
            t=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, v=round(m.twist.twist.linear.x, 2)), rel)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", lambda m: self.s.update(mode=m.mode, auto_ok=m.is_autonomous_mode_available), lat)
        self.create_subscription(MrmState, "/api/fail_safe/mrm_state", lambda m: self.s.update(mrm=(m.state, m.behavior)), lat)
        self.create_subscription(Trajectory, "/planning/scenario_planning/trajectory", self.on_traj, rel)
        self.create_subscription(Trajectory, "/planning/trajectory", self.on_traj, rel)
        self.create_subscription(Control, "/control/command/control_cmd", lambda m: self.s.update(
            cmd=(round(m.longitudinal.velocity, 2), round(m.longitudinal.acceleration, 2))), rel)
        self.create_subscription(ActuationCommandStamped, "/control/command/actuation_cmd", lambda m: self.s.update(
            act=(round(m.actuation.accel_cmd, 2), round(m.actuation.brake_cmd, 2))), rel)
        self.create_subscription(VelocityFactorArray, "/api/planning/velocity_factors", lambda m: self.s.update(
            vf=[(f.behavior, f.status, round(f.distance, 1)) for f in m.factors]), rel)

    def on_traj(self, m):
        v = [round(p.longitudinal_velocity_mps, 2) for p in m.points[:20]]
        z = next((i for i, p in enumerate(m.points) if abs(p.longitudinal_velocity_mps) < 0.01), None)
        self.s.update(traj=(len(m.points), v[:6], z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=120)
    a = ap.parse_args()
    rclpy.init()
    n = Probe()
    end, nxt = time.time() + a.seconds, 0
    while time.time() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
        if time.time() >= nxt:
            nxt = time.time() + 1.0
            print(dict(n.s), flush=True)


if __name__ == "__main__":
    main()
