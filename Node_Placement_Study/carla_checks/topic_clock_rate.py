#!/usr/bin/env python3
"""topic_clock_rate.py -- rate of a topic in wall time and in simulated time (header stamps), and the /clock rate:
do Autoware's topic monitors misfire because the simulation runs slower than real time? (A15)
    python3 topic_clock_rate.py /planning/trajectory autoware_planning_msgs/msg/Trajectory --seconds 30"""
import sys, time, rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message
from rosgraph_msgs.msg import Clock
topic, typ = sys.argv[1], sys.argv[2]
secs = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 30
rclpy.init(); n = rclpy.create_node("topic_clock_rate")
W, S, C = [], [], []
def cb(m):
    W.append(time.time()); h = getattr(m, "header", None); st = h.stamp if h else m.stamp; S.append(st.sec + st.nanosec * 1e-9)
n.create_subscription(get_message(typ), topic, cb, QoSProfile(depth=20))
n.create_subscription(Clock, "/clock", lambda m: C.append((time.time(), m.clock.sec + m.clock.nanosec * 1e-9)), QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT))
end = time.time() + secs
while time.time() < end: rclpy.spin_once(n, timeout_sec=0.05)
rtf = (C[-1][1] - C[0][1]) / (C[-1][0] - C[0][0]) if len(C) > 1 else None
print(f"{topic}: {len(W)} msgs in {secs:.0f} s wall -> {len(W) / secs:.2f} Hz wall; stamps span {S[-1] - S[0] if len(S) > 1 else 0:.2f} s sim -> "
      f"{(len(S) - 1) / (S[-1] - S[0]) if len(S) > 1 and S[-1] > S[0] else float('nan'):.2f} Hz sim; RTF {rtf}; max wall gap {max((b - a for a, b in zip(W, W[1:])), default=0):.2f} s")
