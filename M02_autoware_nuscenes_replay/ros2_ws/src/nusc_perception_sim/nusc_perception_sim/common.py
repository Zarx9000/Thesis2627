"""common.py -- Helpers shared by every node of nusc_perception_sim: on_time_jump_back() resets node state when
simulated time jumps backwards (bag restart or scene switch), TfRetryQueue retries messages whose TF has not arrived
yet without ever blocking a callback.
"""
import time
from collections import deque

from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from tf2_ros import TransformException


def on_time_jump_back(node, tf_buffer, reset_fn):
    """Call reset_fn() (and clear the TF buffer) when simulated time jumps backwards.

    With use_sim_time, the node's clock follows /clock from `ros2 bag play`. Restarting or
    switching a scene makes time jump back; without a reset, the TF buffer would still
    hold "future" poses and the grid/lifter state would mix two drives.
    """
    def post(_jump):
        node.get_logger().info('sim time jumped backwards: resetting state')
        if tf_buffer is not None:
            tf_buffer.clear()
        reset_fn()

    threshold = JumpThreshold(min_forward=None, min_backward=Duration(seconds=-0.5), on_clock_change=True)
    # keep a reference, otherwise the callback is garbage-collected
    node._jump_handle = node.get_clock().create_jump_callback(threshold, post_callback=post)


class TfRetryQueue:
    """Hold messages whose TF has not arrived yet and retry them a bit later.

    Why not simply `lookup_transform(..., timeout=...)`? With use_sim_time that wait
    sleeps on the ROS clock, which only advances when this node processes /clock; the
    node is busy waiting, so it deadlocks. Never block inside a callback on sim time.
    """

    def __init__(self, node, handler, max_wait=0.5, period=0.02):
        self.node, self.handler, self.max_wait = node, handler, max_wait
        self.items = deque(maxlen=64)
        node.create_timer(period, self.retry)

    def add(self, *args):
        self.items.append((time.monotonic(), args))

    def retry(self):
        for _ in range(len(self.items)):
            t0, args = self.items.popleft()
            try:
                self.handler(*args)
            except TransformException as e:
                if time.monotonic() - t0 < self.max_wait:
                    self.items.append((t0, args))
                else:
                    self.node.get_logger().warn(f'dropped a message, TF never arrived: {e}',
                                                throttle_duration_sec=5.0)

    def clear(self):
        self.items.clear()
