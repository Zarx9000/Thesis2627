"""
bus.py -- How messages travel from the node to the central unit.

    InProcessBus   default: publish() calls the subscribers directly (one process, no ROS)
    Ros2Bus        ROS 2 Humble: one std_msgs/UInt8MultiArray topic per representation
                   (/camera/rgb, /sensor/events, /sensor/objects, /sensor/occupancy, ...)

Both carry the same wire bytes (representations/wire.py), so switching changes nothing
else. Link timing is not taken from the bus (that would measure this laptop's loopback);
it comes from the link model in metrics/links.py.

Ros2Bus is untested here (no ROS 2 on Windows): run it inside a ROS 2 Humble
environment (Ubuntu 22.04 or the ros:humble Docker image) where `import rclpy` works.
"""

from collections import defaultdict


class InProcessBus:
    def __init__(self):
        self.subs = defaultdict(list)

    def subscribe(self, topic, callback):
        self.subs[topic].append(callback)

    def publish(self, topic, payload):
        for cb in self.subs[topic]:
            cb(topic, payload)

    def spin_once(self, timeout=0.0):
        pass

    def close(self):
        pass


class Ros2Bus:
    def __init__(self, node_name="smart_sensor_sim"):
        import rclpy
        from std_msgs.msg import UInt8MultiArray

        self.rclpy, self.Msg = rclpy, UInt8MultiArray
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(node_name)
        self.pubs = {}

    def subscribe(self, topic, callback):
        self.node.create_subscription(self.Msg, topic, lambda m, t=topic: callback(t, bytes(m.data)), 10)

    def publish(self, topic, payload):
        if topic not in self.pubs:
            self.pubs[topic] = self.node.create_publisher(self.Msg, topic, 10)
        msg = self.Msg()
        msg.data = payload
        self.pubs[topic].publish(msg)

    def spin_once(self, timeout=0.05):
        self.rclpy.spin_once(self.node, timeout_sec=timeout)

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def make_bus(kind="inprocess"):
    if kind == "inprocess":
        return InProcessBus()
    if kind == "ros2":
        return Ros2Bus()
    raise ValueError(f"unknown bus {kind!r}: inprocess | ros2")
