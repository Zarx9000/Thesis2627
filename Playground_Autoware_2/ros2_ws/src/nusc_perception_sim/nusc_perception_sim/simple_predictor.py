"""Tracked objects -> predicted objects (the final perception output planning reads).

Input : /perception/object_recognition/tracking/objects   (TrackedObjects, map frame)
Output: /perception/object_recognition/objects            (PredictedObjects, map frame)

Planning does not only need to know where objects ARE, but where they WILL BE over the
next seconds, to check its own planned path for collisions. Autoware's real predictor
(autoware_map_based_prediction) follows the lanes of the Lanelet2 HD map, e.g. a car
in a left-turn lane gets a curved path. nuScenes has no Lanelet2 map, so we use the
simplest physically sensible model instead: constant velocity along the object's
current heading (a straight line), e.g. 5 s ahead in 0.5 s steps.

Stationary or very slow objects get a path that stays in place. This is the same
output type and topic as the real predictor, so planning cannot tell the difference;
swapping in map_based_prediction later is a launch-file change.
"""
import math

import rclpy
from autoware_perception_msgs.msg import (PredictedObject, PredictedObjects,
                                          PredictedPath, TrackedObjects)
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Pose
from rclpy.node import Node

from . import geometry as geo


class SimplePredictor(Node):
    def __init__(self):
        super().__init__('simple_predictor')
        self.declare_parameter('horizon', 5.0)     # [s]
        self.declare_parameter('time_step', 0.5)   # [s]
        self.declare_parameter('min_speed', 0.5)   # [m/s] below this the object is treated as standing still
        self.horizon = self.get_parameter('horizon').value
        self.dt = self.get_parameter('time_step').value
        self.min_speed = self.get_parameter('min_speed').value
        self.pub = self.create_publisher(PredictedObjects, '/perception/object_recognition/objects', 10)
        self.create_subscription(TrackedObjects, '/perception/object_recognition/tracking/objects',
                                 self.on_tracks, 10)

    def on_tracks(self, msg):
        out = PredictedObjects()
        out.header = msg.header
        n_steps = int(round(self.horizon / self.dt))
        for t in msg.objects:
            p = PredictedObject()
            p.object_id = t.object_id
            p.existence_probability = t.existence_probability
            p.classification = t.classification
            p.shape = t.shape
            k = t.kinematics
            p.kinematics.initial_pose_with_covariance = k.pose_with_covariance
            p.kinematics.initial_twist_with_covariance = k.twist_with_covariance
            p.kinematics.initial_acceleration_with_covariance = k.acceleration_with_covariance

            pose0 = k.pose_with_covariance.pose
            yaw = geo.quat_to_yaw(geo.ros_to_quat(pose0.orientation))
            # Autoware twists are in the object's own frame: x = forward, y = left
            vx = k.twist_with_covariance.twist.linear.x
            vy = k.twist_with_covariance.twist.linear.y
            speed = math.hypot(vx, vy)
            if speed < self.min_speed:
                vx = vy = 0.0
            # body-frame velocity -> map-frame velocity
            gx = math.cos(yaw) * vx - math.sin(yaw) * vy
            gy = math.sin(yaw) * vx + math.cos(yaw) * vy

            path = PredictedPath()
            path.time_step = Duration(sec=int(self.dt), nanosec=int((self.dt % 1) * 1e9))
            path.confidence = 1.0
            for i in range(n_steps + 1):
                q = Pose()
                q.position.x = pose0.position.x + gx * self.dt * i
                q.position.y = pose0.position.y + gy * self.dt * i
                q.position.z = pose0.position.z
                q.orientation = pose0.orientation
                path.path.append(q)
            p.kinematics.predicted_paths = [path]
            out.objects.append(p)
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(SimplePredictor())


if __name__ == '__main__':
    main()
