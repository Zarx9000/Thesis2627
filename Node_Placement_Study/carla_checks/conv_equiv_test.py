"""A14 check: the bridge's vectorised LiDAR conversion gives the same PointCloud2 bytes as upstream."""
import numpy as np
from types import SimpleNamespace as NS
from nusc_carla_bridge import bridge as b
from autoware_carla_interface import carla_ros as cr
rng = np.random.default_rng(0)
n_ch, counts = 8, rng.integers(0, 300, 8)
raw = rng.uniform(-50, 50, (counts.sum(), 4)).astype(np.float32); raw[:, 3] = rng.uniform(0, 1.2, len(raw))
meas = NS(raw_data=raw.tobytes(), get_point_count=lambda i: int(counts[i]))
got = {}
class Pub:
    def __init__(s, k): s.k = k
    def get_subscription_count(s): return 1
    def publish(s, m): got[s.k] = m
def fake(k):
    return NS(sensor_registry=NS(get_sensor=lambda i: NS(frame_id="lidar", parameters={"channels": n_ch})),
              pub_lidar={"L": Pub(k)}, get_msg_header=lambda frame_id, timestamp=None: cr.Header(frame_id=frame_id),
              timestamp=1.0)
b._orig_lidar_upstream = None
import importlib, autoware_carla_interface.carla_ros as fresh
importlib.reload(fresh)                       # unpatched upstream class
fresh.carla_ros2_interface.lidar(fake("up"), meas, "L", 1.0)
b._fast_lidar(fake("fast"), meas, "L", 1.0)
u, f = got["up"], got["fast"]
print("points", u.width, f.width, "point_step", u.point_step, f.point_step, "bytes equal:", bytes(u.data) == bytes(f.data),
      "fields equal:", [(x.name, x.offset, x.datatype) for x in u.fields] == [(x.name, x.offset, x.datatype) for x in f.fields])
