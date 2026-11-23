"""semantic_lidar.py -- LiDAR intensity from surface material instead of CARLA's attenuation value (amendment A14).

Why: CenterPoint takes the point intensity as an input feature (x, y, z, uint8 intensity). The Autoware models are
trained on real sensors (nuScenes + TIER IV, Argoverse 2 + TIER IV), where intensity is a reflectivity. CARLA's
ray-cast LiDAR reports atmospheric attenuation instead, about 250 of 255 for every point at our ranges (MEASURED),
an input the detectors never saw in training.

What: a LiDAR whose mapping entry has `intensity_model: semantic` is spawned as sensor.lidar.ray_cast_semantic (same
rotation, channels, FOV, range, rate; CARLA's drop-off is disabled in our mappings anyway, so the point set is
equivalent). Each point carries the CARLA semantic tag and object id; the published uint8 intensity is

    intensity = clip(R[tag] * f(object), 0, 255)

  R[tag]     class reflectivity on the calibrated-reflectivity scale of automotive LiDARs (0-100 = diffuse
             reflectance in percent, 101-255 = retro-reflectors) [SOURCED convention: Velodyne and Hesai calibrated
             reflectivity output]. The per-class values below are ASSUMED (typical near-infrared reflectance of the
             material; no per-class table for automotive LiDAR was found).
  f(object)  a fixed factor in [0.6, 1.4] per object id (hash), ASSUMED: paint and clothing colours differ, so
             intensity must not identify the class by itself.

No incidence-angle or range term: calibrated reflectivity output compensates both (ASSUMED to be ideal).
Applied identically for every arm (the LiDAR is the same in all of them).
"""
import zlib

import carla
import numpy as np

# CARLA 0.9.14+ semantic tags -> ASSUMED calibrated reflectivity (0-100 diffuse %, >100 retro-reflective)
R = np.full(64, 20.0, dtype=np.float32)
for tag, r in {
    1: 12,    # road (asphalt)
    2: 25,    # sidewalk (concrete)
    3: 30,    # building
    4: 30,    # wall
    5: 25,    # fence
    6: 35,    # pole
    7: 30,    # traffic light housing
    8: 160,   # traffic sign (retro-reflective sheeting)
    9: 50,    # vegetation (high NIR reflectance)
    10: 30,   # terrain
    12: 35,   # pedestrian (clothing, skin)
    13: 35,   # rider
    14: 30,   # car (paint; plates and lamps not modelled)
    15: 30,   # truck
    16: 30,   # bus
    17: 30,   # train
    18: 30,   # motorcycle
    19: 25,   # bicycle
    20: 25,   # static
    21: 25,   # dynamic
    22: 20,   # other
    23: 5,    # water
    24: 60,   # road line (paint with glass beads)
    25: 20,   # ground
    26: 30,   # bridge
    27: 20,   # rail track
    28: 45,   # guard rail
}.items():
    R[tag] = r

SEM_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("idx", "<u4"), ("tag", "<u4")])
_factor_cache = {}


def object_factor(ids):
    """Fixed per-object factor in [0.6, 1.4] (ASSUMED colour spread), stable across frames and runs."""
    out = np.empty(len(ids), dtype=np.float32)
    uniq, inv = np.unique(ids, return_inverse=True)
    vals = np.empty(len(uniq), dtype=np.float32)
    for k, u in enumerate(uniq):
        u = int(u)
        if u not in _factor_cache:
            _factor_cache[u] = 0.6 + 0.8 * (zlib.crc32(u.to_bytes(4, "little")) % 1000) / 999.0
        vals[k] = _factor_cache[u]
    out[:] = vals[inv]
    return out


def semantic_points(meas):
    """(N, 4) float32 array x, y, z, intensity in [0, 1] from a carla.SemanticLidarMeasurement (CARLA frame)."""
    d = np.frombuffer(meas.raw_data, dtype=SEM_DTYPE)
    inten = R[np.minimum(d["tag"], 63)] * object_factor(d["idx"])
    # world surfaces (idx 0) keep the class value
    inten = np.where(d["idx"] == 0, R[np.minimum(d["tag"], 63)], inten)
    out = np.empty((len(d), 4), dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2] = d["x"], d["y"], d["z"]
    out[:, 3] = np.clip(inten, 0, 255) / 255.0
    return out


class _Shim:
    """Looks like a carla.LidarMeasurement to the upstream lidar() conversion: raw_data holds x, y, z, intensity."""

    def __init__(self, meas):
        self._m = meas
        self.raw_data = semantic_points(meas).tobytes()
        self.frame = meas.frame
        self.timestamp = meas.timestamp

    def get_point_count(self, ch):
        return self._m.get_point_count(ch)


def install(cw, cr):
    """Patch the upstream interface (nothing upstream is edited)."""
    orig_setup = cw.SensorWrapper._setup_single_sensor

    def setup_single_sensor(self, bp_library, spec, vehicle):
        if spec.get("type") == "sensor.lidar.ray_cast" and str(spec.get("intensity_model", "")) == "semantic":
            class _Lib:
                def find(_, name):
                    return bp_library.find("sensor.lidar.ray_cast_semantic" if name == "sensor.lidar.ray_cast" else name)
            return orig_setup(self, _Lib(), spec, vehicle)
        return orig_setup(self, bp_library, spec, vehicle)

    cw.SensorWrapper._setup_single_sensor = setup_single_sensor

    orig_cb = cw.CallBack.__call__

    def callback(self, data):
        if isinstance(data, carla.SemanticLidarMeasurement):
            self._data_provider.update_sensor(self._tag, data, data.frame)
        else:
            orig_cb(self, data)

    cw.CallBack.__call__ = callback

    orig_lidar = cr.carla_ros2_interface.lidar

    def lidar(self, meas, id_, timestamp=None):
        if isinstance(meas, carla.SemanticLidarMeasurement):
            meas = _Shim(meas)
        return orig_lidar(self, meas, id_, timestamp)

    cr.carla_ros2_interface.lidar = lidar
