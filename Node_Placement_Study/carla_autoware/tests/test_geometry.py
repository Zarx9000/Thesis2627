"""Unit tests for the coordinate conventions this project depends on.

Run inside the container: scripts/container.sh test
(The bridge module patches the upstream CARLA interface on import, so it needs the
Autoware environment and the workspace built.)
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "offline"))
sys.path.insert(0, str(ROOT / "tools"))

import nuscenes_extrinsics as nx  # noqa: E402


# ----------------------------------------------------------------- nuScenes -> base_link
def link_rpy_deg(quat_wxyz):
    R = nx.quat_to_R(quat_wxyz) @ nx.R_OPT_FROM_LINK
    return [math.degrees(a) for a in nx.R_to_rpy(R)]


def test_rpy_roundtrip():
    for r, p, y in [(0.1, -0.2, 0.3), (0.0, 0.0, -2.5), (-0.05, 0.4, 1.2)]:
        cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
        R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                      [-sp, cp * sr, cp * cr]])
        assert np.allclose(nx.R_to_rpy(R), (r, p, y), atol=1e-9)


def test_front_camera_looks_forward():
    # nuScenes CAM_FRONT optical-frame rotation (scene-0061)
    roll, pitch, yaw = link_rpy_deg([0.4998, -0.5030, 0.4998, -0.4974])
    assert abs(yaw) < 2 and abs(pitch) < 2 and abs(roll) < 2


def test_front_left_camera_looks_left():
    # CAM_FRONT_LEFT: ROS yaw is positive to the LEFT (y left), about +55 deg
    _, _, yaw = link_rpy_deg([0.6757, -0.6736, 0.2121, -0.2112])
    assert 50 < yaw < 60


def test_back_camera_looks_back():
    _, _, yaw = link_rpy_deg([0.5038, -0.4974, -0.4942, 0.5045])
    assert abs(abs(yaw) - 180) < 2


# ----------------------------------------------------------------- bridge conversions
bridge = pytest.importorskip("nusc_carla_bridge.bridge",
                             reason="needs the Autoware container with the workspace built")


def test_ros_to_carla_mirrors_y_and_angles():
    loader = SimpleNamespace(wheelbase=2.85)
    c = bridge._ros_baselink_to_carla_center(
        loader, dict(x=1.5, y=0.5, z=1.5, roll=0.0, pitch=0.1, yaw=math.radians(55)))
    assert c["x"] == pytest.approx(1.5 - 2.85 / 2)   # rear axle -> vehicle centre
    assert c["y"] == pytest.approx(-0.5)             # ROS left = CARLA negative y
    assert c["yaw"] == pytest.approx(-55.0)          # CARLA yaw is clockwise
    assert c["pitch"] == pytest.approx(-math.degrees(0.1))


def test_radar_static_object_has_zero_speed():
    # ego drives +x at 5 m/s, static wall straight ahead: range shrinks at 5 m/s, CARLA reports the
    # range rate -5 (MEASURED 2026-11-18, carla_checks/radar_check.py: static returns = -(u . v_ego))
    v = bridge.compensated_radial_speed([-5.0], [[1.0, 0.0, 0.0]], [5.0, 0.0, 0.0])
    assert v[0] == pytest.approx(0.0)


def test_radar_oncoming_car():
    # ego +5 m/s, oncoming car -10 m/s ahead: closing at 15 m/s (range rate -15); car's own radial speed -10
    v = bridge.compensated_radial_speed([-15.0], [[1.0, 0.0, 0.0]], [5.0, 0.0, 0.0])
    assert v[0] == pytest.approx(-10.0)


# ----------------------------------------------------------------- analysis helpers
def test_mean_ci():
    import analyse
    m, h = analyse.mean_ci([1.0, 1.0, 1.0])
    assert m == 1.0 and h == 0.0
    m, h = analyse.mean_ci([0.0, 1.0])
    assert m == 0.5 and h == pytest.approx(1.96 * math.sqrt(0.5) / math.sqrt(2))
