#!/usr/bin/env python3
"""Measure what the nuScenes sensor suite costs CARLA: wall ms per synchronous tick and
(read separately with nvidia-smi) VRAM. Sensors are placed from our sensor kit calibration
(ROS base_link) and converted to CARLA vehicle coordinates the same way the bridge does.

Usage: scripts/container.sh exec python3 tools/offline/sensor_load_test.py \n         ros2_ws/src/nuscenes_sensor_kit_description/config/sensor_kit_calibration.yaml 800 450 200
"""
import math
import os
import sys
import threading
import time

import carla
import yaml

WHEELBASE = 2.85  # Prius, same default as autoware_carla_interface (ASSUMED there)
# SOURCED nuScenes rates [Caesar et al., CVPR 2020]: cameras 12 Hz, LiDAR 20 Hz, radar 13 Hz
RATES = {"cam": 12.0, "lidar": 20.0, "radar": 13.0}


def ros_to_carla(e):
    loc = carla.Location(x=e["x"] - WHEELBASE / 2, y=-e["y"], z=e["z"])
    rot = carla.Rotation(roll=math.degrees(e["roll"]), pitch=-math.degrees(e["pitch"]),
                         yaw=-math.degrees(e["yaw"]))
    return carla.Transform(loc, rot)


def main():
    calib_path, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 200
    no_cams = "--no-cams" in sys.argv
    calib = yaml.safe_load(open(calib_path))["sensor_kit_base_link"]
    hfov = {}
    for line in open(calib_path):
        pass  # FOV is in comments; recomputed below from the generator's values
    # horizontal FOV per camera (deg), from nuScenes intrinsics (see calibration comments)
    for name in calib:
        if name.startswith("CAM"):
            hfov[name] = 89.3 if name.startswith("CAM_BACK/") else 64.7

    client = carla.Client(os.environ.get("CARLA_HOST", "localhost"), 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    bpl = world.get_blueprint_library()
    ego = world.spawn_actor(bpl.find("vehicle.toyota.prius"), world.get_map().get_spawn_points()[0])
    actors, counts, lock = [ego], {}, threading.Lock()

    def cb(tag):
        def f(_):
            with lock:
                counts[tag] = counts.get(tag, 0) + 1
        return f

    for name, e in calib.items():
        if name.startswith("CAM") and not no_cams:
            bp = bpl.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(w))
            bp.set_attribute("image_size_y", str(h))
            bp.set_attribute("fov", f"{hfov[name]:.2f}")
            bp.set_attribute("sensor_tick", f"{1 / RATES['cam']:.4f}")
        elif name.startswith("velodyne"):
            # HDL-32E: 32 beams, +10.67/-30.67 deg, ~70 m, ~1.39 M pts/s (dual return)
            # SOURCED [Velodyne HDL-32E datasheet]; single return in CARLA -> ~0.7 M pts/s
            bp = bpl.find("sensor.lidar.ray_cast")
            for k, v in dict(channels=32, upper_fov=10.67, lower_fov=-30.67, range=70,
                             rotation_frequency=20, points_per_second=700000).items():
                bp.set_attribute(k, str(v))
            bp.set_attribute("sensor_tick", "0.05")
        elif name.startswith("RADAR"):
            # ARS408-21 long range: +-9 deg / 250 m; short range +-45 deg / 70 m [Continental]
            bp = bpl.find("sensor.other.radar")
            for k, v in dict(horizontal_fov=90, vertical_fov=10, range=100,
                             points_per_second=1500).items():
                bp.set_attribute(k, str(v))
            bp.set_attribute("sensor_tick", f"{1 / RATES['radar']:.4f}")
        else:
            continue
        a = world.spawn_actor(bp, ros_to_carla(e), attach_to=ego)
        a.listen(cb(name))
        actors.append(a)
    ego.set_autopilot(True)
    for _ in range(20):
        world.tick()
    with lock:
        counts.clear()
    t0 = time.time()
    for _ in range(n):
        world.tick()
    wall = time.time() - t0
    time.sleep(0.5)
    sim = n * 0.05
    print(f"cams {'off' if no_cams else f'{w}x{h}'}: {n} ticks, {1000 * wall / n:.1f} ms/tick, "
          f"max real-time factor {sim / wall:.2f}")
    with lock:
        for k in sorted(counts):
            print(f"  {k:30s} {counts[k] / sim:.1f} Hz (sim time)")
    for a in actors[::-1]:
        if a.type_id.startswith("sensor"):
            a.stop()
        a.destroy()
    s.synchronous_mode, s.fixed_delta_seconds = False, None
    world.apply_settings(s)


if __name__ == "__main__":
    main()
