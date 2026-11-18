#!/usr/bin/env python3
"""
radar_check.py -- Spurious radar returns on an empty map (artifact 2 of the plan).

The ego Prius drives on CARLA's autopilot (physics on, so the actor velocities the radar uses are real) through
empty Town01 for --seconds, including junction turns, with the five nuScenes radars configured exactly as in the
copied bridge mapping (carla_autoware/.../sensor_mapping_nuscenes_800x450.yaml). Every return is a static-world
return, so every return classified as 'moving' is spurious.

Classification as in the bridge (bridge.py, publish_radar): radial speed over ground
    v_r = sign * carla_velocity + u . v_ego          (sign -1; v_ego = ego linear velocity; rotation ignored)
moving if |v_r| > 1.0 m/s. Compared with the rigid-body compensation
    v_r = sign * carla_velocity + u . (v_ego + omega x r_sensor)
where r_sensor is the radar position relative to the ego's centre of mass (actor location) and omega the ego
angular velocity. Outputs: carla_checks/runs/artifacts/radar_check.json and a CSV per scan.

    python carla_checks/radar_check.py --seconds 90
"""
import argparse
import json
import math
import os
import queue

import numpy as np
import yaml

import cc

MAPPING = os.path.join(cc.ROOT, "carla_autoware", "ros2_ws", "src", "nusc_carla_bridge", "config", "sensor_mapping_nuscenes_800x450.yaml")
CALIB = os.path.join(cc.ROOT, "carla_autoware", "ros2_ws", "src", "nuscenes_sensor_kit_description", "config", "sensor_kit_calibration.yaml")


def main():
    import carla
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--min-speed", type=float, default=1.0)
    a = ap.parse_args()
    out = os.path.join(cc.RUNS, "artifacts")
    os.makedirs(out, exist_ok=True)
    client, world = cc.connect()
    world = client.reload_world(False)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    cc.set_weather(world)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(0)
    mapping = yaml.safe_load(open(MAPPING))["sensor_mappings"]
    calib = yaml.safe_load(open(CALIB))
    calib = calib.get("sensor_kit_base_link", calib)
    actors = []
    try:
        bp = world.get_blueprint_library().find("vehicle.toyota.prius")
        ego = world.spawn_actor(bp, world.get_map().get_spawn_points()[88])
        actors.append(ego)
        radars = []
        for key, m in mapping.items():
            if m["carla_type"] != "sensor.other.radar":
                continue
            frame = key.split("/")[0]
            c = calib.get(f"{frame}/radar_link") or calib.get(frame) or calib.get(key)
            if c is None:
                raise KeyError(f"no calibration for {key}")
            rbp = world.get_blueprint_library().find("sensor.other.radar")
            for k, v in m["parameters"].items():
                if rbp.has_attribute(k):
                    rbp.set_attribute(k, str(v))
            # calibration: ROS base_link (rear axle, y left, rad) -> CARLA actor frame (y right, deg); the actor origin
            # is the mesh pivot, 1.399 m ahead of the rear axle (MEASURED, placement/data/carla_prius/frames.json)
            x = c["x"] - 1.3992
            tf = carla.Transform(carla.Location(x=x, y=-c["y"], z=c["z"]), carla.Rotation(roll=math.degrees(c["roll"]), pitch=-math.degrees(c["pitch"]), yaw=-math.degrees(c["yaw"])))
            r = world.spawn_actor(rbp, tf, attach_to=ego)
            q = queue.Queue()
            r.listen(q.put)
            radars.append((frame, r, q))
            actors.append(r)
        ego.set_autopilot(True, tm.get_port())
        tm.ignore_lights_percentage(ego, 100.0)
        rows, samples = [], []
        for k in range(int(a.seconds / 0.05)):
            world.tick()
            tf = ego.get_transform()
            v = ego.get_velocity()
            w = ego.get_angular_velocity()                    # deg/s in CARLA
            v_ego = np.array([v.x, v.y, v.z])
            omega = np.radians([w.x, w.y, w.z])
            for name, r, q in radars:
                while not q.empty():
                    meas = q.get()
                    raw = np.frombuffer(meas.raw_data, dtype=np.float32).reshape(-1, 4)
                    if raw.size == 0:
                        continue
                    vel, az, alt, depth = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
                    local = np.c_[depth * np.cos(alt) * np.cos(az), depth * np.cos(alt) * np.sin(az), depth * np.sin(alt), np.ones(len(raw))]
                    M = np.array(meas.transform.get_matrix())
                    wp = (M @ local.T).T[:, :3]
                    sp = np.array([meas.transform.location.x, meas.transform.location.y, meas.transform.location.z])
                    u = wp - sp
                    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
                    v_bridge = -vel + u @ v_ego
                    lever = sp - np.array([tf.location.x, tf.location.y, tf.location.z])
                    v_rigid = -vel + u @ (v_ego + np.cross(omega, lever))
                    v_plus = vel + u @ (v_ego + np.cross(omega, lever))      # sign +1, rotation term +omega
                    v_plus_lin = vel + u @ v_ego                              # sign +1, linear velocity only
                    v_plus_neg = vel + u @ (v_ego - np.cross(omega, lever))  # sign +1, rotation term -omega
                    proj = u @ v_ego
                    if len(rows) % 200 == 0:
                        samples.extend([(float(a_), float(b_)) for a_, b_ in zip(vel[:20], proj[:20])])
                    ground = wp[:, 2] < tf.location.z + 0.3 - 0.3   # returns within 0.3 m of the road plane under the ego
                    rows.append(dict(t=round(k * 0.05, 2), radar=name, n=len(raw), speed=float(np.linalg.norm(v_ego)),
                                     yaw_rate_dps=float(w.z), moving_bridge=int((np.abs(v_bridge) > a.min_speed).sum()),
                                     moving_rigid=int((np.abs(v_rigid) > a.min_speed).sum()),
                                     moving_plus=int((np.abs(v_plus) > a.min_speed).sum()),
                                     moving_plus_lin=int((np.abs(v_plus_lin) > a.min_speed).sum()),
                                     moving_plus_neg=int((np.abs(v_plus_neg) > a.min_speed).sum()), ground=int(ground.sum())))
        import pandas as pd
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, "radar_scans.csv"), index=False)
        turn = df.yaw_rate_dps.abs() > 5
        res = dict(scans=len(df), returns=int(df.n.sum()),
                   spurious_moving_share_bridge=float(df.moving_bridge.sum() / df.n.sum()),
                   spurious_moving_share_rigid=float(df.moving_rigid.sum() / df.n.sum()),
                   bridge_share_straight=float(df[~turn].moving_bridge.sum() / max(df[~turn].n.sum(), 1)),
                   bridge_share_turning=float(df[turn].moving_bridge.sum() / max(df[turn].n.sum(), 1)),
                   rigid_share_straight=float(df[~turn].moving_rigid.sum() / max(df[~turn].n.sum(), 1)),
                   rigid_share_turning=float(df[turn].moving_rigid.sum() / max(df[turn].n.sum(), 1)),
                   scans_turning=int(turn.sum()), ground_share=float(df.ground.sum() / df.n.sum()),
                   mean_speed_ms=float(df.speed.mean()),
                   spurious_moving_share_sign_plus_rigid=float(df.moving_plus.sum() / df.n.sum()),
                   plus_share_straight=float(df[~turn].moving_plus.sum() / max(df[~turn].n.sum(), 1)),
                   plus_share_turning=float(df[turn].moving_plus.sum() / max(df[turn].n.sum(), 1)),
                   share_plus_linear_only=float(df.moving_plus_lin.sum() / df.n.sum()),
                   share_plus_linear_only_turning=float(df[turn].moving_plus_lin.sum() / max(df[turn].n.sum(), 1)),
                   share_plus_minus_omega=float(df.moving_plus_neg.sum() / df.n.sum()),
                   share_plus_minus_omega_turning=float(df[turn].moving_plus_neg.sum() / max(df[turn].n.sum(), 1)),
                   corr_carla_velocity_vs_u_dot_vego=float(np.corrcoef(np.array(samples).T)[0, 1]) if len(samples) > 2 else None)
        json.dump(res, open(os.path.join(out, "radar_check.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
    finally:
        try:
            tm.set_synchronous_mode(False)
        except Exception:
            pass
        for x in actors[::-1]:
            try:
                x.destroy()
            except Exception:
                pass
        cc.async_off(world)


if __name__ == "__main__":
    main()
