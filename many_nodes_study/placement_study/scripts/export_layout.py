#!/usr/bin/env python3
"""
export_layout.py -- Write the chosen layouts in a simulator-neutral format (layouts/<name>.yaml).

Contents per layout (ego frame: x forward, y left, z up, origin rear-axle centre on the ground; metres, degrees):
    vehicle          CARLA blueprint and the ego-frame origin in the CARLA actor frame (MEASURED, car_model.py)
    pods             name, mount zone, housing centre / axes / size
    cameras          one entry per node: module part number, pod, module id, pose [x, y, z, roll, pitch, yaw],
                     sensor readout (full sensor size), crop (mode, centre, size in sensor px, binning, network
                     input), HFOV / VFOV of the crop, centre focal length of the network input in px, rate
    lidar / radars   the nuScenes calibration poses (identical in every layout, like the CARLA baseline)
The crop centre is the optical axis (yaw / pitch are those of the crop); a simulator renders the full sensor with
the module's lens and cuts the crop, or renders the crop directly with the crop's FOV.

Round-trip check: layout_io.load() of every file gives back the in-memory node poses (difference 0).
    python many_nodes_study/placement_study/scripts/export_layout.py
"""
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import placement as P                                         # noqa: E402
import proposals as Q                                         # noqa: E402
import layout_io                                              # noqa: E402
from model_3d import LIDAR, RADARS                            # noqa: E402

CHOSEN = ["REF_nuscenes", "C90_mixed_native_sides", "C_mixed", "Cb_mixed_multicrop", "C320_mixed_320px"]
CROP = {"full": (1, None), "square": (1, "square"), "bin2": (2, 256), "native": (1, 256), "bin2_320": (2, 320), "conv1280": (1, None)}


def f(x, k=4):
    return [round(float(v), k) for v in np.ravel(x)]


def main():
    car = P.Car()
    cat = P.catalogue()
    props = Q.all_proposals(car)
    frames = json.load(open(os.path.join(pp.DATA, "carla_prius", "frames.json")))
    os.makedirs(os.path.join(pp.HERE, "layouts"), exist_ok=True)
    for name in CHOSEN:
        pods = props[name]
        cams = []
        for pod in pods:
            for n in pod.nodes:
                t = n.tier
                conv = t.mode == "conv1280"
                if conv:
                    sensor = [1600, 900]
                else:
                    sensor = cat["modules"][t.module]["output_px"]
                b, size = CROP[t.mode]
                crop_px = sensor if size is None else ([sensor[1], sensor[1]] if size == "square" else [size * b, size * b])
                cams.append(dict(name=n.name, part=t.module, pod=pod.name, module_id=n.module_id, tier=t.key,
                                 pose_xyz_rpy=f([*n.pos, 0.0, n.pitch, n.yaw]),
                                 sensor_px=list(map(int, sensor)), crop=dict(mode=t.mode, binning=b, size_sensor_px=list(map(int, crop_px)),
                                                                             network_input_px=[t.net_w, t.net_h]),
                                 hfov_deg=round(t.hfov, 3), vfov_deg=round(t.vfov, 3), f_network_px=round(t.f_net, 2),
                                 rate_hz=round(n.fps, 2), detector=("YOLO11n at 1280 px (central)" if conv else "YOLO11n int8 on the node")))
        doc = dict(
            name=name, generated_by="placement_study/scripts/export_layout.py", frame="ego: x forward, y left, z up, origin rear-axle centre on the ground; m, deg",
            vehicle=dict(carla_blueprint="vehicle.toyota.prius", ego_origin_in_actor_frame_m=frames["ego_origin_in_actor_frame_m"],
                         note="actor frame here: x forward, y LEFT, z up (CARLA itself uses y right: negate y and yaw)"),
            pods=[dict(name=p.name, zone=p.zone, zone_desc=P.ZONES[p.zone]["desc"], behind_glass=bool(p.inside), centre_m=f(p.box_centre),
                       axes_rows=f(p.box_axes), size_m=f(p.box_size)) for p in pods],
            cameras=cams,
            lidar=dict(name="LIDAR_TOP", pose_xyz_rpy=f([*LIDAR, 0, 0, 0]), model="nuScenes HDL-32E class, as the CARLA baseline"),
            radars=[dict(name=f"RADAR_{i}", pose_xyz_rpy=f([x, y, z, 0, 0, yaw])) for i, (x, y, z, yaw) in enumerate(RADARS)])
        path = os.path.join(pp.HERE, "layouts", f"{name}.yaml")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# Simulator-neutral layout of the placement study. Do not edit by hand.\n")
            yaml.safe_dump(doc, fh, sort_keys=False)
        back = layout_io.load(path)
        mem = np.array([[*n.pos, n.pitch, n.yaw] for p in pods for n in p.nodes])
        got = np.array([[c["pose_xyz_rpy"][i] for i in (0, 1, 2, 4, 5)] for c in back["cameras"]])
        err = np.abs(mem - got).max()
        print(f"{name}: {len(cams)} cameras, {len(pods)} pods -> {path}; round-trip max pose difference {err:.1e}")
        assert err < 1e-3, "round trip failed"


if __name__ == "__main__":
    main()
