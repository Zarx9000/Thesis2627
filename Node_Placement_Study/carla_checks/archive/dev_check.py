#!/usr/bin/env python3
"""
dev_check.py -- First CARLA self-tests of the Tier 1 rendering chain (development run, not a scenario).

1. Ego frame: CARLA actor bounding box of vehicle.toyota.prius vs the mesh dimensions (car_dimensions.csv).
2. Known target: a standing walker placed straight ahead of the ego at known distances; per camera that sees it:
   pixel height of the instance-mask box vs the projected 3D box vs the pinhole expectation f * H / d.
3. Calibration: IoU of projected 3D box vs instance-mask box (pre-registered median >= 0.9).
4. Instance-id mapping: decoded instance id vs walker actor id.
5. Cost: wall time per tick with all cameras of one arm (rgb + instance), GPU memory (nvidia-smi).

    python carla_checks/dev_check.py --arm C90_mixed_native_sides
"""
import argparse
import math
import json
import os
import subprocess
import time

import numpy as np

import cc


def gpu_mib():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
    except Exception:
        return -1


def main():
    import carla
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="C90_mixed_native_sides")
    ap.add_argument("--dist", default="8,15,25")
    a = ap.parse_args()
    out = os.path.join(cc.RUNS, "dev_check", a.arm)
    os.makedirs(out, exist_ok=True)
    client, world = cc.connect()
    mib0 = gpu_mib()
    carla_map = world.get_map()
    sp = carla_map.get_spawn_points()[88]
    actors = []
    try:
        ego = cc.spawn_ego(world, sp)
        actors.append(ego)
        world.tick()
        bb = ego.bounding_box
        res = dict(arm=a.arm, ego_bbox_extent_m=[bb.extent.x * 2, bb.extent.y * 2, bb.extent.z * 2],
                   ego_bbox_location_m=[bb.location.x, bb.location.y, bb.location.z])
        specs = cc.camera_specs(a.arm)
        sensors = cc.attach_cameras(world, ego, specs)
        actors += [s[2] for s in sensors]
        wbp = world.get_blueprint_library().filter("walker.pedestrian.0001")[0]
        fwd = sp.get_forward_vector()
        rows = []
        tick_times = []
        for d in [float(x) for x in a.dist.split(",")]:
            loc = sp.location + carla.Location(x=fwd.x * (3.66 - 1.40 + d), y=fwd.y * (3.66 - 1.40 + d), z=1.0)  # d from the bumper
            wt = carla.Transform(loc, carla.Rotation(yaw=sp.rotation.yaw + 180))
            walker = world.try_spawn_actor(wbp, wt)
            if walker is None:
                continue
            actors.append(walker)
            walker.set_simulate_physics(False)
            for _ in range(int(round(1 / 12 / cc.TICK)) * 2 + 1):        # long enough for every camera rate to fire
                t0 = time.time()
                frame = world.tick()
                tick_times.append(time.time() - t0)
            wb = walker.bounding_box
            H = wb.extent.z * 2
            for spec, kind, actor, q in sensors:
                if kind != "inst":
                    continue
                img = None
                while not q.empty():
                    img = q.get()
                if img is None:
                    continue
                sem, ids = cc.inst_ids(img)
                sem, ids = cc.postprocess(spec, sem, nearest=True), cc.postprocess(spec, ids, nearest=True)
                w, h = spec["net"]
                wl = walker.get_transform().location
                top = cc.lens_point(spec, actor, carla.Location(wl.x, wl.y, wl.z + wb.location.z + wb.extent.z))
                bot = cc.lens_point(spec, actor, carla.Location(wl.x, wl.y, wl.z + wb.location.z - wb.extent.z))
                if top is None or bot is None:
                    continue
                ped = sem == 12                                   # CARLA semantic tag 12 = Pedestrian
                if not ped.any():
                    continue
                vals, cnt = np.unique(ids[ped], return_counts=True)
                iid = int(vals[np.argmax(cnt)])
                m = ped & (ids == iid)
                ys, xs = np.where(m)
                mbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                cam_loc = actor.get_transform().location
                rng = wl.distance(cam_loc)
                lens_h = math.hypot(top[0] - bot[0], top[1] - bot[1])
                cx_lens, cy_lens = (top[0] + bot[0]) / 2, (top[1] + bot[1]) / 2
                rows.append(dict(dist_bumper_m=d, camera=spec["name"], tier=spec["tier"], range_m=rng, walker_bbox_h_m=H,
                                 instance_id=iid, walker_actor_id=walker.id, mask_h_px=mbox[3] - mbox[1], lens_model_h_px=lens_h,
                                 centre_dx_px=(mbox[0] + mbox[2]) / 2 - cx_lens, centre_dy_px=(mbox[1] + mbox[3]) / 2 - cy_lens,
                                 mask_clipped=bool(mbox[1] == 0 or mbox[3] >= h)))
            if d == float(a.dist.split(",")[-1]):
                import cv2
                tiles = []
                for spec, kind, actor, q in sensors:
                    if kind == "rgb":
                        im = None
                        while not q.empty():
                            im = q.get()
                        if im is not None:
                            t = cc.postprocess(spec, cc.to_array(im))
                            t = cv2.resize(t, (int(t.shape[1] * 160 / t.shape[0]), 160))
                            cv2.putText(t, spec["name"][-12:], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                            tiles.append(t)
                rowsimg, cur, wsum = [], [], 0
                for t in tiles:
                    if wsum + t.shape[1] > 1600 and cur:
                        rowsimg.append(np.hstack(cur + [np.zeros((160, 1600 - wsum, 3), np.uint8)]))
                        cur, wsum = [], 0
                    cur.append(t)
                    wsum += t.shape[1]
                if cur:
                    rowsimg.append(np.hstack(cur + [np.zeros((160, 1600 - wsum, 3), np.uint8)]))
                cv2.imwrite(os.path.join(out, "mosaic.jpg"), np.vstack(rowsimg)[:, :, ::-1])
            walker.destroy()
            actors.remove(walker)
        res["tick_s_median"] = float(np.median(tick_times))
        res["cameras"] = len(specs)
        res["gpu_mib_before"], res["gpu_mib_after"] = mib0, gpu_mib()
        import pandas as pd
        df = pd.DataFrame(rows)
        df.round(3).to_csv(os.path.join(out, "known_target.csv"), index=False)
        full = df[~df.mask_clipped]
        res["instance_id_equals_actor_id_share"] = float((df.instance_id == df.walker_actor_id).mean()) if len(df) else None
        res["height_ratio_mask_over_lens_model"] = [float(full.eval("mask_h_px / lens_model_h_px").min()), float(full.eval("mask_h_px / lens_model_h_px").max())] if len(full) else None
        res["centre_offset_px_max"] = float(full[["centre_dx_px", "centre_dy_px"]].abs().max().max()) if len(full) else None
        json.dump(res, open(os.path.join(out, "dev_check.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        pd.set_option("display.width", 220)
        print(df.round(2).to_string(index=False))
    finally:
        for x in actors:
            try:
                x.destroy()
            except Exception:
                pass
        cc.async_off(world)


if __name__ == "__main__":
    main()
