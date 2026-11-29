"""
data.py -- nuScenes mini keyframes for the fusion testbench: ground truth, LiDAR, radar, cameras.

Everything is expressed in ONE frame per keyframe: the ego frame (x forward, y left, z up, origin
under the rear axle) at the LiDAR keyframe timestamp `t_ref`. Each sensor reading has its own
timestamp (cameras fire over ~50 ms, radars at 13 Hz); it is moved to the reference frame through
the global frame with the ego pose at its own time (motion compensation):

    T_ref_sensor = inv(E(t_ref)) @ E(t_s) @ T_ego_sensor          E = ego pose in the global frame

Ground truth
    nuScenes 3D boxes, filtered like the nuScenes detection benchmark: boxes with zero LiDAR and zero
    radar points are dropped [1]. Velocity from the previous and next annotation of the same instance
    (as the nuScenes devkit computes it), rotated into the reference frame: ground-relative velocity.
    group: 'vehicle' (car, truck, bus, trailer, construction), 'pedestrian', or 'ignore' (bicycle,
    motorcycle, barriers, cones, other static or movable objects). Detections on 'ignore' objects are
    neither hits nor false alarms (the camera detectors are not trained on them).

Readers written here because nuscenes-devkit is not installed:
    LiDAR  samples/LIDAR_TOP/*.pcd.bin   float32 x, y, z, intensity, ring
    radar  samples/RADAR_*/*.pcd         binary PCD v0.7, 18 fields; filtered with the devkit defaults
                                         (invalid_state 0, dyn_prop 0..6, ambig_state 3) [1]

Reused (imported, not copied): load_tables / CAMS from emulation/nuscenes_node_emulation.py,
geometry.py and labels.py from M02_autoware_nuscenes_replay.

    python M03_offline_analysis/fusion/data.py            prints a summary of the dataset as loaded
"""

import math
import os
import pickle
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "emulation"))
import common as cm                                           # noqa: E402

sys.path.insert(0, cm.NUSC_SIM)
import geometry as geo                                        # noqa: E402
import labels as lab                                          # noqa: E402
from nuscenes_node_emulation import CAMS, load_tables         # noqa: E402

RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
LIDAR = "LIDAR_TOP"
CACHE = os.path.join(cm.ROOT, "data", "fusion_cache")
INDEX = os.path.join(CACHE, "frames.pkl")
MAX_RANGE = 50.0                    # m, evaluation radius (same as the Autoware playground evaluator)

GROUPS = {"unknown": 0, "vehicle": 1, "pedestrian": 2}
GROUP_OF_LABEL = {lab.CAR: "vehicle", lab.TRUCK: "vehicle", lab.BUS: "vehicle", lab.TRAILER: "vehicle",
                  lab.PEDESTRIAN: "pedestrian"}

# binary radar PCD layout (from the file header): 43 bytes per point
RADAR_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("dyn_prop", "i1"), ("id", "<i2"), ("rcs", "<f4"),
                        ("vx", "<f4"), ("vy", "<f4"), ("vx_comp", "<f4"), ("vy_comp", "<f4"),
                        ("is_quality_valid", "i1"), ("ambig_state", "i1"), ("x_rms", "i1"), ("y_rms", "i1"),
                        ("invalid_state", "i1"), ("pdh0", "i1"), ("vx_rms", "i1"), ("vy_rms", "i1")])


@dataclass
class Camera:
    name: str
    K: np.ndarray            # 3x3
    T_ref_cam: np.ndarray    # 4x4, camera optical frame -> reference ego frame (motion compensated)
    W: int
    H: int
    file: str
    img_idx: int             # row index in data/emulation_cache (sorted samples x CAMS)
    dt: float                # camera time minus t_ref [s]


@dataclass
class Frame:
    sample: str
    scene: str
    t_ref: float
    T_global_ref: np.ndarray
    gt: list                 # list of dict, see load_gt
    cams: dict               # name -> Camera
    lidar: list              # [(file, T_ref_lidar, dt)] newest first
    radar: list = field(default_factory=list)   # [(channel, file, T_ref_radar, dt)] newest first per radar


def _T(rec):
    return geo.make_T(rec["translation"], rec["rotation"])


def _chain_prev(t, sd, n):
    out = [sd]
    while len(out) < n and out[-1]["prev"]:
        out.append(t["sd_by_token"][out[-1]["prev"]])
    return out


def build_index(lidar_sweeps=10, radar_sweeps=6):
    """Parse the JSON tables once and pickle the per-keyframe geometry (no point data)."""
    t = load_tables(cm.NUSC_ROOT)
    import json
    with open(os.path.join(cm.NUSC_ROOT, "v1.0-mini", "scene.json")) as f:
        scenes = {s["token"]: s["name"] for s in json.load(f)}
    t["sd_by_token"] = {sd["token"]: sd for sd in t["sample_data"]}
    ann_by_token = {a["token"]: a for anns in t["anns"].values() for a in anns}

    key = {}
    for sd in t["sample_data"]:
        if sd["is_key_frame"]:
            ch = t["sensor"][t["calibrated_sensor"][sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
            key.setdefault(sd["sample_token"], {})[ch] = sd
    samples = sorted(s for s in key if all(c in key[s] for c in CAMS))   # same order as the detection cache

    def ego(sd):
        return _T(t["ego_pose"][sd["ego_pose_token"]])

    def calib(sd):
        return t["calibrated_sensor"][sd["calibrated_sensor_token"]]

    frames = []
    for si, stok in enumerate(samples):
        lsd = key[stok][LIDAR]
        t_ref = lsd["timestamp"] * 1e-6
        E_ref = ego(lsd)
        T_ref_global = geo.invert_T(E_ref)

        def to_ref(sd):
            return T_ref_global @ ego(sd) @ _T(calib(sd))

        cams = {}
        for ci, ch in enumerate(CAMS):
            sd = key[stok][ch]
            cams[ch] = Camera(ch, np.array(calib(sd)["camera_intrinsic"]), to_ref(sd), sd["width"], sd["height"],
                              sd["filename"], si * len(CAMS) + ci, sd["timestamp"] * 1e-6 - t_ref)
        lidar = [(sd["filename"], to_ref(sd), sd["timestamp"] * 1e-6 - t_ref) for sd in _chain_prev(t, lsd, lidar_sweeps)]
        radar = [(ch, sd["filename"], to_ref(sd), sd["timestamp"] * 1e-6 - t_ref)
                 for ch in RADARS if ch in key[stok] for sd in _chain_prev(t, key[stok][ch], radar_sweeps)]

        gt = []
        R_ref_global = T_ref_global[:3, :3]
        for a in t["anns"][stok]:
            if a["num_lidar_pts"] + a["num_radar_pts"] == 0:
                continue
            cat = t["category"][t["instance"][a["instance_token"]]["category_token"]]["name"]
            label = lab.nuscenes_to_autoware(cat, include_static=True)
            group = GROUP_OF_LABEL.get(label, "ignore")
            T_ref_obj = T_ref_global @ _T(a)
            x, y, z = T_ref_obj[:3, 3]
            w, l, h = a["size"]
            yaw = math.atan2(T_ref_obj[1, 0], T_ref_obj[0, 0])
            v = _ann_velocity(a, ann_by_token, t["sample"])
            vx, vy = (R_ref_global @ np.array([v[0], v[1], 0.0]))[:2] if v is not None else (np.nan, np.nan)
            gt.append(dict(x=x, y=y, z=z, l=l, w=w, h=h, yaw=yaw, vx=vx, vy=vy, group=group, label=label,
                           category=cat, n_lidar=a["num_lidar_pts"], n_radar=a["num_radar_pts"],
                           vis=int(a["visibility_token"]), instance=a["instance_token"], T_ref_obj=T_ref_obj))
        frames.append(Frame(stok, scenes[t["sample"][stok]["scene_token"]], t_ref, E_ref, gt, cams, lidar, radar))

    os.makedirs(CACHE, exist_ok=True)
    with open(INDEX, "wb") as f:
        pickle.dump(frames, f)
    return frames


def _ann_velocity(a, by_token, samples, max_dt=1.5):
    """Global-frame velocity from neighbouring annotations, as nuscenes-devkit box_velocity does [1]."""
    prev, nxt = by_token.get(a["prev"]) if a["prev"] else None, by_token.get(a["next"]) if a["next"] else None
    first, last = prev or a, nxt or a
    if first is last:
        return None
    dt = (samples[last["sample_token"]]["timestamp"] - samples[first["sample_token"]]["timestamp"]) * 1e-6
    allowed = 2 * max_dt if (prev and nxt) else max_dt
    if dt <= 0 or dt > allowed:
        return None
    return (np.array(last["translation"]) - np.array(first["translation"])) / dt


def frames(rebuild=False, max_samples=None):
    if rebuild or not os.path.exists(INDEX):
        out = build_index()
    else:
        with open(INDEX, "rb") as f:
            out = pickle.load(f)
    return out[:max_samples] if max_samples else out


# ---------------------------------------------------------------------------------------------------
def lidar_points(fr, sweeps=1, ego_box=(-1.5, 4.5, -1.3, 1.3), ring_step=1):
    """LiDAR points (N x 5: x, y, z, intensity, dt) in the reference frame; points on the ego car removed.
    ring_step > 1 keeps every n-th of the 32 beams (emulates a cheaper LiDAR with fewer beams)."""
    out = []
    for fn, T, dt in fr.lidar[:sweeps]:
        p = np.fromfile(os.path.join(cm.NUSC_ROOT, fn), dtype=np.float32).reshape(-1, 5)
        if ring_step > 1:
            p = p[p[:, 4].astype(int) % ring_step == 0]
        xyz = (T[:3, :3] @ p[:, :3].T + T[:3, 3:4]).T
        out.append(np.column_stack([xyz, p[:, 3], np.full(len(p), dt)]))
    pts = np.vstack(out)
    x0, x1, y0, y1 = ego_box
    on_ego = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
    return pts[~on_ego]


def read_radar(path):
    with open(path, "rb") as f:
        data = f.read()
    i = data.index(b"DATA binary")
    n = int(data[data.index(b"POINTS") + 6:i].split()[0])
    i = data.index(b"\n", i) + 1
    return np.frombuffer(data[i:i + n * RADAR_DTYPE.itemsize], dtype=RADAR_DTYPE)


def radar_points(fr, sweeps=1, filtered=True):
    """Radar points in the reference frame: N x 7 (x, y, z, vx, vy, rcs, sensor index).

    vx, vy: ego-motion compensated (ground-relative) radial velocity components, rotated into the reference
    frame. Older sweeps are moved to t_ref with their own velocity (the nuScenes devkit does not do this).
    """
    out, per = [], {}
    for ch, fn, T, dt in fr.radar:
        per.setdefault(ch, []).append((fn, T, dt))
    for k, ch in enumerate(RADARS):
        for fn, T, dt in per.get(ch, [])[:sweeps]:
            r = read_radar(os.path.join(cm.NUSC_ROOT, fn))
            if filtered:
                r = r[(r["invalid_state"] == 0) & (r["dyn_prop"] <= 6) & (r["ambig_state"] == 3)]
            xyz = (T[:3, :3] @ np.vstack([r["x"], r["y"], r["z"]]) + T[:3, 3:4]).T
            v = (T[:3, :3] @ np.vstack([r["vx_comp"], r["vy_comp"], np.zeros(len(r))])).T
            xyz[:, :2] -= v[:, :2] * dt                       # dt < 0 for older sweeps: move forward in time
            out.append(np.column_stack([xyz, v[:, :2], r["rcs"], np.full(len(r), k)]))
    return np.vstack(out) if out else np.zeros((0, 7))


def eval_gt(fr, max_range=MAX_RANGE):
    """Ground truth within the evaluation radius, split in targets (vehicle, pedestrian) and ignore regions."""
    rng = lambda g: math.hypot(g["x"], g["y"])                # noqa: E731
    tgt = [g for g in fr.gt if g["group"] != "ignore" and rng(g) <= max_range]
    ign = [g for g in fr.gt if g["group"] == "ignore" and rng(g) <= max_range + 5]
    return tgt, ign


def main():
    import data                                              # pickle under the module name, not __main__
    fr = data.frames(rebuild=True)
    n_gt = sum(len(eval_gt(f)[0]) for f in fr)
    from collections import Counter
    c = Counter(g["group"] for f in fr for g in eval_gt(f)[0])
    v_ok = np.mean([np.isfinite(g["vx"]) for f in fr for g in eval_gt(f)[0]])
    p = lidar_points(fr[0])
    r = radar_points(fr[0])
    dts = [c.dt for f in fr for c in f.cams.values()]
    print(f"{len(fr)} keyframes in {len({f.scene for f in fr})} scenes (MEASURED)")
    print(f"evaluation GT within {MAX_RANGE:g} m: {n_gt} boxes {dict(c)}; velocity available for {v_ok:.1%}")
    print(f"frame 0: {len(p)} LiDAR points (1 sweep, ego removed), {len(r)} radar points (5 radars, 1 sweep, filtered)")
    print(f"camera time minus LiDAR time: {min(dts) * 1e3:.0f} to {max(dts) * 1e3:.0f} ms")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------------------------------
# 12 Hz tracker steps (all sweeps, not only keyframes)
STEPS = os.path.join(CACHE, "steps.pkl")


def build_steps(max_dt_cam=0.06, max_dt_lidar=0.05, max_dt_radar=0.08):
    """One Frame per CAM_FRONT image (keyframes and sweeps): reference = ego frame at that camera time.

    Every other camera, the LiDAR and each radar contribute their reading closest in time (within the
    given windows), motion-compensated into the reference frame. Frame.sample is the keyframe sample token
    when CAM_FRONT is a keyframe, else ''. Camera img_idx points into sweep_images.csv.
    """
    import json
    import pandas as pd
    t = load_tables(cm.NUSC_ROOT)
    with open(os.path.join(cm.NUSC_ROOT, "v1.0-mini", "scene.json")) as f:
        scenes = {s["token"]: s["name"] for s in json.load(f)}
    imgs = pd.read_csv(os.path.join(CACHE, "sweep_images.csv"))
    img_idx = {tok: i for i, tok in enumerate(imgs.token)}
    by = {}
    for sd in t["sample_data"]:
        ch = t["sensor"][t["calibrated_sensor"][sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        sc = scenes[t["sample"][sd["sample_token"]]["scene_token"]]
        by.setdefault((sc, ch), []).append(sd)
    for v in by.values():
        v.sort(key=lambda s: s["timestamp"])
    ts = {k: np.array([s["timestamp"] for s in v]) * 1e-6 for k, v in by.items()}

    def ego(sd):
        return _T(t["ego_pose"][sd["ego_pose_token"]])

    def calib(sd):
        return t["calibrated_sensor"][sd["calibrated_sensor_token"]]

    def nearest(sc, ch, tt, win):
        if (sc, ch) not in ts:
            return None
        j = int(np.argmin(np.abs(ts[(sc, ch)] - tt)))
        return by[(sc, ch)][j] if abs(ts[(sc, ch)][j] - tt) <= win else None

    steps = []
    for sc in sorted(set(scenes.values())):
        for sd0 in by[(sc, "CAM_FRONT")]:
            t_ref = sd0["timestamp"] * 1e-6
            E_ref = ego(sd0)
            T_ref_global = geo.invert_T(E_ref)

            def to_ref(sd):
                return T_ref_global @ ego(sd) @ _T(calib(sd))

            cams = {}
            for ch in CAMS:
                sd = sd0 if ch == "CAM_FRONT" else nearest(sc, ch, t_ref, max_dt_cam)
                if sd is not None:
                    cams[ch] = Camera(ch, np.array(calib(sd)["camera_intrinsic"]), to_ref(sd), sd["width"], sd["height"],
                                      sd["filename"], img_idx[sd["token"]], sd["timestamp"] * 1e-6 - t_ref)
            lsd = nearest(sc, LIDAR, t_ref, max_dt_lidar)
            lidar = [(lsd["filename"], to_ref(lsd), lsd["timestamp"] * 1e-6 - t_ref)] if lsd else []
            radar = []
            for ch in RADARS:
                rsd = nearest(sc, ch, t_ref, max_dt_radar)
                if rsd is not None:
                    radar.append((ch, rsd["filename"], to_ref(rsd), rsd["timestamp"] * 1e-6 - t_ref))
            steps.append(Frame(sd0["sample_token"] if sd0["is_key_frame"] else "", sc, t_ref, E_ref, [], cams, lidar, radar))
    with open(STEPS, "wb") as f:
        pickle.dump(steps, f)
    return steps


def steps(rebuild=False):
    if rebuild or not os.path.exists(STEPS):
        import data
        return data.build_steps()
    with open(STEPS, "rb") as f:
        return pickle.load(f)
