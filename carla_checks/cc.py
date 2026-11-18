"""
cc.py -- Shared helpers of the CARLA checks: connection and synchronous settings, the ego Prius, conversion of
placement/layouts/*.yaml into CARLA cameras with the crop rendering rules, sensor queues, projection of ground
truth, and decoding of instance segmentation.

Rendering rules (pre-registered, PREREGISTRATION.md / plan Tier 1):
    native    render 256 x 256 at the crop FOV
    bin2      render 512 x 512 at the crop FOV, 2 x 2 mean -> 256 x 256 (models sensor binning)
    bin2_320  render 640 x 640, 2 x 2 mean -> 320 x 320
    square    render 512 x 512 at the crop FOV, area downscale -> 256 x 256 (supersampled stand-in for the
              1080 px sensor square; documented)
    full      wide 120 deg module: render a rectilinear 1600 x 640 source at 150 deg HFOV (covers the lens's
              SOURCED 140 deg diagonal; 1.7x supersampling at the image centre) and remap it into an
              equisolid lens image 256 x 144 (r = 2 f' sin(theta / 2), f' set by the stated 120.3 deg HFOV; this
              model then gives the stated 65.3 deg VFOV exactly). A plain 120 deg pinhole render would give
              off-axis targets up to 1.8x their real pixel height (MEASURED in dev_check: 30.5 vs 16.9 px).
    wide_sq   same remap for the square crop of the 120 deg module
    conv1280  render 1600 x 900 at the nuScenes HFOV (REF); the detector resizes to 1280 or uses 1600
"""
import hashlib
import math
import os
import queue
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLACEMENT = os.path.join(ROOT, "placement")
LAYOUTS = os.path.join(PLACEMENT, "layouts")
RUNS = os.path.join(ROOT, "carla_checks", "runs")
sys.path.insert(0, os.path.join(PLACEMENT, "scripts"))
import layout_io                                              # noqa: E402

TICK = 1.0 / 60.0
RENDER = {"native": (256, 256, 1), "bin2": (512, 512, 2), "bin2_320": (640, 640, 2), "square": (512, 512, 2),
          "full": (1600, 640, 1), "conv1280": (1600, 900, 1)}
REMAP = {"full": dict(src_fov=150.0)}                          # modes rendered through the equisolid lens model


def layout_hash(name):
    with open(os.path.join(LAYOUTS, f"{name}.yaml"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def set_weather(world, name="ClearNoon"):
    import carla
    world.set_weather(getattr(carla.WeatherParameters, name))


def restart_carla(quality="Epic"):
    """Fresh CARLA process (the only crash-safe way to get an identical start state: reloading the world on a
    running server crashed with EXCEPTION_ACCESS_VIOLATION, as in the original baseline's log of 2026-11-17)."""
    import subprocess
    ps = os.path.join(ROOT, "carla_autoware", "scripts", "start_carla.ps1")
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                    "Get-Process CarlaUE4*, CrashReportClient* -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 4"], check=False)
    r = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps, "-Quality", quality],
                       capture_output=True, text=True)
    if "listening" not in r.stdout:
        raise RuntimeError("CARLA did not start: " + r.stdout + r.stderr)


def connect(town="Town01", port=2000, weather="ClearNoon"):
    import carla
    client = carla.Client("127.0.0.1", port)
    client.set_timeout(120.0)
    world = client.get_world()
    if not world.get_map().name.endswith(town):
        world = client.load_world(town)                        # on a fresh server (restart_carla) only
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = TICK
    s.no_rendering_mode = False
    world.apply_settings(s)
    set_weather(world, weather)                                # always explicit (Town01 can load with rain)
    return client, world


def async_off(world):
    s = world.get_settings()
    s.synchronous_mode = False
    s.fixed_delta_seconds = None
    world.apply_settings(s)


def spawn_ego(world, transform):
    bp = world.get_blueprint_library().find("vehicle.toyota.prius")
    bp.set_attribute("role_name", "hero")
    ego = world.spawn_actor(bp, transform)
    ego.set_simulate_physics(False)                           # kinematic: moved by set_transform only
    return ego


REF_RATE_HZ = 30.0                                             # user decision 2026-11-18: REF at 30 Hz like the nodes (nuScenes recorded 12 Hz)


def camera_specs(layout_name, arm=None, rate_override=None):
    """Render specs of every camera of a layout: name, CARLA transform tuple (actor frame), image size, fov,
    downscale factor, network size, rate."""
    lay = layout_io.load(os.path.join(LAYOUTS, f"{layout_name}.yaml"))
    out = []
    for c in lay["cameras"]:
        mode = c["crop"]["mode"]
        w, h, k = RENDER[mode]
        x, y, z, roll, pitch, yaw = layout_io.to_carla_transform(c["pose_xyz_rpy"], lay)
        sp = dict(name=c["name"], arm=arm or layout_name, tier=c["tier"], mode=mode, pod=c["pod"],
                  tf=(x, y, z, roll, pitch, yaw), render=(w, h), fov=float(c["hfov_deg"]), down=k,
                  net=(w, h) if mode == "conv1280" else tuple(c["crop"]["network_input_px"]),   # REF: the 1600x900 image (the detector rescales)
                  rate=float(rate_override or (REF_RATE_HZ if mode == "conv1280" else c["rate_hz"])), pose_ego=c["pose_xyz_rpy"],
                  render_fov=float(c["hfov_deg"]))
        if mode in REMAP:
            sp["render_fov"] = REMAP[mode]["src_fov"]
            sp["remap"] = equisolid_maps(sp["net"], sp["fov"], (w, h), sp["render_fov"])
        out.append(sp)
    return out


_GLASS = None


def gt_mount(sp):
    """Mount of the ground-truth (segmentation) twin. Segmentation cameras render the ego's window glass as opaque
    'Car', so for a camera behind glass the twin sits on the optical axis 5 cm in front of the glass (found by ray
    casting on the MEASURED Prius mesh); the RGB camera stays behind the glass. Parallax <= ~0.15 m."""
    global _GLASS
    import math as m
    x, y, z, roll, pitch, yaw = sp["pose_ego"]
    if _GLASS is None:
        sys.path.insert(0, os.path.join(PLACEMENT, "scripts"))
        import placement as P
        _GLASS = P.Car()
    car = _GLASS
    d = np.array([m.cos(m.radians(pitch)) * m.cos(m.radians(yaw)), m.cos(m.radians(pitch)) * m.sin(m.radians(yaw)), m.sin(m.radians(pitch))])
    g = car.glass_hit((x, y, z), d)
    if np.isnan(g) or g > 0.5:
        return sp["tf"]
    ego = [x + d[0] * (g + 0.05), y + d[1] * (g + 0.05), z + d[2] * (g + 0.05), roll, pitch, yaw]
    lay = {"vehicle": {"ego_origin_in_actor_frame_m": json_origin()}}
    return layout_io.to_carla_transform(ego, lay)


def json_origin():
    import json
    return json.load(open(os.path.join(PLACEMENT, "data", "carla_prius", "frames.json")))["ego_origin_in_actor_frame_m"]


def attach_cameras(world, ego, specs, kinds=("rgb", "inst")):
    """Spawn one camera per spec and kind, each with its own queue. Returns list of (spec, kind, actor, queue).
    Segmentation twins of cameras behind window glass are moved in front of the glass (gt_mount)."""
    import carla
    lib = world.get_blueprint_library()
    bps = {"rgb": "sensor.camera.rgb", "inst": "sensor.camera.instance_segmentation", "sem": "sensor.camera.semantic_segmentation"}
    out = []
    for sp in specs:
        for kind in kinds:
            x, y, z, roll, pitch, yaw = sp["tf"] if kind == "rgb" else gt_mount(sp)
            tf = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
            bp = lib.find(bps[kind])
            bp.set_attribute("image_size_x", str(sp["render"][0]))
            bp.set_attribute("image_size_y", str(sp["render"][1]))
            bp.set_attribute("fov", f"{sp['render_fov']:.4f}")
            bp.set_attribute("sensor_tick", f"{1.0 / sp['rate']:.6f}")
            if kind == "rgb" and bp.has_attribute("motion_blur_intensity"):
                bp.set_attribute("motion_blur_intensity", "0.0")   # identical for every arm; no blur artefacts
            a = world.spawn_actor(bp, tf, attach_to=ego)
            q = queue.Queue()
            a.listen(q.put)
            out.append((sp, kind, a, q))
    return out


def to_array(img, k=1):
    a = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3][:, :, ::-1]   # BGRA -> RGB
    if k > 1:
        h, w = a.shape[0] // k * k, a.shape[1] // k * k
        a = a[:h, :w].reshape(h // k, k, w // k, k, 3).mean((1, 3)).round().astype(np.uint8)
    return a


def inst_ids(img):
    """Instance segmentation: R = semantic tag, G and B = instance id (id = G + 256 * B)."""
    a = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)
    return a[:, :, 2].astype(np.int32), a[:, :, 1].astype(np.int32) + 256 * a[:, :, 0].astype(np.int32)


def intrinsics(w, h, fov):
    f = w / (2 * math.tan(math.radians(fov) / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def project_box(actor, cam_actor, w, h, fov):
    """2D box (x0, y0, x1, y1) of the actor's 3D bounding box in the camera image, or None if behind the camera."""
    bb = actor.bounding_box
    verts = np.array([[v.x, v.y, v.z, 1.0] for v in bb.get_world_vertices(actor.get_transform())]).T
    W2C = np.array(cam_actor.get_transform().get_inverse_matrix())
    p = W2C @ verts                                           # UE camera: x forward, y right, z up
    cam = np.vstack([p[1], -p[2], p[0]])                      # -> standard: x right, y down, z forward
    if np.any(cam[2] <= 0.05):
        if np.all(cam[2] <= 0.05):
            return None
        cam = cam[:, cam[2] > 0.05]
    K = intrinsics(w, h, fov)
    uv = K @ cam
    uv = uv[:2] / uv[2]
    return float(uv[0].min()), float(uv[1].min()), float(uv[0].max()), float(uv[1].max())


def equisolid_maps(net, hfov, src, src_fov):
    """cv2.remap maps from an equisolid output image (net = (W, H), stated HFOV) to a rectilinear source render."""
    W, H = net
    fo = (W / 2) / (2 * math.sin(math.radians(hfov) / 4))
    Ws, Hs = src
    fs = Ws / (2 * math.tan(math.radians(src_fov) / 2))
    u, v = np.meshgrid(np.arange(W) + 0.5 - W / 2, np.arange(H) + 0.5 - H / 2)
    r = np.hypot(u, v)
    th = 2 * np.arcsin(np.clip(r / (2 * fo), 0, 1))
    rho = fs * np.tan(th)
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = np.where(r > 0, rho / r, fs / fo)
    mx = (u * sc + Ws / 2 - 0.5).astype(np.float32)
    my = (v * sc + Hs / 2 - 0.5).astype(np.float32)
    return dict(mx=mx, my=my, fo=fo, fs=fs)


def postprocess(sp, arr, nearest=False):
    """Source render -> network image of the node (binning / downscale / equisolid remap)."""
    import cv2
    if "remap" in sp:
        m = sp["remap"]
        return cv2.remap(arr, m["mx"], m["my"], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    k = sp["down"]
    if k > 1:
        if nearest:
            return arr[k // 2::k, k // 2::k]
        h, w = arr.shape[0] // k * k, arr.shape[1] // k * k
        a = arr[:h, :w].astype(np.float32)
        a = a.reshape(h // k, k, w // k, k, *arr.shape[2:]).mean((1, 3))
        return a.round().astype(arr.dtype)
    return arr


def net_point(sp, x, y):
    """Map a point of the source render to the node's network image (for projected boxes)."""
    if "remap" in sp:
        m = sp["remap"]
        Ws, Hs = sp["render"]
        dx, dy = x - Ws / 2, y - Hs / 2
        rho = math.hypot(dx, dy)
        th = math.atan(rho / m["fs"])
        r = 2 * m["fo"] * math.sin(th / 2)
        s = r / rho if rho > 0 else m["fo"] / m["fs"]
        return dx * s + sp["net"][0] / 2, dy * s + sp["net"][1] / 2
    k = sp["render"][0] / sp["net"][0]
    return x / k, y / k


def lens_point(sp, cam_actor, loc):
    """World point -> pixel in the node's network image through its lens model (equisolid for remapped wide
    modes, pinhole otherwise). Returns (u, v) or None behind the camera."""
    W2C = np.array(cam_actor.get_transform().get_inverse_matrix())
    p = W2C @ np.array([loc.x, loc.y, loc.z, 1.0])
    x, y, z = p[1], -p[2], p[0]                               # right, down, forward
    if z <= 0.01:
        return None
    W, H = sp["net"]
    th = math.atan2(math.hypot(x, y), z)
    phi = math.atan2(y, x)
    if "remap" in sp:
        r = 2 * sp["remap"]["fo"] * math.sin(th / 2)
    else:
        f = W / (2 * math.tan(math.radians(sp["fov"]) / 2))
        r = f * math.tan(th)
    return W / 2 + r * math.cos(phi), H / 2 + r * math.sin(phi)


def pixel_ground_point(sp, u, v, ego_z0=0.0):
    """Ground point (ego frame x forward, y left, on the road plane z = 0) seen at network pixel (u, v) of a camera,
    through its lens model (equisolid for remapped wide crops, pinhole otherwise). None if the ray does not hit
    the ground ahead of the camera."""
    W, H = sp["net"]
    dx, dy = u - W / 2, v - H / 2
    r = math.hypot(dx, dy)
    if "remap" in sp:
        th = 2 * math.asin(min(1.0, r / (2 * sp["remap"]["fo"])))
    else:
        f = W / (2 * math.tan(math.radians(sp["fov"]) / 2))
        th = math.atan2(r, f)
    phi = math.atan2(dy, dx)
    # camera frame (x right, y down, z forward)
    cxr, cyd, czf = math.sin(th) * math.cos(phi), math.sin(th) * math.sin(phi), math.cos(th)
    x, y, z, roll, pitch, yaw = sp["pose_ego"]
    p_, y_ = math.radians(pitch), math.radians(yaw)
    fwd = np.array([math.cos(p_) * math.cos(y_), math.cos(p_) * math.sin(y_), math.sin(p_)])
    left = np.array([-math.sin(y_), math.cos(y_), 0.0])
    up = np.cross(fwd, left)
    d = czf * fwd - cxr * left - cyd * up                      # ego frame direction
    if d[2] >= -1e-6:
        return None
    t = (ego_z0 - z) / d[2]
    return x + t * d[0], y + t * d[1]
