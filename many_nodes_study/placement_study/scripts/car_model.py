#!/usr/bin/env python3
"""
car_model.py -- The CARLA Toyota Prius as the geometric reference for all node layouts.

Input: the skeletal mesh SK_Toyota_Prius exported from the installed CARLA 0.9.16 content with
UE Viewer (umodel -game=ue4.26 -export -gltf) into data/carla_prius/export/ (git-ignored).
It is the mesh of the vehicle.toyota.prius actor (skeleton with the four wheel bones).

Frames
    glTF export (MEASURED from the file): metres, x forward, y up, z to the RIGHT (the left wheels have z < 0).
    actor frame  (this study): x forward, y left, z up, origin = mesh pivot (= CARLA actor origin).
    ego frame    (nuScenes convention, used by every other script): x forward, y left, z up,
                 origin = rear-axle centre on the ground plane.
    ground plane = lowest mesh vertex (tyre contact patch).

Outputs (MEASURED on the mesh unless marked):
    data/carla_prius/prius_ego.glb       body mesh in the ego frame (git-ignored)
    results/car_dimensions.csv           overall dimensions, wheelbase, track, tyre radius, overhangs,
                                         bonnet / beltline / roof heights, comparison with published values
    results/car_profile_side.csv         top surface height along x (centre strip) and body half-width along x
    figures/car_views.png                top, side and front silhouettes with dimensions

    python many_nodes_study/placement_study/scripts/car_model.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402

EXPORT = os.path.join(pp.DATA, "carla_prius", "export_mat", "Carla", "Static", "Car", "4Wheeled", "Toyota_Prius")
PARTS_NPZ = os.path.join(pp.DATA, "carla_prius", "prius_ego_parts.npz")
WINDOW_GLASS = "GlassInstance"                                # window glass material of the CARLA mesh (MEASURED from the export)
EGO_GLB = os.path.join(pp.DATA, "carla_prius", "prius_ego.glb")
FRAME_JSON = os.path.join(pp.DATA, "carla_prius", "frames.json")

# Published dimensions of the 3rd-generation Prius (XW30), SOURCED from secondary sources (see reports/car_model.md).
# Which real generation the CARLA mesh represents is not documented by CARLA; the comparison shows how close it is.
PUBLISHED = {"length_m": (4.460, 4.480), "width_m": (1.745, 1.745), "height_m": (1.490, 1.490), "wheelbase_m": (2.700, 2.700)}


def gltf_to_actor(p):
    """glTF (x fwd, y up, z right) -> actor (x fwd, y left, z up)."""
    p = np.asarray(p, float)
    return np.column_stack([p[..., 0], -p[..., 2], p[..., 1]])


def load_mesh():
    """Whole mesh in the actor frame plus a material name per face (read primitive by primitive)."""
    import pygltflib
    path = os.path.join(EXPORT, "SK_Toyota_Prius.gltf")
    g = pygltflib.GLTF2().load(path)
    wheels = {n.name: gltf_to_actor(np.array([n.translation]))[0] for n in g.nodes if n.name and n.name.startswith("Wheel_")}
    blob = g.binary_blob() if g.buffers[0].uri is None else open(os.path.join(EXPORT, g.buffers[0].uri), "rb").read()

    def read(acc_i):
        a = g.accessors[acc_i]
        bv = g.bufferViews[a.bufferView]
        n = {"SCALAR": 1, "VEC3": 3}[a.type]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a.componentType]
        start = (bv.byteOffset or 0) + (a.byteOffset or 0)
        return np.frombuffer(blob, dt, a.count * n, start).reshape(-1, n) if n > 1 else np.frombuffer(blob, dt, a.count, start)

    V, F, mats, off = [], [], [], 0
    for p in g.meshes[0].primitives:
        v = read(p.attributes.POSITION).astype(float)
        f = read(p.indices).astype(np.int64).reshape(-1, 3)
        V.append(v)
        F.append(f + off)
        mats += [g.materials[p.material].name] * len(f)
        off += len(v)
    v = gltf_to_actor(np.vstack(V))
    faces = np.vstack(F)[:, ::-1]                                 # mirroring one axis flips the winding
    return trimesh.Trimesh(v, faces, process=False), wheels, np.array(mats)


def first_hit(mesh, origins, direction):
    """Distance to the first triangle along a ray and the material of that triangle (nan / '' if none)."""
    from trimesh.ray.ray_triangle import RayMeshIntersector
    if not hasattr(mesh, "_ri"):
        mesh._ri = RayMeshIntersector(mesh)
    dirs = np.tile(np.asarray(direction, float), (len(origins), 1))
    loc, ray_i, tri_i = mesh._ri.intersects_location(origins, dirs, multiple_hits=True)
    dist = np.full(len(origins), np.nan)
    mat = np.array([""] * len(origins), dtype=object)
    for k in range(len(loc)):
        d = np.linalg.norm(loc[k] - origins[ray_i[k]])
        if np.isnan(dist[ray_i[k]]) or d < dist[ray_i[k]]:
            dist[ray_i[k]] = d
            mat[ray_i[k]] = FACE_MAT[tri_i[k]]
    return dist, mat


FACE_MAT = None


def main():
    global FACE_MAT
    m, wheels, face_mat = load_mesh()
    v = m.vertices
    z_ground = v[:, 2].min()
    front = [wheels["Wheel_Front_Left"], wheels["Wheel_Front_Right"]]
    rear = [wheels["Wheel_Rear_Left"], wheels["Wheel_Rear_Right"]]
    x_rear_axle = np.mean([w[0] for w in rear])
    x_front_axle = np.mean([w[0] for w in front])
    origin = np.array([x_rear_axle, 0.0, z_ground])               # ego origin in the actor frame
    FACE_MAT = face_mat
    ego = m.copy()
    ego.vertices = v - origin
    ve = ego.vertices
    os.makedirs(os.path.dirname(EGO_GLB), exist_ok=True)
    ego.export(EGO_GLB)
    np.savez_compressed(PARTS_NPZ, vertices=ve, faces=ego.faces, face_material=face_mat)
    with open(FRAME_JSON, "w") as f:
        json.dump({"ego_origin_in_actor_frame_m": origin.tolist(),
                   "note": "ego = actor - origin; actor = glTF(x, -z, y); MEASURED on SK_Toyota_Prius"}, f, indent=1)

    d = {}
    d["length_m"] = np.ptp(ve[:, 0])
    d["width_with_mirrors_m"] = np.ptp(ve[:, 1])
    d["height_m"] = ve[:, 2].max()
    d["wheelbase_m"] = x_front_axle - x_rear_axle
    d["track_front_m"] = abs(front[0][1] - front[1][1])
    d["track_rear_m"] = abs(rear[0][1] - rear[1][1])
    d["wheel_centre_height_m"] = np.mean([w[2] for w in front + rear]) - z_ground
    d["front_overhang_m"] = ve[:, 0].max() - d["wheelbase_m"]
    d["rear_overhang_m"] = -ve[:, 0].min()
    d["x_front_bumper_ego_m"] = ve[:, 0].max()
    d["x_rear_bumper_ego_m"] = ve[:, 0].min()

    # surface profiles by ray casting on the mesh (first hit), 2 cm steps along x
    xs = np.arange(ve[:, 0].min() + 0.01, ve[:, 0].max(), 0.02)
    hit_top = first_hit(ego, np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, 3.0)]), [0, 0, -1])
    hit_y = {}
    for zc in (0.5, 0.8, 1.0, 1.2):                               # body half-width at several heights, from the left side
        hit_y[zc] = first_hit(ego, np.column_stack([xs, np.full_like(xs, 2.0), np.full_like(xs, zc)]), [0, -1, 0])
    prof = pd.DataFrame(dict(x_m=xs, top_z_m=3.0 - hit_top[0], top_material=hit_top[1],
                             **{f"half_width_z{zc:g}_m": 2.0 - h[0] for zc, h in hit_y.items()}))
    glass = prof[prof.top_material == WINDOW_GLASS]
    ws = glass[glass.x_m > 1.2]                                   # windscreen = window glass hit from above in front of the roof
    d["windscreen_x_from_ego_m"], d["windscreen_x_to_ego_m"] = ws.x_m.min(), ws.x_m.max()
    d["windscreen_z_bottom_m"], d["windscreen_z_top_m"] = ws.top_z_m.min(), ws.top_z_m.max()
    d["windscreen_rake_deg_from_horizontal"] = float(np.degrees(np.arctan2(np.ptp(ws.top_z_m), np.ptp(ws.x_m))))
    d["roof_height_m"] = prof.top_z_m.max()
    d["x_roof_peak_ego_m"] = prof.x_m[prof.top_z_m.idxmax()]
    fwd = prof[prof.x_m > d["wheelbase_m"]]                       # in front of the front axle: bonnet / bumper
    d["bonnet_height_at_front_axle_m"] = float(np.interp(d["wheelbase_m"], prof.x_m, prof.top_z_m))
    d["front_top_height_at_bumper_m"] = float(fwd.top_z_m.dropna().iloc[-3])
    d["width_body_m"] = 2 * float(np.nanmax(prof[[c for c in prof if c.startswith("half_width")]].to_numpy()))   # ray cast at z = 0.5 to 1.2 m (mirrors at about 1.0 m included)
    d["width_body_z0.5_0.8_m"] = 2 * float(np.nanmax(prof[["half_width_z0.5_m", "half_width_z0.8_m"]].to_numpy()))
    d["ground_clearance_between_axles_m"] = float(ve[(ve[:, 0] > 0.3) & (ve[:, 0] < d["wheelbase_m"] - 0.3) & (np.abs(ve[:, 1]) < 0.5), 2].min())
    d["mesh_vertices"] = len(ve)
    d["mesh_faces"] = len(ego.faces)
    d["mesh_watertight"] = bool(ego.is_watertight)

    rows = [dict(quantity=k, value=round(float(val), 4) if isinstance(val, (float, np.floating)) else val, label="MEASURED (CARLA mesh)")
            for k, val in d.items()]
    for k, (lo, hi) in PUBLISHED.items():
        mk = "width_body_z0.5_0.8_m" if k == "width_m" else k
        rows.append(dict(quantity=f"published_{k}", value=f"{lo:.3f}" if lo == hi else f"{lo:.3f} to {hi:.3f}",
                         label="SOURCED (secondary, Prius XW30)"))
        mid = (lo + hi) / 2
        rows.append(dict(quantity=f"difference_{k}", value=round(float(d[mk]) - mid, 4), label="DERIVED (mesh - published mid)"))
    out = pd.DataFrame(rows)
    out.to_csv(pp.out("car_dimensions.csv"), index=False)
    prof.round(4).to_csv(pp.out("car_profile_side.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print("ego frame origin in the actor frame:", origin.round(4), "| wheels (actor frame):", {k: w.round(3).tolist() for k, w in wheels.items()})

    # self-checks
    assert abs(front[0][1] + front[1][1]) < 0.01 and abs(rear[0][1] + rear[1][1]) < 0.01, "wheels not symmetric in y"
    print(f"check: wheel y symmetry front {front[0][1] + front[1][1]:+.4f} m, rear {rear[0][1] + rear[1][1]:+.4f} m; "
          f"ground (min z) at ego z = {ve[:, 2].min():.4f}; lowest point x = {ve[ve[:, 2].argmin(), 0]:.2f} m (should be near an axle)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(9, 11), gridspec_kw=dict(height_ratios=[1.1, 0.9, 0.9]))
    s = np.random.default_rng(0).choice(len(ve), min(60000, len(ve)), replace=False)
    ax[0].scatter(ve[s, 0], ve[s, 2], s=0.2, c="0.4")
    ax[0].plot(prof.x_m, prof.top_z_m, "C3", lw=1, label="top surface (ray cast)")
    g_ = prof.top_material == WINDOW_GLASS
    ax[0].plot(prof.x_m[g_], prof.top_z_m[g_], "c.", ms=2, label="window glass")
    ax[0].legend(fontsize=7, loc="lower center")
    for w in front + rear:
        ax[0].add_patch(plt.Circle((w[0] - origin[0], d["wheel_centre_height_m"]), 0.03, color="C0"))
    ax[0].set_title(f"Side (MEASURED, ego frame): length {d['length_m']:.3f} m, height {d['height_m']:.3f} m, "
                    f"wheelbase {d['wheelbase_m']:.3f} m", fontsize=9)
    ax[1].scatter(ve[s, 0], ve[s, 1], s=0.2, c="0.4")
    ax[1].set_title(f"Top: width {d['width_body_z0.5_0.8_m']:.3f} m body (z 0.5 to 0.8 m), {d['width_with_mirrors_m']:.3f} m with mirrors; "
                    f"track {d['track_front_m']:.3f} / {d['track_rear_m']:.3f} m", fontsize=9)
    ax[2].scatter(ve[s, 1], ve[s, 2], s=0.2, c="0.4")
    ax[2].set_title("Front (looking rearward, y left to the right of the plot)", fontsize=9)
    for a in ax:
        a.set_aspect("equal")
        a.grid(alpha=0.3)
        a.set_xlabel("m")
    ax[2].invert_xaxis()
    print("figure:", pp.savefig(fig, "car_views.png"))


if __name__ == "__main__":
    main()
