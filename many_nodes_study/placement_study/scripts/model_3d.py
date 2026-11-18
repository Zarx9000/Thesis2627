#!/usr/bin/env python3
"""
model_3d.py -- Dimensioned 3D models and drawings of every proposal (Phase 4).

Per proposal:
    models_3d/<proposal>.glb        CARLA Prius mesh (glass translucent), pod housings and camera modules at true
                                    size (module body + lens barrel from the SOURCED drawings), FOV frusta per node
                                    (colour = tier, drawn 2.5 m long), LiDAR and radars at the nuScenes poses
    figures/layout_<proposal>.png   top / side / rear orthographic views with pods and FOV wedges (top view to 6 m)
    results/mounts_<proposal>.csv   mount table: pod, zone, centre (mm), size (mm), modules, tiers, yaw / pitch

LiDAR / radar poses: nuScenes calibration (configs of the parent study), same (x, y, z) in the ego frame as in the
nuScenes rig; their housings are display boxes (sizes ASSUMED, not used in any check). The front radar of nuScenes
(x = 3.41 m) lies inside the Prius bumper shell (x = 3.66 m); it is drawn where the calibration puts it.

    python many_nodes_study/placement_study/scripts/model_3d.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import placement as P                                         # noqa: E402
import proposals as Q                                         # noqa: E402
from placement_check import node_axes                         # noqa: E402

TIER_RGBA = {"tele": (220, 60, 40), "tele2": (150, 20, 120), "mid": (240, 150, 30), "wide_sq": (60, 140, 220),
             "wide_full": (40, 170, 90), "wide_bin2": (90, 90, 200)}
CONV_RGBA = (120, 120, 120)
FRUSTUM_M = 2.5
LIDAR = [0.94, 0.00, 1.84]
RADARS = [[3.41, 0.00, 0.50, 0], [2.42, 0.80, 0.78, 90], [2.42, -0.80, 0.77, -90], [-0.56, 0.63, 0.53, 174], [-0.56, -0.62, 0.53, -176]]


def color(t, a=255):
    c = CONV_RGBA if t.mode == "conv1280" else TIER_RGBA.get(t.key, (100, 100, 100))
    return np.array([*c, a], np.uint8)


def oriented_box(size, centre, axes, rgba):
    b = trimesh.creation.box(extents=size)
    T = np.eye(4)
    T[:3, :3] = axes.T
    T[:3, 3] = centre
    b.apply_transform(T)
    b.visual.face_colors = rgba
    return b


def module_mesh(t, front, yaw, pitch, rgba):
    md = P.module_dims(t)
    fwd, left, up = node_axes(type("N", (), dict(yaw=yaw, pitch=pitch))())
    axes = np.vstack([fwd, left, up])
    parts = []
    body_c = front - fwd * (md["lens"] + md["body"] / 2)
    parts.append(oriented_box([md["body"], md["face"], md["face"]], body_c, axes, np.array([40, 40, 40, 255], np.uint8)))
    cyl = trimesh.creation.cylinder(radius=md["lens_d"] / 2, height=max(md["lens"], 0.002), sections=24)
    R = np.eye(4)
    R[:3, :3] = np.column_stack([left, up, fwd])             # cylinder z axis -> optical axis
    R[:3, 3] = front - fwd * md["lens"] / 2
    cyl.apply_transform(R)
    cyl.visual.face_colors = rgba
    parts.append(cyl)
    return parts


def frustum(n, length=FRUSTUM_M):
    fwd, left, up = node_axes(n)
    th, tv = math.tan(math.radians(min(n.tier.hfov, 170) / 2)), math.tan(math.radians(min(n.tier.vfov, 170) / 2))
    o = n.pos
    c = [o + length * (fwd + sx * th * left + sy * tv * up) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    v = np.vstack([o] + c)
    f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])
    m = trimesh.Trimesh(v, np.vstack([f, f[:, ::-1]]), process=False)
    m.visual.face_colors = color(n.tier, 70)
    return m


def scene_for(car, pods):
    sc = trimesh.Scene()
    body = car.mesh.copy()
    fc = np.tile(np.array([170, 170, 175, 255], np.uint8), (len(body.faces), 1))
    fc[car.face_mat == P.WINDOW_GLASS] = [120, 170, 220, 90]
    body.visual.face_colors = fc
    sc.add_geometry(body, geom_name="car")
    lid = trimesh.creation.cylinder(radius=0.04, height=0.06)
    lid.apply_translation(LIDAR)
    lid.visual.face_colors = [30, 30, 30, 255]
    sc.add_geometry(lid, geom_name="LIDAR_TOP")
    for i, (x, y, z, yaw) in enumerate(RADARS):
        a = math.radians(yaw)
        axes = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
        sc.add_geometry(oriented_box([0.03, 0.12, 0.08], np.array([x, y, z]), axes, np.array([200, 200, 40, 255], np.uint8)),
                        geom_name=f"RADAR_{i}")
    for pod in pods:
        sc.add_geometry(oriented_box(pod.box_size, pod.box_centre, pod.box_axes, np.array([20, 20, 20, 110], np.uint8)),
                        geom_name=f"{pod.name}_housing")
        for mid, t, c, yaw, pitch in pod.modules:
            for k, m in enumerate(module_mesh(t, c, yaw, pitch, color(t))):
                sc.add_geometry(m, geom_name=f"{mid}_part{k}")
        for n in pod.nodes:
            sc.add_geometry(frustum(n), geom_name=f"{n.name}_fov")
    return sc


def drawing(name, car, pods, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Wedge
    pts = car.surf[np.random.default_rng(0).choice(len(car.surf), 60000, replace=False)]
    fig, ax = plt.subplots(1, 3, figsize=(17, 6), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.8]))
    ax[0].scatter(-pts[:, 1], pts[:, 0], s=0.05, c="0.75")
    ax[1].scatter(pts[:, 0], pts[:, 2], s=0.05, c="0.75")
    ax[2].scatter(-pts[:, 1], pts[:, 2], s=0.05, c="0.75")
    for pod in pods:
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * pod.box_size / 2
        cw = pod.box_centre + corners @ pod.box_axes
        from scipy.spatial import ConvexHull
        for a, (i, j, sgn) in zip(ax, ((1, 0, -1), (0, 2, 1), (1, 2, -1))):
            xy = np.column_stack([sgn * cw[:, i] if i == 1 else cw[:, i], cw[:, j]])
            h = ConvexHull(xy)
            a.add_patch(Polygon(xy[h.vertices], fc="k", ec="k", alpha=0.6, zorder=5))
        ax[0].annotate(f"{pod.name}\n({pod.box_centre[0] * 1000:.0f}, {pod.box_centre[1] * 1000:.0f}, {pod.box_centre[2] * 1000:.0f}) mm\n"
                       f"{pod.box_size[1] * 1000:.0f} x {pod.box_size[2] * 1000:.0f} x {pod.box_size[0] * 1000:.0f} mm",
                       (-pod.box_centre[1], pod.box_centre[0]), fontsize=6, zorder=6,
                       xytext=(8 if pod.box_centre[1] <= 0 else -8, 4), textcoords="offset points",
                       ha="left" if pod.box_centre[1] <= 0 else "right")
        for n in pod.nodes:
            c = color(n.tier) / 255
            # top view: x up, y to the left (plotted as -y on the horizontal axis); angles measured from +y_plot axis
            th = 90 + n.yaw
            ax[0].add_patch(Wedge((-n.pos[1], n.pos[0]), 6.0, th - n.tier.hfov / 2 + 0, th + n.tier.hfov / 2, fc=(*c[:3], 0.08),
                                  ec=(*c[:3], 0.6), lw=0.5))
    for a, t, xl, yl in ((ax[0], "Top view (forward up)", "y (m, left to the left)", "x (m)"),
                         (ax[1], "Side view (from the left)", "x (m)", "z (m)"), (ax[2], "Rear view", "y (m)", "z (m)")):
        a.set_aspect("equal")
        a.grid(alpha=0.3)
        a.set_title(t, fontsize=9)
        a.set_xlabel(xl)
        a.set_ylabel(yl)
    ax[0].set_xlim(-6.5, 6.5)
    ax[0].set_ylim(-5.5, 9.5)
    ax[1].set_xlim(-1.2, 4.0)
    ax[1].set_ylim(-0.1, 2.0)
    ax[2].set_xlim(-1.3, 1.3)
    ax[2].set_ylim(-0.1, 2.0)
    handles = [plt.Line2D([], [], color=np.array(v) / 255, lw=4, label=k) for k, v in TIER_RGBA.items()] + \
              [plt.Line2D([], [], color=np.array(CONV_RGBA) / 255, lw=4, label="nuScenes camera")]
    ax[0].legend(handles=handles, fontsize=7, loc="lower left")
    nn = sum(len(p.nodes) for p in pods)
    fig.suptitle(f"{name}: {len(pods)} pods, {nn} nodes (CARLA Prius, MEASURED mesh; pods and modules to scale; "
                 f"FOV wedges drawn to 6 m)", fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    car = P.Car()
    props = Q.all_proposals(car)
    os.makedirs(pp.MODELS, exist_ok=True)
    for name, pods in props.items():
        sc = scene_for(car, pods)
        out = os.path.join(pp.MODELS, f"{name}.glb")
        sc.export(out)
        rows = []
        for pod in pods:
            for mid, t, c, yaw, pitch in pod.modules:
                crops = [n for n in pod.nodes if n.module_id == mid]
                rows.append(dict(pod=pod.name, zone=pod.zone, zone_desc=P.ZONES[pod.zone]["desc"], behind_glass=pod.inside,
                                 pod_x_mm=pod.box_centre[0] * 1000, pod_y_mm=pod.box_centre[1] * 1000, pod_z_mm=pod.box_centre[2] * 1000,
                                 pod_w_mm=pod.box_size[1] * 1000, pod_h_mm=pod.box_size[2] * 1000, pod_d_mm=pod.box_size[0] * 1000,
                                 module=mid, part=t.module, lens_x_mm=c[0] * 1000, lens_y_mm=c[1] * 1000, lens_z_mm=c[2] * 1000,
                                 module_yaw_deg=yaw, module_pitch_deg=pitch, crops=len(crops), tier=t.key, mode=t.mode,
                                 crop_hfov_deg=t.hfov, crop_vfov_deg=t.vfov, px_per_deg=t.mean_px_per_deg,
                                 crop_yaws_deg=" ".join(f"{n.yaw:.1f}" for n in crops), node_fps=crops[0].fps))
        pd.DataFrame(rows).round(1).to_csv(pp.out(f"mounts_{name}.csv"), index=False)
        drawing(name, car, pods, os.path.join(pp.FIGURES, f"layout_{name}.png"))
        re = trimesh.load(out, force="scene")
        n_fov = sum(1 for g in re.geometry if g.endswith("_fov"))
        print(f"{name}: {out} ({os.path.getsize(out) / 1e6:.1f} MB), reload check: {n_fov} frusta for "
              f"{sum(len(p.nodes) for p in pods)} nodes")


if __name__ == "__main__":
    main()
