#!/usr/bin/env python3
"""
literature_rigs.py -- Published multi-camera rigs as precedents for the node layouts.

Reads configs/literature_rigs.yaml (SOURCED values only) and derives, per camera:
    HFOV  = 2 atan(W / (2 fx))                   when the source gives intrinsics (DERIVED)
    yaw, pitch of the optical axis                from the extrinsic quaternion (DERIVED)
    px/deg = W / HFOV                             mean horizontal pixel density (DERIVED; exact at the
                                                  image centre for a pinhole only to first order)
and per rig the horizontal pixel density around the car (max over the cameras that see an azimuth),
plus the number of 256 px nodes that would carry the same horizontal pixels (sum of W / 256).

Outputs: results/layout/literature_rigs.csv, results/layout/literature_profiles.csv,
figures/layout_literature_pxdeg.png.

    python many_nodes_study/layout/literature_rigs.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

RIGS = os.path.join(cm.ROOT, "configs", "literature_rigs.yaml")
NODE_PX = 256


def quat_axis(q):
    """Optical axis (camera +z) in the vehicle frame from (qw, qx, qy, qz)."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ np.array([0.0, 0.0, 1.0])


def cameras(rig):
    rows = []
    for c in rig.get("cameras", []):
        r = dict(name=c["name"], mount=c.get("mount", ""))
        if "res" in c:
            r["width_px"], r["height_px"] = c["res"]
        if "fx" in c:
            r["hfov_deg"] = math.degrees(2 * math.atan(c["res"][0] / (2 * c["fx"])))
            r["hfov_label"] = "DERIVED"
        elif "hfov" in c:
            r["hfov_deg"] = float(c["hfov"])
            r["hfov_label"] = "SOURCED"
        if "q" in c:
            a = quat_axis(c["q"])
            r["yaw_deg"] = math.degrees(math.atan2(a[1], a[0]))
            r["pitch_deg"] = math.degrees(math.asin(np.clip(a[2], -1, 1)))
            r["pose_label"] = "DERIVED"
        elif "yaw" in c:
            r["yaw_deg"], r["pitch_deg"], r["pose_label"] = float(c["yaw"]), 0.0, "SOURCED"
        if "pos" in c:
            r["x_m"], r["y_m"], r["z_m"] = c["pos"]
        if "max_range_m" in c:
            r["max_range_m"] = c["max_range_m"]
        if "width_px" in r and "hfov_deg" in r:
            r["px_per_deg"] = r["width_px"] / r["hfov_deg"]
            r["node256_px_per_deg"] = NODE_PX / r["hfov_deg"]
        rows.append(r)
    return pd.DataFrame(rows)


def profile(df, step=1.0):
    """Max px/deg over the cameras that see each azimuth (yaw needed)."""
    az = np.arange(-180, 180, step)
    best = np.zeros_like(az)
    count = np.zeros_like(az)
    for _, r in df.dropna(subset=["yaw_deg", "hfov_deg", "px_per_deg"]).iterrows():
        d = (az - r.yaw_deg + 180) % 360 - 180
        inside = np.abs(d) <= r.hfov_deg / 2
        best = np.where(inside, np.maximum(best, r.px_per_deg), best)
        count += inside
    return az, best, count


def main():
    with open(RIGS, encoding="utf-8") as f:
        lit = yaml.safe_load(f)
    allcams, prof = [], []
    pd.set_option("display.width", 220)
    for name, rig in lit["rigs"].items():
        df = cameras(rig)
        print(f"\n=== {name} [{', '.join(rig['ref'])}]: {rig.get('note', '')}")
        if df.empty:
            continue
        print(df.drop(columns=[c for c in ("mount",) if c in df]).round(2).to_string(index=False))
        if "width_px" in df:
            print(f"  horizontal pixels {df.width_px.sum():.0f} = {df.width_px.sum() / NODE_PX:.1f} nodes of {NODE_PX} px (DERIVED)")
        df.insert(0, "rig", name)
        allcams.append(df)
        if {"yaw_deg", "px_per_deg"} <= set(df.columns):
            az, best, count = profile(df)
            prof.append(pd.DataFrame(dict(rig=name, azimuth_deg=az, px_per_deg=best, n_cameras=count)))
            print(f"  azimuth coverage: {np.mean(count > 0) * 100:.0f} % of 360 deg, 2+ cameras {np.mean(count > 1) * 100:.0f} %, "
                  f"px/deg forward {best[az == 0][0]:.1f}, left {best[az == 90][0]:.1f}, rear {best[az == -180][0]:.1f}")
            if {"x_m", "y_m"} <= set(df.columns):
                xy = df[["x_m", "y_m"]].to_numpy()
                spread = max(np.hypot(*(a - b)) for a in xy for b in xy)
                print(f"  largest distance between camera centres: {spread:.2f} m (DERIVED)")
    out = cm.out_dir("layout")
    cams = pd.concat(allcams, ignore_index=True)
    cams.round(4).to_csv(os.path.join(out, "literature_rigs.csv"), index=False)
    pro = pd.concat(prof, ignore_index=True)
    pro.to_csv(os.path.join(out, "literature_profiles.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")                           # forward up, left = counter-clockwise (ego frame)
    for rig, g in pro.groupby("rig"):
        ax.plot(np.radians(g.azimuth_deg), g.px_per_deg, label=rig)
    ax.set_title("Published rigs: horizontal px/deg around the car (DERIVED)\nforward up, left to the left", fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.1, -0.12), fontsize=8)
    print("\nfigure:", cm.savefig(fig, "layout_literature_pxdeg.png"))


if __name__ == "__main__":
    main()
