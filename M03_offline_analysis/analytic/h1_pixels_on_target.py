#!/usr/bin/env python3
"""
h1_pixels_on_target.py -- Hypothesis 1: angular resolution by tiling.

Does a set of narrow-FOV low-resolution nodes put as many pixels on a distant target as one
wide high-resolution camera?

    pixels on target = object size * f / Z,   f = (W / 2) / tan(HFOV / 2)   [pinhole model]

so what matters is f, i.e. pixels per degree, not the pixel count of one sensor. A 256 px node
with an 11.6 deg lens has the same f as the 1600 px nuScenes camera with its 64.6 deg lens.
The price: 360 / 11.6 = 32 nodes for one ring, and each node sees only an 11.6 deg tall strip.

Ranges use two MEASURED recall curves: YOLO11n int8 on 256 px tiles for the nodes and YOLO11n
float32 at 1280 px for the conventional camera (h50 / h90 = pixels at 50 / 90 % of the plateau).

    python M03_offline_analysis/analytic/h1_pixels_on_target.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    ped, car = cm.C("ped_height_m"), cm.C("car_height_m")
    M = {(g, n): cm.detect_model(g, node=n) for g in ("person", "vehicle") for n in (True, False)}
    mp = M[("person", True)]
    for n, lab in ((True, "nodes, YOLO11n int8 at 256 px"), (False, "conventional, YOLO11n float32 at 1280 px")):
        print(f"recall curve ({lab}, MEASURED on {mp['source']}): person h50 {M[('person', n)]['h50']:.1f} px, "
              f"h90 {M[('person', n)]['h90']:.1f} px; vehicle h50 {M[('vehicle', n)]['h50']:.1f} px, h90 {M[('vehicle', n)]['h90']:.1f} px")

    rows = []
    for o in cm.optics(cfg):
        vfov = 2 * math.degrees(math.atan(o["h"] / 2 / o["f"]))
        mp, mv = M[("person", o["node"])], M[("vehicle", o["node"])]
        rows.append(dict(optic=o["label"], f_px=o["f"], px_per_deg=o["w"] / o["hfov"], vfov_deg=vfov,
                         ped_px_at_30m=ped * o["f"] / 30, ped_px_at_100m=ped * o["f"] / 100,
                         ped_range_h50_m=ped * o["f"] / mp["h50"], ped_range_h90_m=ped * o["f"] / mp["h90"],
                         car_range_h50_m=car * o["f"] / mv["h50"], car_range_h90_m=car * o["f"] / mv["h90"],
                         # nearest distance at which a standing pedestrian still fits the vertical FOV
                         ped_fits_from_m=ped / (2 * math.tan(math.radians(vfov) / 2)),
                         sensors_for_360_1x=math.ceil(360 / o["hfov"]), sensors_for_360_2x=math.ceil(720 / o["hfov"]),
                         mpx_per_s_for_360_2x=math.ceil(720 / o["hfov"]) * o["w"] * o["h"] *
                         (cm.C("node_fps") if o["node"] else cm.C("nusc_cam_fps")) / 1e6))
    df = pd.DataFrame(rows)
    df.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "h1_pixels_on_target.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.round(1).T.to_string(header=False))

    ref = cm.focal_px(1600, 64.6)
    hf = 2 * math.degrees(math.atan(128 / ref))
    print(f"\nKey numbers (derived from MEASURED nuScenes intrinsics):")
    print(f"  conventional camera: {1600 / 64.6:.1f} px/deg. A 256 px node matches it with a {hf:.1f} deg lens,")
    print(f"  so {math.ceil(360 / hf)} nodes for one 360 deg ring, {math.ceil(720 / hf)} with 2x overlap.")
    print(f"  pixels: 6 x 1600 x 900 = {6 * 1.44:.2f} Mpx (39 deg tall) vs {math.ceil(360 / hf)} x 256 x 256 = "
          f"{math.ceil(360 / hf) * 0.065536:.2f} Mpx ({hf:.1f} deg tall strip).")
    print("  Tiling does not create pixels: it spends them on a thin strip around the horizon.")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    z = np.geomspace(3, 300, 200)
    cols = {"conv_sensor": "k", "conv_det1280": "gray", "node_60": "tab:red", "node_30": "tab:orange",
            "node_20": "tab:green", "node_tele": "tab:blue"}
    for o in cm.optics(cfg):
        ax.plot(z, cm.px_on_target(ped, z, o["f"]), color=cols.get(o["key"]), ls="-" if o["node"] else "--",
                label=f"{o['label']}  ({o['w'] / o['hfov']:.1f} px/deg)")
    mp = M[("person", True)]
    ax.axhline(mp["h50"], color="tab:red", ls=":", lw=1)
    ax.axhline(mp["h90"], color="tab:red", ls=":", lw=1)
    ax.text(3.2, mp["h50"] * 1.05, f"50 % of plateau recall: {mp['h50']:.0f} px (MEASURED, YOLO11n int8, {mp['source']})", fontsize=7, color="tab:red")
    ax.text(3.2, mp["h90"] * 1.05, f"90 % of plateau recall: {mp['h90']:.0f} px", fontsize=7, color="tab:red")
    ax.set(xscale="log", yscale="log", xlabel="distance (m)", ylabel="pedestrian height in detector pixels",
           title="Pixels on a 1.75 m pedestrian vs distance", ylim=(2, 600))
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    print("Saved", cm.savefig(fig, "h1_pixels_on_target.png"))


if __name__ == "__main__":
    main()
