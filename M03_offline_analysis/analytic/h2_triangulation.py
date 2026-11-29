#!/usr/bin/env python3
"""
h2_triangulation.py -- Hypothesis 2: wide-baseline triangulation between nodes vs compact stereo.

Two cameras with parallel axes, baseline B, focal length f (pixels). Depth Z = f B / d, so a
disparity error sigma_d gives

    sigma_Z = Z^2 * sigma_d / (f * B)

A wider baseline helps linearly. But between two SEPARATE nodes the disparity error is not only
the matching error. Two more terms appear (all in pixels):

    relative yaw error dtheta between the nodes   ->  f * dtheta           (a bias, does not average out)
    time offset dt with lateral object speed v    ->  f * v * dt / Z

    sigma_d,total = sqrt(sigma_match^2 + (f dtheta)^2 + (f v dt / Z)^2)

The script also shows the monocular alternative: flat-ground depth from one camera at height h
has the same form with B replaced by h (sigma_Z = Z^2 sigma_v / (f h)). A low bumper node is
therefore a WORSE monocular ranger than a roof camera.

The closed form is checked with a Monte Carlo triangulation.

    python M03_offline_analysis/analytic/h2_triangulation.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402


def sigma_z(Z, f, B, s_match, dtheta_deg=0.0, dt_s=0.0, v_lat=0.0):
    s = np.sqrt(s_match ** 2 + (f * math.radians(dtheta_deg)) ** 2 + (f * v_lat * dt_s / Z) ** 2)
    return Z ** 2 * s / (f * B)


def monte_carlo(Z, f, B, s_match, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    d = f * B / Z + rng.normal(0, s_match, n)
    return float(np.std(f * B / d[d > 0.2 * f * B / Z]))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm.load(cm.args_config(__doc__).parse_args().config)
    s_m, dth, dt = cm.C("disparity_error_px"), cm.C("extrinsic_error_deg"), cm.C("sync_error_ms") / 1000
    f30, f10, f_conv = cm.focal_px(256, 30), cm.focal_px(256, 11.6), cm.focal_px(1280, 64.6)
    width = 2 * cm.C("body_half_width")
    v_lat = 1.4                                               # m/s, walking pedestrian crossing (ASSUMED)
    print(f"matching error {cm.tag('disparity_error_px')}, relative yaw error {cm.tag('extrinsic_error_deg')}, "
          f"sync error {cm.tag('sync_error_ms')}, lateral target speed 1.4 m/s (ASSUMED)")

    cases = [("compact stereo, one housing, B = 0.12 m, node 30 deg", f30, 0.12, 0.0, 0.0),
             ("two nodes across the bumper, B = %.2f m, node 30 deg, ideal calibration" % width, f30, width, 0.0, 0.0),
             ("same, with yaw error and sync error", f30, width, dth, dt),
             ("two 11.6 deg nodes, B = %.2f m, ideal calibration" % width, f10, width, 0.0, 0.0),
             ("same, with yaw error and sync error", f10, width, dth, dt),
             ("conventional stereo pair, 1280 px, B = 0.30 m, one housing", f_conv, 0.30, 0.0, 0.0)]
    rows = []
    for name, f, B, th, t in cases:
        r = dict(case=name, f_px=f, B_m=B)
        for Z in (10, 20, 30, 50, 100):
            r[f"sigma_Z_at_{Z}m"] = sigma_z(Z, f, B, s_m, th, t, v_lat)
        # nearest depth at which both parallel cameras see the target (common FOV)
        r["common_fov_from_m"] = B / (2 * f / 256) if f in (f30, f10) else B / (2 * f / 1280)
        rows.append(r)
    for name, f, h in (("monocular flat ground, node 30 deg at bumper height 0.6 m", f30, 0.6),
                       ("monocular flat ground, node 30 deg at roof height 1.5 m", f30, 1.5),
                       ("monocular flat ground, conventional 1280 px at 1.5 m", f_conv, 1.5)):
        r = dict(case=name, f_px=f, B_m=h)
        for Z in (10, 20, 30, 50, 100):
            r[f"sigma_Z_at_{Z}m"] = sigma_z(Z, f, h, s_m)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.round(2).to_csv(os.path.join(cm.out_dir("analytic"), "h2_triangulation.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(df.round(2).to_string(index=False))

    mc = monte_carlo(30, f30, width, s_m)
    print(f"\nCheck: closed form at 30 m, B = {width:.2f} m: {sigma_z(30, f30, width, s_m):.2f} m, Monte Carlo: {mc:.2f} m")
    print("Key numbers:")
    print(f"  yaw error that equals the {s_m:g} px matching error: {math.degrees(s_m / f30):.3f} deg (30 deg node), "
          f"{math.degrees(s_m / f10):.3f} deg (11.6 deg node)")
    print(f"  at {dth:g} deg relative yaw error the disparity bias is {f30 * math.radians(dth):.1f} px (30 deg node), "
          f"{f10 * math.radians(dth):.1f} px (11.6 deg node)")
    gain = width / 0.12
    loss = math.hypot(s_m, f30 * math.radians(dth)) / s_m
    print(f"  baseline gain {gain:.1f}x, loss from {dth:g} deg yaw error {loss:.1f}x: net {gain / loss:.1f}x better than compact stereo")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    Z = np.linspace(5, 100, 100)
    ax.plot(Z, sigma_z(Z, f30, 0.12, s_m), "tab:red", label="compact stereo node pair, B = 0.12 m")
    ax.plot(Z, sigma_z(Z, f30, width, s_m), "tab:green", label=f"two nodes, B = {width:.2f} m, ideal")
    ax.plot(Z, sigma_z(Z, f30, width, s_m, dth, dt, v_lat), "tab:green", ls="--",
            label=f"two nodes, B = {width:.2f} m, {dth:g} deg yaw + {dt * 1000:g} ms sync error")
    ax.plot(Z, sigma_z(Z, f30, width, s_m, 1.0, 0.033, v_lat), "tab:green", ls=":",
            label=f"two nodes, B = {width:.2f} m, 1 deg yaw + 33 ms sync error")
    ax.plot(Z, sigma_z(Z, f30, 0.6, s_m), "tab:orange", label="monocular flat ground, node at 0.6 m")
    ax.plot(Z, sigma_z(Z, f_conv, 1.5, s_m), "k", label="monocular flat ground, conventional 1280 px at 1.5 m")
    ax.plot(Z, 0.1 * Z, "gray", lw=0.8, ls="-.", label="10 % of range")
    ax.set(yscale="log", xlabel="distance Z (m)", ylabel="depth error sigma_Z (m)", ylim=(0.01, 200),
           title="Depth error: baseline, calibration and sync (30 deg nodes, 256 px)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    print("Saved", cm.savefig(fig, "h2_triangulation.png"))


if __name__ == "__main__":
    main()
