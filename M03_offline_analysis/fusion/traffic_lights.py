#!/usr/bin/env python3
"""
traffic_lights.py -- Can each camera option see a traffic light well enough? (ANALYTIC, no labels in nuScenes mini)

nuScenes mini ships no traffic-light labels and no vector map (only raster maps, MEASURED), so this is geometry:
for a signal head of width tl_head_width_m, tl_height_above_cam_m above the camera (both ASSUMED), straight
ahead at distance d:
    pixels on the housing = width / d (rad) x pixels per radian of the option
    in view vertically    = elevation atan(height / d) inside the option's vertical field above the horizon
Usable window = distances where both hold with at least tl_min_px pixels (ASSUMED). Compared with the stopping
distance at 50 km/h (common.stopping_distance, ASSUMED latency and deceleration): the light must be read
before that.

Options: the nuScenes camera at sensor resolution (central crop, B0), the 1280 px detector input, the single
256 px node per camera (n1), the 11.6 deg node (t116, 256 px strip from 2.6 deg above to 7.7 deg below the
horizon, tile_rects of the emulation) and two dedicated traffic-light node designs (256x256, 20 deg or 12 deg FOV, pitched up, ASSUMED designs).
lateral_halfwidth_at_stop_m: how far sideways a light may hang at the stopping distance and still be in view.

    python M03_offline_analysis/fusion/traffic_lights.py  -> results/fusion/traffic_lights.csv
"""

import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as cm                                           # noqa: E402

F_SENSOR = cm.focal_px(1600, 64.6)                            # px per rad, nuScenes camera
# name: (px per rad, top of vertical view above the horizon [deg], horizontal FOV [deg], label)
OPTIONS = {
    "central crop (B0, 1600 px sensor)": (F_SENSOR, math.degrees(math.atan(450 / F_SENSOR)), 64.6, "camera link carries the image"),
    "central detector input (1280 px)": (cm.focal_px(1280, 64.6), math.degrees(math.atan(360 / cm.focal_px(1280, 64.6))), 64.6, ""),
    "node n1 (256 px, 64.6 deg)": (cm.focal_px(256, 64.6), math.degrees(math.atan(72 / cm.focal_px(256, 64.6))), 64.6, ""),
    "node t116 (256 px tile, 11.6 deg)": (F_SENSOR, math.degrees(64 / F_SENSOR), 11.6, "strip ends 64 px above the horizon"),
    "TL node 256 px, 20 deg, pitched up 7 deg": (cm.focal_px(256, 20), 7 + 10, 20.0, "ASSUMED design"),
    "TL node 256 px, 12 deg, pitched up 6 deg": (cm.focal_px(256, 12), 6 + 6, 12.0, "ASSUMED design"),
}


def main():
    w, h, need = cm.C("tl_head_width_m"), cm.C("tl_height_above_cam_m"), cm.C("tl_min_px")
    stop50 = cm.stopping_distance(50 / 3.6)
    d = np.arange(5, 151, 1.0)
    rows = []
    for name, (f, top, hfov, note) in OPTIONS.items():
        px = w / d * f
        visible = np.degrees(np.arctan(h / d)) <= top
        ok = visible & (px >= need)
        rows.append(dict(option=name, px_at_25m=w / 25 * f, px_at_50m=w / 50 * f,
                         nearest_visible_m=float(h / math.tan(math.radians(top))),
                         usable_from_m=float(d[ok].min()) if ok.any() else np.nan,
                         usable_to_m=float(d[ok].max()) if ok.any() else np.nan,
                         lateral_halfwidth_at_stop_m=stop50 * math.tan(math.radians(hfov / 2)),
                         covers_stop_50kmh=bool(ok.any() and d[ok].max() >= stop50 and d[ok].min() <= stop50), note=note))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cm.out_dir("fusion"), "traffic_lights.csv"), index=False, float_format="%.2f")
    print(f"signal head {cm.tag('tl_head_width_m')}, {cm.tag('tl_height_above_cam_m')} above the camera, needs "
          f"{cm.tag('tl_min_px')}; stopping distance at 50 km/h {stop50:.1f} m (derived, ASSUMED latency/deceleration)")
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
