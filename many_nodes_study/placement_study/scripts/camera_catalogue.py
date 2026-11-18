#!/usr/bin/env python3
"""
camera_catalogue.py -- From the SOURCED module catalogue to node operating modes.

A node runs a detector on an input of at most 256x256 px. From one automotive module there are
several ways to fill that input (all DERIVED from SOURCED focal length, pixel pitch and FOV):

    full      whole image downscaled to 256 px wide (input 256 x 256*V/H; mean px/deg = 256 / HFOV)
    square    centre square of full sensor height, downscaled to 256x256
    bin2      2x2 binning, then a 256x256 centre crop
    native    256x256 crop at full sensor resolution ("digital tele")

Centre focal length in px: f_px = EFL / pixel pitch. Angle covered by a w-px crop centred on the axis
of a rectilinear lens: 2 atan(w / (2 f_px)). Centre px/deg = f_px * pi / 180. For the 'full' mode the
SOURCED HFOV is used directly. Every wide module states a larger HFOV than the rectilinear value from
EFL and image width (e.g. 59.8 vs 52.6 deg): barrel distortion, so px/deg falls towards the image edge.
px_per_deg is the centre value; edge_compression = stated / rectilinear HFOV records the deviation.
Fisheye lenses are flagged; the crop formulas then hold only near the centre.

Pedestrian range at 50 % / 90 % of plateau recall: d = H_ped * f_net / h, with the MEASURED node recall
curve (YOLO11n int8 at 256 px, ../results/calibration/detect_model_nuscenes.json). Inference time per
256x256 input: node_infer_ms_256 (SOURCED) + node_pre_post_ms (ASSUMED); frame rate if a mode needs k
crops to cover the whole lens: 1000 / (k * t).

Outputs: results/catalogue_modes.csv.
    python many_nodes_study/placement_study/scripts/camera_catalogue.py
"""
import math
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_paths as pp                                         # noqa: E402
import common as cm                                           # noqa: E402

NET = 256


def load():
    with open(os.path.join(pp.CONFIGS, "camera_catalogue.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def modes(name, m, sensor):
    lens = m["lens"]
    W, H = m["output_px"]
    pitch_mm = sensor["pixel_um"] / 1000.0
    f_px = lens["efl_mm"] / pitch_mm
    flag = "fisheye" if lens.get("projection") == "fisheye" or lens["hfov_deg"] >= 170 else (
        "distortion stated" if "distortion" in lens else "")
    rows = []

    def add(mode, h_angle, v_angle, f_net, w_in, h_in, label):
        rows.append(dict(module=name, mode=mode, net_w=w_in, net_h=h_in, hfov_deg=h_angle, vfov_deg=v_angle,
                         px_per_deg=f_net * math.pi / 180, f_net_px=f_net, angle_label=label, flag=flag,
                         crops_for_full_hfov=math.ceil(lens["hfov_deg"] / h_angle - 1e-9)))

    # full: SOURCED angles, mean px/deg; network focal length from the rectilinear relation at the centre
    hf = lens["hfov_deg"]
    vf = lens.get("vfov_deg", float("nan"))
    f_full = f_px * NET / W
    add("full", hf, vf, f_full, NET, round(NET * H / W), "SOURCED")
    a_sq = math.degrees(2 * math.atan(H / (2 * f_px)))
    add("square", a_sq, a_sq, f_px * NET / H, NET, NET, "DERIVED")
    a_b2 = math.degrees(2 * math.atan(NET / f_px))                # 256 px after 2x binning = 512 sensor px
    add("bin2", a_b2, a_b2, f_px / 2, NET, NET, "DERIVED")
    a_n = math.degrees(2 * math.atan(NET / (2 * f_px)))
    add("native", a_n, a_n, f_px, NET, NET, "DERIVED")
    return f_px, rows


def main():
    cat = load()
    ped = cm.detect_model("person")
    veh = cm.detect_model("vehicle")
    H = cm.C("ped_height_m")
    t_inf = cm.C("node_infer_ms_256") + cm.C("node_pre_post_ms")
    print(f"node recall curve (MEASURED, YOLO11n int8): pedestrian h50 {ped['h50']:.1f} px, h90 {ped['h90']:.1f} px; "
          f"vehicle h50 {veh['h50']:.1f}, h90 {veh['h90']:.1f}")
    print(f"time per 256 px inference {t_inf:.1f} ms = {cm.C('node_infer_ms_256')} SOURCED [2] + {cm.C('node_pre_post_ms')} ASSUMED")
    rows = []
    for name, m in cat["modules"].items():
        if m["grade"] != "automotive_module" or "efl_mm" not in m.get("lens", {}) or "output_px" not in m:
            continue
        f_px, r = modes(name, m, cat["sensors"][m["sensor"]])
        # check: stated HFOV vs rectilinear HFOV from EFL and output width
        hf_rect = math.degrees(2 * math.atan(m["output_px"][0] / (2 * f_px)))
        print(f"\n{name}: f = {m['lens']['efl_mm']} mm / {cat['sensors'][m['sensor']]['pixel_um']} um = {f_px:.0f} px (DERIVED); "
              f"HFOV stated {m['lens']['hfov_deg']} deg vs rectilinear from EFL {hf_rect:.1f} deg")
        for x in r:
            x["hfov_rectilinear_from_efl_deg"] = hf_rect
            x["edge_compression"] = m["lens"]["hfov_deg"] / hf_rect      # > 1: barrel distortion, edges get fewer px/deg
        rows += r
    df = pd.DataFrame(rows)
    df["ped_range_h50_m"] = H * df.f_net_px / ped["h50"]
    df["ped_range_h90_m"] = H * df.f_net_px / ped["h90"]
    df["full_body_from_m"] = H / (2 * (df.vfov_deg.apply(lambda v: math.tan(math.radians(v) / 2))))
    df["fps_if_all_crops"] = 1000 / (df.crops_for_full_hfov * t_inf)
    pd.set_option("display.width", 250)
    cols = ["module", "mode", "net_w", "net_h", "hfov_deg", "vfov_deg", "px_per_deg", "ped_range_h50_m", "ped_range_h90_m",
            "full_body_from_m", "crops_for_full_hfov", "fps_if_all_crops", "flag"]
    print("\n" + df[cols].round(1).to_string(index=False))
    df.round(3).to_csv(pp.out("catalogue_modes.csv"), index=False)
    print("\nRequirement reminder (parent study, DERIVED): pedestrian at the 24.4 m stopping distance (50 km/h, ASSUMED) "
          "needs 8.5 / 14.4 px/deg for 50 / 90 % of plateau recall.")


if __name__ == "__main__":
    main()
