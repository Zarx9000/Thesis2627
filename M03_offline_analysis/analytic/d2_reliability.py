#!/usr/bin/env python3
"""
d2_reliability.py -- Disadvantage: component count and failure rate (FIT per node times N).

1 FIT = 1 failure per 1e9 device hours. With independent random failures:

    lambda_system = sum of the sensor FIT rates          (any failure = a repair, "series" view)
    expected failures in a period T = lambda_system * T

More nodes always means more repairs. Whether it means less SAFETY depends on redundancy: a
failure only matters for perception if it opens a blind sector. That is taken from the
k-failure Monte Carlo of h4_degradation.py:

    P(blind sector within T) = sum over k of Poisson(k; lambda * T) * P(blind sector | k failures)

assuming failed sensors are only replaced at the end of the period T (no repair in between).
All FIT rates are ASSUMED placeholders (constants.yaml). The ISO 26262 PMHF targets are SOURCED [11]
and are shown only for scale: PMHF counts dangerous undetected failures, not all failures.

    python M03_offline_analysis/analytic/d2_reliability.py
"""
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402
from h4_degradation import failure_sweep                      # noqa: E402

HOURS_PER_YEAR = 400      # ASSUMED: about 1 h of driving per day
LIFE_HOURS = 8000         # ASSUMED: vehicle operating life


def main():
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    rows = []
    for name in cm.config_names(cfg):
        S = cm.expand(cfg, name)
        for which in ("low", "value", "high"):
            fit = sum({"camera": cm.C("fit_node" if s.node else "fit_camera", which), "lidar": cm.C("fit_lidar", which),
                       "radar": cm.C("fit_radar", which)}[s.kind] for s in S)
            lam = fit * 1e-9
            cams = [s for s in S if s.kind == "camera"]
            lam_cam = sum(cm.C("fit_node" if s.node else "fit_camera", which) for s in cams) * 1e-9
            pk = {r["k"]: r["p_blind_sector"] for r in failure_sweep(cams, kmax=6, trials=1500)}
            mu = lam_cam * HOURS_PER_YEAR
            p_blind = sum(math.exp(-mu) * mu ** k / math.factorial(k) * pk.get(k, 1.0) for k in range(0, 7))
            rows.append(dict(config=name, fit_case=which, n=len(S), system_fit=fit, mtbf_hours=1 / lam,
                             failures_per_1000_cars_per_year=lam * HOURS_PER_YEAR * 1000,
                             expected_failures_per_life=lam * LIFE_HOURS,
                             p_camera_blind_sector_per_year=p_blind))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cm.out_dir("analytic"), "d2_reliability.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: f"{x:.3g}")
    print(f"FIT per unit: node {cm.tag('fit_node')}, camera {cm.tag('fit_camera')}, LiDAR {cm.tag('fit_lidar')}, "
          f"radar {cm.tag('fit_radar')}; {HOURS_PER_YEAR} h/year and {LIFE_HOURS} h life (ASSUMED)")
    print(df[df.fit_case == "value"].drop(columns="fit_case").to_string(index=False))
    print(f"\nFor scale: PMHF targets {cm.tag('pmhf_asil_b_fit')} (ASIL B) and {cm.tag('pmhf_asil_d_fit')} (ASIL D).")
    a = df[(df.config == "nodes_24") & (df.fit_case == "value")].iloc[0]
    b = df[(df.config == "cameras_only_6") & (df.fit_case == "value")].iloc[0]
    print(f"Key numbers (ASSUMED FIT): nodes_24 has {a.system_fit / b.system_fit:.1f}x the repair rate of 6 cameras, but "
          f"{b.p_camera_blind_sector_per_year / max(a.p_camera_blind_sector_per_year, 1e-30):.0f}x lower probability of a "
          f"camera blind sector per year ({a.p_camera_blind_sector_per_year:.2e} vs {b.p_camera_blind_sector_per_year:.2e}).")
    print("The ratio does not depend much on the FIT value itself, because both scale with it; it depends on the "
          "independence assumption. Common causes (shared bus, shared supply, dirt, firmware bug) are not in this number.")


if __name__ == "__main__":
    main()
