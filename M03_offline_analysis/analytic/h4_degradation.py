#!/usr/bin/env python3
"""
h4_degradation.py -- Hypothesis 4: graceful degradation after k sensor failures.

Far-field model: a sensor covers the azimuths within +-HFOV/2 of its yaw (its position on the
car is ignored; the simulator in sim/ adds position, range and occluders). For every
configuration and k = 0..6 random failures (Monte Carlo) the script reports

    covered fraction of the 360 deg surround (by at least one working sensor)
    P(blind sector): probability that some azimuth is seen by no sensor
    largest blind sector (deg)

Two views: cameras only, and all modalities (in the nuScenes rig the LiDAR covers 360 deg, so a
camera failure does not create a geometric blind sector, it removes classification there).

Also a common-cause case for the nodes: one 10BASE-T1S segment (8 nodes) fails. Wiring the
segment as one contiguous sector is compared with interleaving the segments around the car.

    python M03_offline_analysis/analytic/h4_degradation.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

AZ = np.arange(-180, 180, 0.5)                                # azimuth samples (deg)


def coverage_matrix(sensors):
    """bool [n_sensors, n_azimuths]: does sensor i see azimuth j (far field)?"""
    M = np.zeros((len(sensors), len(AZ)), bool)
    for i, s in enumerate(sensors):
        d = (AZ - s.yaw + 180) % 360 - 180
        M[i] = np.abs(d) <= s.hfov / 2
    return M


def blind_stats(M, alive):
    cov = M[alive].any(axis=0) if alive.any() else np.zeros(M.shape[1], bool)
    if cov.all():
        return 1.0, 0.0
    b = ~cov
    # longest circular run of blind azimuths
    bb = np.concatenate([b, b])
    run = best = 0
    for x in bb:
        run = run + 1 if x else 0
        best = max(best, run)
    return cov.mean(), min(best, len(b)) * 0.5


def failure_sweep(sensors, kmax=6, trials=4000, seed=0):
    rng = np.random.default_rng(seed)
    M = coverage_matrix(sensors)
    n, rows = len(sensors), []
    for k in range(0, min(kmax, n) + 1):
        cov, blind, worst = [], [], []
        for _ in range(trials if k else 1):
            alive = np.ones(n, bool)
            alive[rng.choice(n, k, replace=False)] = False
            c, w = blind_stats(M, alive)
            cov.append(c)
            blind.append(c < 1.0)
            worst.append(w)
        rows.append(dict(k=k, covered_frac=float(np.mean(cov)), p_blind_sector=float(np.mean(blind)),
                         mean_largest_blind_deg=float(np.mean(worst)), max_largest_blind_deg=float(np.max(worst))))
    return rows


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    rows = []
    for name in cm.config_names(cfg):
        S = cm.expand(cfg, name)
        for view, sel in (("cameras only", [s for s in S if s.kind == "camera"]), ("all sensors", S)):
            M = coverage_matrix(sel)
            mult = M.sum(axis=0)
            for r in failure_sweep(sel):
                rows.append(dict(config=name, view=view, n=len(sel), min_multiplicity=int(mult.min()),
                                 mean_multiplicity=float(mult.mean()), **r))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(os.path.join(cm.out_dir("analytic"), "h4_degradation.csv"), index=False)
    pd.set_option("display.width", 250)
    cam = df[df.view == "cameras only"]
    print("Cameras only: P(some azimuth unseen) after k random failures")
    print(cam.pivot(index="config", columns="k", values="p_blind_sector").round(3).to_string())
    print("\nCameras only: mean largest blind sector (deg) after k random failures")
    print(cam.pivot(index="config", columns="k", values="mean_largest_blind_deg").round(1).to_string())
    print("\nAll sensors (LiDAR and radar included): P(some azimuth unseen by every sensor)")
    print(df[df.view == "all sensors"].pivot(index="config", columns="k", values="p_blind_sector").round(3).to_string())
    print("\nCoverage multiplicity (cameras only):")
    print(cam[cam.k == 0][["config", "n", "min_multiplicity", "mean_multiplicity"]].round(2).to_string(index=False))

    # common cause: one bus segment of 8 nodes fails
    print("\nCommon cause, nodes_24: one 10BASE-T1S segment (8 of 24 nodes) fails")
    S = [s for s in cm.expand(cfg, "nodes_24") if s.node]
    M = coverage_matrix(S)
    for wiring, groups in (("contiguous sectors (nodes 0-7, 8-15, 16-23)", [list(range(g * 8, g * 8 + 8)) for g in range(3)]),
                           ("interleaved (every third node on the same segment)", [list(range(g, 24, 3)) for g in range(3)])):
        worst = 0.0
        for g in groups:
            alive = np.ones(len(S), bool)
            alive[g] = False
            worst = max(worst, blind_stats(M, alive)[1])
        print(f"  {wiring}: largest blind sector {worst:.0f} deg")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, col in (("cameras_only_6", "k"), ("nodes_12", "tab:red"), ("nodes_24", "tab:orange"), ("nodes_48", "tab:blue"),
                      ("hybrid", "tab:green")):
        d = cam[cam.config == name]
        ax[0].plot(d.k, d.p_blind_sector, "o-", color=col, label=f"{name} (n = {d.n.iloc[0]})")
        ax[1].plot(d.k, d.mean_largest_blind_deg, "o-", color=col, label=name)
    ax[0].set(xlabel="failed cameras k (random)", ylabel="P(some direction unseen by any camera)",
              title="Loss of 360 deg camera coverage after k failures")
    ax[1].set(xlabel="failed cameras k (random)", ylabel="mean largest blind sector (deg)", title="Size of the blind sector")
    ax[0].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    print("Saved", cm.savefig(fig, "h4_degradation.png"))


if __name__ == "__main__":
    main()
