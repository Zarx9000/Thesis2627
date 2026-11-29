#!/usr/bin/env python3
"""
d3_sync_calibration.py -- Disadvantages: time sync, calibration and cross-node association.

Object-level fusion puts detections of different nodes into one vehicle frame. Two error sources
grow with the number of nodes:

    time offset dt between nodes:      position error = v_rel * dt
    extrinsic angle error dtheta:      lateral error  = Z * dtheta   (radians)

Two detections are the same object only if they fall inside an association gate. If the fusion
error approaches half the spacing between neighbouring objects (a pedestrian next to another:
about 0.5 m), association becomes ambiguous.

Also counted: calibration parameters (6 per sensor) and overlapping neighbour pairs that must
agree with each other.

    python M03_offline_analysis/analytic/d3_sync_calibration.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402
from h4_degradation import coverage_matrix                    # noqa: E402

GATE_M = 0.5              # ASSUMED: half the spacing of two pedestrians walking side by side (about 1 m apart)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)

    print("Position error from a time offset between two nodes (m):")
    dts = [0.01, 1, 5, 16.7, 33.3]
    speeds = [5, 30, 50, 100, 130, 260]                       # km/h relative speed (5 = pedestrian, 260 = oncoming at 130)
    t = pd.DataFrame({f"{dt:g} ms": [v / 3.6 * dt / 1000 for v in speeds] for dt in dts}, index=[f"{v} km/h" for v in speeds])
    print(t.round(3).to_string())
    print(f"  largest offset that keeps the error under the {GATE_M} m gate (ASSUMED): "
          + ", ".join(f"{v} km/h: {GATE_M / (v / 3.6) * 1000:.0f} ms" for v in (30, 50, 130, 260)))
    print(f"  free-running 30 Hz nodes are up to 33.3 ms apart; hardware-timestamped sync (IEEE 1588 class) is far below 1 ms")

    print("\nLateral error from an extrinsic yaw error (m):")
    ths = [0.05, 0.1, 0.2, 0.5, 1.0]
    zs = [10, 20, 30, 50, 100]
    c = pd.DataFrame({f"{th:g} deg": [z * math.radians(th) for z in zs] for th in ths}, index=[f"{z} m" for z in zs])
    print(c.round(3).to_string())
    print(f"  yaw accuracy needed for a {GATE_M} m gate: " + ", ".join(f"{z} m: {math.degrees(GATE_M / z):.2f} deg" for z in zs))
    print(f"  one pixel of a 30 deg / 256 px node is {30 / 256:.3f} deg, of an 11.6 deg node {11.6 / 256:.3f} deg, "
          f"of the 1600 px camera {64.6 / 1600:.3f} deg")

    rows = []
    for name in cm.config_names(cfg):
        S = cm.expand(cfg, name)
        M = coverage_matrix(S)
        pairs = sum(1 for i in range(len(S)) for j in range(i + 1, len(S)) if (M[i] & M[j]).any())
        rows.append(dict(config=name, sensors=len(S), extrinsic_parameters=6 * len(S), overlapping_pairs=pairs,
                         firmware_images=len({s.type for s in S if s.node}), node_count=sum(s.node for s in S)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cm.out_dir("analytic"), "d3_sync_calibration.csv"), index=False)
    print("\nCalibration and fleet burden per configuration:")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    dt = np.geomspace(0.01, 40, 100)
    for v, col in ((30, "tab:green"), (50, "tab:orange"), (130, "tab:red"), (260, "k")):
        ax[0].plot(dt, v / 3.6 * dt / 1000, color=col, label=f"relative speed {v} km/h")
    ax[0].axhline(GATE_M, color="gray", ls="--", label=f"association gate {GATE_M} m (ASSUMED)")
    ax[0].axvline(33.3, color="gray", ls=":", lw=1)
    ax[0].text(20, 0.0015, "free-running\n30 Hz", fontsize=7)
    ax[0].set(xscale="log", yscale="log", xlabel="time offset between nodes (ms)", ylabel="position error (m)",
              title="Sync error -> fusion error")
    z = np.linspace(5, 100, 50)
    for th, col in ((0.1, "tab:green"), (0.2, "tab:orange"), (0.5, "tab:red"), (1.0, "k")):
        ax[1].plot(z, z * math.radians(th), color=col, label=f"yaw error {th} deg")
    ax[1].axhline(GATE_M, color="gray", ls="--")
    ax[1].set(xlabel="distance (m)", ylabel="lateral error (m)", title="Extrinsic calibration error -> fusion error")
    for a in ax:
        a.legend(fontsize=7)
        a.grid(alpha=0.3, which="both")
    print("Saved", cm.savefig(fig, "d3_sync_calibration.png"))


if __name__ == "__main__":
    main()
