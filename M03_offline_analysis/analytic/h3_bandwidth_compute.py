#!/usr/bin/env python3
"""
h3_bandwidth_compute.py -- Hypothesis 3: removing the central bandwidth and compute bottleneck.

Bandwidth into the central unit = sum over sensors of bytes per frame * fps.
  conventional: raw RGB 1600x900x3 at 12 Hz per camera (MEASURED 294 MB/s for 6 cameras)
  node:         a few KB per frame at 30 Hz

Bus capacity: how many nodes fit on one 10BASE-T1S multidrop segment (10 Mbit/s shared [7],
8 nodes per segment [8]) and on a UART.

Compute: DNN operations are not removed, they are moved. GFLOPs per inference are scaled from
the MEASURED YOLO11n cost of the earlier sweep (2.276 GFLOPs at 640x224, i.e. per input pixel).

    python M03_offline_analysis/analytic/h3_bandwidth_compute.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

GFLOPS_PER_PX = 2.27589824 / (640 * 224)                      # MEASURED: det640 row of sweep_summary.csv


def bus_rate(s):
    """Bits per second one sensor puts on its link, including framing overhead."""
    if s.link == "t1s":
        return (s.bytes + cm.C("eth_overhead_bytes")) * 8 * s.fps
    return s.bytes * 8 * s.fps


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    rows = []
    for name in cm.config_names(cfg):
        S = cm.expand(cfg, name)
        cams = [s for s in S if s.kind == "camera"]
        nodes = [s for s in S if s.node]
        rate = sum(bus_rate(s) for s in S)
        gf_node = sum(GFLOPS_PER_PX * s.res[0] * s.res[1] * s.fps for s in nodes)
        gf_central = sum(GFLOPS_PER_PX * 1280 * 736 * s.fps for s in cams if not s.node)
        rows.append(dict(config=name, sensors=len(S), nodes=len(nodes), mbit_s_to_central=rate / 1e6,
                         t1s_segments=math.ceil(len(nodes) / cm.C("t1s_max_nodes")) if nodes else 0,
                         dnn_gflops_s_on_nodes=gf_node, dnn_gflops_s_central=gf_central,
                         mpx_s_into_dnn=sum(s.res[0] * s.res[1] * s.fps for s in cams) / 1e6))
    df = pd.DataFrame(rows)
    df.round(2).to_csv(os.path.join(cm.out_dir("analytic"), "h3_bandwidth_compute.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))

    ovh, fps = cm.C("eth_overhead_bytes"), cm.C("node_fps")
    b = cm.C("node_bytes_budget")
    per_node = (b + ovh) * 8 * fps
    print(f"\nKey numbers:")
    print(f"  one node: ({b:.0f} B + {ovh:.0f} B overhead) x 8 x {fps:.0f} Hz = {per_node / 1e3:.0f} kbit/s "
          f"[payload {cm.label('node_bytes_budget')}]; object list only ({cm.C('node_bytes_objects'):.0f} B MEASURED): "
          f"{(cm.C('node_bytes_objects') + ovh) * 8 * fps / 1e3:.1f} kbit/s")
    print(f"  one raw 1600x900 RGB camera at 12 Hz: {cm.C('nusc_cam_raw_bytes') * 8 * 12 / 1e6:.0f} Mbit/s; "
          f"ratio camera / node = {cm.C('nusc_cam_raw_bytes') * 8 * 12 / per_node:.0f}x")
    print(f"  10BASE-T1S segment with 8 nodes: load {8 * per_node / cm.C('t1s_bitrate') * 100:.0f} % of 10 Mbit/s; "
          f"largest payload that still fits 8 nodes at {fps:.0f} Hz: {cm.C('t1s_bitrate') / 8 / fps / 8 - ovh:.0f} B per frame")
    for baud in (115200, 1e6, 4e6):
        print(f"  UART at {baud / 1e3:.0f} kbaud (10 bits per byte): at most {baud / 10 / fps:.0f} B per frame at {fps:.0f} Hz")
    print(f"  DNN work is moved, not removed: one node at 256x256 = {GFLOPS_PER_PX * 256 * 256:.2f} GFLOPs per frame "
          f"(scaled from MEASURED), x {fps:.0f} Hz = {GFLOPS_PER_PX * 256 * 256 * fps:.0f} GFLOPs/s per node")
    print(f"  conventional central load MEASURED earlier: {cm.C('nusc_gpu_util') * 100:.0f} % of an RTX 3060 for 6 INT8 "
          f"YOLOX engines; node-side: {cm.tag('node_infer_ms_256')} per frame gives at most "
          f"{1000 / cm.C('node_infer_ms_256'):.0f} inferences/s before pre/post-processing")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    N = np.arange(1, 65)
    ax.plot(N, N * per_node / 1e6, "tab:blue", label=f"nodes, {b:.0f} B per frame at {fps:.0f} Hz (ASSUMED budget)")
    ax.plot(N, N * (cm.C("node_bytes_objects") + ovh) * 8 * fps / 1e6, "tab:blue", ls=":",
            label=f"nodes, object list only, {cm.C('node_bytes_objects'):.0f} B (MEASURED)")
    ax.plot(N, N * (6483 + ovh) * 8 * fps / 1e6, "tab:blue", ls="--", label="nodes, objects + occupancy grid, 6,483 B (MEASURED)")
    ax.axhline(cm.C("nusc_raw_rgb_mb_s") * 8, color="k", label="6 cameras raw RGB (MEASURED 294 MB/s)")
    ax.axhline(cm.C("nusc_jpeg_mb_s") * 8, color="gray", label="6 cameras JPEG (MEASURED 10.4 MB/s)")
    ax.step(N, np.ceil(N / 8) * 10, "tab:red", where="post", lw=1, label="10BASE-T1S capacity, 8 nodes per segment [7], [8]")
    ax.set(yscale="log", xlabel="number of nodes N", ylabel="bit rate into the central unit (Mbit/s)",
           title="Central bandwidth vs number of nodes")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    print("Saved", cm.savefig(fig, "h3_bandwidth.png"))


if __name__ == "__main__":
    main()
