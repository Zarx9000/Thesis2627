#!/usr/bin/env python3
"""
h8_latency.py -- Hypothesis 8: latency and determinism.

Latency budget from photon to fused object list, as a sum of stages:

  node path:         exposure/2 + inference (SOURCED [2]) + pre/post (ASSUMED) + bus wait + transfer + fusion (ASSUMED)
  conventional path: exposure/2 + raw transfer + central DNN (MEASURED 27 ms capture -> 2D boxes) + lifting (MEASURED)

plus the sampling delay every frame-based sensor has: an event happens on average half a frame
period before the next exposure (1 / (2 fps)), and at worst a full period.

Bus wait on 10BASE-T1S with PLCA: each node gets one transmit opportunity per cycle, so the
worst case is that all other nodes of the segment send a full frame first:
    wait_max = (n_segment - 1) * frame_time,   frame_time = (payload + overhead) * 8 / 10 Mbit/s
This bound is what "deterministic" means here. It is derived from the PLCA round-robin rule,
not measured.

Also checked: can the node sustain the 30 Hz target at all?  inference + pre/post <= 33.3 ms.

    python M03_offline_analysis/analytic/h8_latency.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

FUSION_MS = 5.0          # ASSUMED: object-level association and tracking on a CPU
LIFT_MS = 7.0            # MEASURED: 34 ms (lifted) - 27 ms (YOLOX), M02_autoware_nuscenes_replay/README.md


def node_budget(which="value", n_seg=8, payload=None):
    payload = cm.C("node_bytes_budget") if payload is None else payload
    frame_ms = (payload + cm.C("eth_overhead_bytes")) * 8 / cm.C("t1s_bitrate") * 1000
    stages = {"exposure / 2": cm.C("node_exposure_ms", which) / 2,
              "inference on NPU": cm.C("node_infer_ms_256", which),
              "pre / post-processing": cm.C("node_pre_post_ms", which),
              "bus wait (PLCA)": 0.0 if which == "low" else (n_seg - 1) * frame_ms / (2 if which == "value" else 1),
              "transfer": frame_ms,
              "central fusion": FUSION_MS}
    return stages


def conv_budget():
    raw_ms = cm.C("nusc_cam_raw_bytes") * 8 / cm.C("gmsl2_bitrate") * 1000
    return {"exposure / 2": cm.C("node_exposure_ms") / 2, "raw transfer (6 Gbit/s link)": raw_ms,
            "central DNN incl. middleware (MEASURED)": cm.C("nusc_yolox_latency_ms"), "2D -> 3D lifting (MEASURED)": LIFT_MS}


def main():
    cm.load(cm.args_config(__doc__).parse_args().config)
    rows = []
    for name, st, fps in (("node, best case", node_budget("low"), cm.C("node_fps")),
                          ("node, nominal (mean bus wait)", node_budget("value"), cm.C("node_fps")),
                          ("node, worst case (full PLCA cycle, slow stages)", node_budget("high"), cm.C("node_fps")),
                          ("conventional (laptop pipeline)", conv_budget(), cm.C("nusc_cam_fps"))):
        proc = sum(st.values())
        rows.append(dict(path=name, processing_ms=proc, sampling_mean_ms=500 / fps, sampling_max_ms=1000 / fps,
                         mean_age_ms=proc + 500 / fps, worst_age_ms=proc + 1000 / fps,
                         stages="; ".join(f"{k} {v:.1f}" for k, v in st.items())))
    df = pd.DataFrame(rows)
    df.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "h8_latency.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 160)
    print(df.drop(columns="stages").round(1).to_string(index=False))
    for _, r in df.iterrows():
        print(f"  {r.path}: {r.stages}")

    period = 1000 / cm.C("node_fps")
    print("\n30 Hz feasibility on the node (frame period %.1f ms):" % period)
    for lab, inf, pp in (("ST model zoo figure", cm.C("node_infer_ms_256"), cm.C("node_pre_post_ms")),
                         ("Ultralytics figure", cm.C("node_infer_ms_256", "high"), cm.C("node_pre_post_ms")),
                         ("ST figure, slow pre/post", cm.C("node_infer_ms_256"), cm.C("node_pre_post_ms", "high"))):
        tot = inf + pp
        print(f"  {lab}: inference {inf:.1f} ms + pre/post {pp:.0f} ms (ASSUMED) = {tot:.1f} ms -> "
              f"{'fits' if tot <= period else 'does NOT fit'}, max {1000 / tot:.1f} Hz, NPU duty {inf / period * 100:.0f} %")
    print(f"  192x192 input: {cm.tag('node_infer_ms_192')}; 320x320: {cm.tag('node_infer_ms_320')}")
    v = 50 / 3.6
    a, b = df.iloc[1], df.iloc[3]
    print(f"\nDistance travelled during the mean information age at 50 km/h: node {v * a.mean_age_ms / 1000:.2f} m, "
          f"conventional {v * b.mean_age_ms / 1000:.2f} m")
    print("Caveat: the conventional 27 ms was measured on an RTX 3060 laptop with ROS 2 transport, the node figures are "
          "vendor benchmarks. Free-running nodes add up to one frame period of mutual offset unless they are triggered.")


if __name__ == "__main__":
    main()
