#!/usr/bin/env python3
"""
h5_wiring.py -- Hypothesis 5: wiring. Multidrop low-rate bus vs one high-speed link per sensor.

Cable length model (ASSUMED): cables run along the car axes, so the length between two points
is the Manhattan distance |dx| + |dy| + |dz| times a routing factor of 1.3. The central unit
sits at x = 1.0 m, y = 0, z = 0.5 m (ASSUMED, between the axles).

    point to point (conventional sensors, or nodes on UART/SPI): one cable per sensor to the central unit
    multidrop (10BASE-T1S): nodes are ordered around the car, split in segments of at most 8 [8];
                            each segment is one trunk from the central unit past its nodes

Reported per configuration: link count (ports on the central unit), harness length, cable and
transceiver cost (unit prices ASSUMED), and whether every segment respects the 25 m limit [8].
For the nodes both wirings are given.

    python M03_offline_analysis/analytic/h5_wiring.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as cm                                           # noqa: E402

ECU = (1.0, 0.0, 0.5)
ROUTING = 1.3


def run(a, b):
    return ROUTING * sum(abs(p - q) for p, q in zip(a, b))


def pos(s):
    return (s.x, s.y, s.z)


def star_length(sensors):
    return sum(run(ECU, pos(s)) for s in sensors)


def multidrop(nodes, interleave=1):
    """Segments of <= 8 nodes in order of azimuth around the car. interleave = m puts every m-th node on the
    same segment (m segments share each sector). Returns list of segment lengths (m)."""
    order = sorted(nodes, key=lambda s: math.atan2(s.y, s.x - 1.38))
    per = int(cm.C("t1s_max_nodes"))
    if interleave > 1:
        groups = [order[i::interleave] for i in range(interleave)]
        segs = [g[j:j + per] for g in groups for j in range(0, len(g), per)]
    else:
        segs = [order[j:j + per] for j in range(0, len(order), per)]
    out = []
    for seg in segs:
        L = run(ECU, pos(seg[0])) + sum(run(pos(a), pos(b)) for a, b in zip(seg, seg[1:]))
        out.append(L)
    return out


def harness(sensors, node_wiring="multidrop", interleave=1):
    """dict(links, length_m, cost_usd, max_segment_m) for one configuration."""
    nodes = [s for s in sensors if s.node]
    other = [s for s in sensors if not s.node]
    hs = [s for s in other if s.link == "highspeed"]
    can = [s for s in other if s.link == "can"]
    length = star_length(other)
    cost = star_length(hs) * cm.C("cable_highspeed_usd_m") + len(hs) * cm.C("link_serdes_usd") \
        + star_length(can) * cm.C("cable_t1s_usd_m") + len(can) * cm.C("link_t1s_phy_usd")
    links, max_seg = len(other), 0.0
    if nodes:
        if node_wiring == "multidrop":
            segs = multidrop(nodes, interleave)
            links += len(segs)
            length += sum(segs)
            max_seg = max(segs)
            cost += sum(segs) * cm.C("cable_t1s_usd_m") + (len(nodes) + len(segs)) * cm.C("link_t1s_phy_usd")
        else:                                                 # one UART/SPI cable per node
            links += len(nodes)
            length += star_length(nodes)
            cost += star_length(nodes) * cm.C("cable_t1s_usd_m")
    return dict(links=links, length_m=length, cost_usd=cost, max_segment_m=max_seg)


def main():
    cfg = cm.load(cm.args_config(__doc__).parse_args().config)
    rows = []
    for name in cm.config_names(cfg):
        S = cm.expand(cfg, name)
        has_nodes = any(s.node for s in S)
        for wiring, kw in ((("multidrop", dict(node_wiring="multidrop")), ("multidrop interleaved x2", dict(interleave=2)),
                            ("point to point", dict(node_wiring="star"))) if has_nodes else (("point to point", {}),)):
            rows.append(dict(config=name, sensors=len(S), node_wiring=wiring, **harness(S, **kw)))
    df = pd.DataFrame(rows)
    df.round(1).to_csv(os.path.join(cm.out_dir("analytic"), "h5_wiring.csv"), index=False)
    pd.set_option("display.width", 250)
    print(f"cable prices: high-speed {cm.tag('cable_highspeed_usd_m')}, single pair {cm.tag('cable_t1s_usd_m')}; "
          f"SerDes port pair {cm.tag('link_serdes_usd')}, T1S PHY {cm.tag('link_t1s_phy_usd')}; routing factor 1.3 (ASSUMED)")
    print(df.round(1).to_string(index=False))
    base = df[df.config == "nuscenes_rig"].iloc[0]
    print(f"\nKey numbers (lengths derived from MEASURED / configured poses, prices ASSUMED):")
    for name in ("nodes_12", "nodes_24", "nodes_48", "hybrid"):
        r = df[(df.config == name) & (df.node_wiring == "multidrop")].iloc[0]
        st = df[(df.config == name) & (df.node_wiring == "point to point")].iloc[0]
        print(f"  {name}: {r.links:.0f} central ports vs {base.links:.0f} (rig); harness {r.length_m:.0f} m multidrop, "
              f"{st.length_m:.0f} m point to point, vs {base.length_m:.0f} m (rig); longest segment {r.max_segment_m:.1f} m "
              f"(limit {cm.C('t1s_max_len_m'):.0f} m [8])")


if __name__ == "__main__":
    main()
