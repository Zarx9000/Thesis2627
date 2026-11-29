#!/usr/bin/env python3
"""
plot_multicrop_rate_check.py -- Figure for multicrop_rate_check.py: Cb (crops taken in turn) minus C (fixed crops at
30 Hz), per night-1 cell. Left: Tier 1 range at first confirmation; right: Tier 2 brake command time.

    python carla_checks/plot_multicrop_rate_check.py   -> runs/night1/multicrop_rate_check.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NIGHT = os.path.join(HERE, "runs", "night1")
BLUE, ORANGE, GREY, TXT, TXT2, GRID = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666", "#e6e6e6"

LABEL = {"S10_v_kmh50": "S10 stationary car, 50", "S1_childTrue_v_kmh50": "S1 occluded child, 50",
         "S1_extra_m2.5_v_kmh30_vanFalse": "S1E pedestrian, 30", "S1_v_kmh50": "S1 occluded adult, 50",
         "S2_farsideTrue_v_kmh50": "S2 cyclist far side, 50", "S2_v_kmh50": "S2 cyclist near side, 50",
         "SFP_v_kmh50": "SFP far-side pedestrian, 50"}


def short(name):
    base, seed = name.rsplit("_s", 1)
    return f"{LABEL.get(base, base)} km/h, seed {seed}"


def main():
    r = json.load(open(os.path.join(NIGHT, "multicrop_rate_check.json")))
    cells = list(r)[::-1]
    y = range(len(cells))
    plt.rcParams.update({"font.size": 9, "text.color": TXT, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 7.0), sharey=True)
    for ax in (a1, a2):
        ax.axvline(0, color=TXT2, lw=1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)

    pub = [r[c]["tier1"]["Cb_mixed_multicrop"]["fast_slot"]["range_m"] - r[c]["tier1"]["C_mixed"]["fast_slot"]["range_m"] for c in cells]
    fair = [r[c]["tier1"]["Cb_mixed_multicrop"]["slow_slot"]["range_m"] - r[c]["tier1"]["C_mixed"]["fast_slot"]["range_m"] for c in cells]
    for i in y:
        a1.plot([pub[i], fair[i]], [i, i], color=GRID, lw=2, zorder=1)
    a1.scatter(pub, y, s=48, color=ORANGE, edgecolor="white", lw=1.5, zorder=3, label="Published rule (30 Hz slots, wide-node misses reset)")
    a1.scatter(fair, y, s=48, color=BLUE, edgecolor="white", lw=1.5, zorder=3, label="Slots at Cb's own crop rate (10 Hz)")
    a1.set_xlabel("Cb minus C: range at first confirmation (m)   <- Cb later")
    a1.set_title("Tier 1 perception (open loop)", loc="left", fontsize=10, color=TXT)
    a1.set_yticks(list(y))
    a1.set_yticklabels([short(c) for c in cells])
    a1.legend(loc="upper left", bbox_to_anchor=(0, -0.1), frameon=False, fontsize=8)

    real = [r[c]["brake"]["Cb_mixed_multicrop"]["tier2_real"] - r[c]["brake"]["C_mixed"]["tier2_real"] for c in cells]
    ego = [r[c]["brake"]["Cb_mixed_multicrop"]["ego"] - r[c]["brake"]["C_mixed"]["ego"] for c in cells]
    world = [r[c]["brake"]["Cb_mixed_multicrop"]["world"] - r[c]["brake"]["C_mixed"]["world"] for c in cells]
    for i in y:
        a2.plot([real[i], world[i]], [i, i], color=GRID, lw=2, zorder=1)
    a2.scatter(real, y, s=48, color=ORANGE, edgecolor="white", lw=1.5, zorder=3, label="Real Tier 2 run (tracker in ego frame)")
    a2.scatter(ego, y, s=40, facecolor="white", edgecolor=GREY, lw=1.5, zorder=2, label="Offline replay, same tracker (validation)")
    a2.scatter(world, y, s=48, color=BLUE, edgecolor="white", lw=1.5, zorder=3, label="Offline replay, ego motion removed before association")
    a2.set_xlabel("Cb minus C: brake command time (s)   Cb later ->")
    a2.set_title("Tier 2 braking (closed loop, shared AEB rule)", loc="left", fontsize=10, color=TXT)
    a2.legend(loc="upper left", bbox_to_anchor=(0, -0.1), frameon=False, fontsize=8)

    fig.suptitle("Crops taken in turn (Cb, 10 to 15 Hz) vs the same fixed crops at 30 Hz (C): night 1, MEASURED",
                 x=0.01, ha="left", fontsize=11, color=TXT)
    fig.text(0.01, 0.01, "Same pods, crops and px/deg; only the crop rate differs. Data: carla_checks/runs/night1/"
             "multicrop_rate_check.json (multicrop_rate_check.py).", fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = os.path.join(NIGHT, "multicrop_rate_check.png")
    fig.savefig(out, dpi=160, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
