"""
report.py -- Thesis figure from a run's summary.csv: the four trade-offs of the research question.

    bandwidth (bytes/frame) | latency (node + link + central) | accuracy vs bytes | central compute saved
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from representations import REPS
from visualizations.pipeline_diagram import fmt_bytes


def _color(row):
    return REPS[row["mode"]].color if row["mode"] in REPS else "#111827"


def make_report(summary_csv, out_png=None):
    s = pd.read_csv(summary_csv)
    out_png = out_png or os.path.join(os.path.dirname(summary_csv), "report.png")
    labels = [f"{r.code} {r.representation}" for r in s.itertuples()]
    colors = [_color(r) for _, r in s.iterrows()]
    y = np.arange(len(s))[::-1]

    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    ax = axs[0, 0]
    ax.barh(y, s["size_bytes"], color=colors)
    ax.set_xscale("log")
    ax.set_yticks(y, labels, fontsize=8)
    for yy, v in zip(y, s["size_bytes"]):
        ax.text(v * 1.15, yy, fmt_bytes(v), va="center", fontsize=8)
    ax.set_title("Bandwidth: mean bytes per frame (log)")

    ax = axs[0, 1]
    ax.barh(y, s["node_ms"], color="#60a5fa", label="node")
    ax.barh(y, s["link_ms"], left=s["node_ms"], color="#111827", label="link")
    ax.barh(y, s["central_ms"], left=s["node_ms"] + s["link_ms"], color="#fbbf24", label="central")
    ax.set_yticks(y, labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.set_title("Latency: mean ms per frame (laptop times x compute_scale)")

    ax = axs[1, 0]
    acc = s["occ_miou"].where(s["has_occupancy"], np.nan)
    for name, col, marker in (("occupancy mIoU", acc, "o"), ("object F1", s["obj_f1"], "s")):
        ok = col.notna()
        ax.scatter(s.loc[ok, "size_bytes"], col[ok], c=[c for c, k in zip(colors, ok) if k], marker=marker,
                   s=70, label=name, edgecolor="k")
        for (_, r), v in zip(s[ok].iterrows(), col[ok]):
            ax.annotate(r["code"], (r["size_bytes"], v), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("bytes per frame")
    ax.set_ylabel("score at the central unit")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Fidelity vs bandwidth (n/a scores are not plotted)")

    ax = axs[1, 1]
    if "central_saved_pct" in s:
        ax.barh(y, s["central_saved_pct"], color=colors)
        for yy, v in zip(y, s["central_saved_pct"]):
            ax.text(max(v, 0) + 1 if v == v else 1, yy, f"{v:.0f} %" if v == v else "n/a (no product)",
                    va="center", fontsize=8)
        ax.set_xlim(min(0, s["central_saved_pct"].min(skipna=True) - 5), 110)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_title("Central compute saved vs R0 raw RGB")

    fig.suptitle(os.path.basename(os.path.dirname(os.path.abspath(summary_csv))), fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png
