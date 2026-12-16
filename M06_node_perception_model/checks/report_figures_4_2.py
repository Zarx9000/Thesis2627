#!/usr/bin/env python3
"""
report_figures_4_2.py -- Figures 4.1 and 4.2 of the interim report, section 4.2, in report style.

Purpose: draws committed result CSVs only (no number is typed into this script), greyscale, DejaVu Sans 9 pt, top and
         right spines off, no labels or source lines inside the image (the caption carries them).
           Fig 4.1 (a) Autoware on images shrunk to a node's pixel scale: recall 0 to 50 m for pedestrians and
                       vehicles (results/downscaled_by_group.csv). Each x label gives the factor and the image width
                       one 256 px node covers at that factor (256 / factor, DERIVED).
                   (b) n3_o50 gap chain: five bars (results/probes_summary.csv) with each step's recall drop in
                       percentage points and its 95 % interval above (results/probes_chain.csv); asserts that summary
                       and chain agree, as zoo/probes_chain_figure.py does.
           Fig 4.2     recall against GMACs per 256 px crop (log x) for COCO YOLO11n, s and m with 95 % interval
                       bars (results/checks_size_ladder.csv); Autoware on the tiles as a dashed line with its
                       interval as a grey band; a dotted vertical line at YOLO11n's GMACs, labelled with its
                       STM32N6 latency. Latency source, in this order: a YOLO11n row in M03
                       results/devcloud_summary_yolo11n.csv or results/devcloud_summary.csv (Developer Cloud,
                       labelled "Dev Cloud"); else the YOLO11n STM32N6570-DK row of M03 model_comparison.csv
                       (labelled "ST zoo").
Inputs:  M06 results/{downscaled_by_group.csv, probes_summary.csv, probes_chain.csv, checks_size_ladder.csv};
         M03 model_comparison/results/devcloud_summary*.csv, model_comparison/model_comparison.csv.
Outputs: M06 figures/report_4_2_fig4_1.{png,pdf}, figures/report_4_2_fig4_2.{png,pdf}.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/report_figures_4_2.py
         CPU, seconds.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
REPO = os.path.dirname(STUDY)
RES, FIG = os.path.join(STUDY, "results"), os.path.join(STUDY, "figures")
MC = os.path.join(REPO, "M03_offline_analysis", "model_comparison")
NODE_PX = 256                                                          # node network input (tile size of the probes)
TIL = "n3_o50"
# (x label, detector in probes_summary.csv, its tiling, link in probes_chain.csv that leads to the bar)
CHAIN = [("Autoware\nfull\nimage", "Autoware full", "full", None),
         ("Autoware\npixel\nscale", "Autoware downscaled", TIL, "pixel information"),
         ("Autoware\n256 px\nin", "Autoware on 256 px tiles", TIL, "network input"),
         ("YOLO11n\nfp32", "YOLO11n FP32", TIL, "capacity and training"),
         ("YOLO11n\nint8", "YOLO11n int8", TIL, "quantisation")]
LADDER = ["YOLO11n FP32", "YOLO11s FP32", "YOLO11m FP32"]


def pct(v):
    return f"{v * 100:.0f}"


def fig_4_1(plt):
    D = pd.read_csv(os.path.join(RES, "downscaled_by_group.csv"))
    S = pd.read_csv(os.path.join(RES, "probes_summary.csv"))
    C = pd.read_csv(os.path.join(RES, "probes_chain.csv"))
    C = C[C.tiling == TIL]

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    # (a) grouped bars per setup, in the CSV order of the person rows
    setups = D[D.group == "person"][["setup", "factor"]].drop_duplicates().to_numpy()
    labels = ["Full\nimage" if s == "full image" else f"x{f:.2f}\n({NODE_PX / f:.0f} px)" for s, f in setups]
    w = 0.38
    for off, (g, name, face, hatch) in zip((-w / 2, w / 2), (("person", "Pedestrians", "0.3", None),
                                                           ("vehicle", "Vehicles", "0.75", "///"))):
        v = [float(D[(D.group == g) & (D.setup == s)].recall.iloc[0]) for s, _ in setups]
        bars = a.bar([i + off for i in range(len(v))], v, w * 0.95, color=face, hatch=hatch, edgecolor="0.2", lw=0.6,
                     label=name)
        for bar, val in zip(bars, v):
            a.text(bar.get_x() + bar.get_width() / 2, val + 0.015, pct(val), ha="center", fontsize=7.5)
    a.set_xticks(range(len(labels)), labels, fontsize=7.5)
    a.set_ylim(0, 1.05)
    a.set_ylabel("Recall, 0 to 50 m")
    a.legend(loc="lower left", fontsize=7.5, frameon=False, ncol=2, bbox_to_anchor=(0, 0.98), borderaxespad=0)
    a.text(-0.16, 1.07, "(a)", transform=a.transAxes, fontweight="bold")

    # (b) gap chain
    rec = []
    for _, det, til, _ in CHAIN:
        r = S[(S.detector == det) & (S.tiling == til)]
        if r.empty:
            raise SystemExit(f"{det} on {til} not in probes_summary.csv")
        rec.append(float(r.recall_0_50.iloc[0]))
    links = []
    for _, _, _, key in CHAIN[1:]:
        r = C[C.link.str.startswith(key)]
        if r.empty:
            raise SystemExit(f"link '{key}' for {TIL} not in probes_chain.csv")
        links.append(r.iloc[0])
    for i, l in enumerate(links):                                      # summary and chain must agree
        assert abs((rec[i] - rec[i + 1]) - l.recall_drop) < 1e-3, f"step {i + 1}: summary and chain differ"
    faces = ["0.2", "0.45", "0.45", "0.7", "0.7"]
    bars = b.bar(range(len(rec)), rec, 0.62, color=faces, edgecolor="0.2", lw=0.6)
    for bar, val in zip(bars, rec):
        b.text(bar.get_x() + bar.get_width() / 2, val + 0.015, pct(val), ha="center", fontsize=7.5)
    for i, l in enumerate(links):
        d = round(-l.recall_drop * 100)
        b.text(i + 0.5, max(rec[i], rec[i + 1]) + 0.1,
               f"{d:+d} pp\n[{-l.ci95_high * 100:.0f}, {-l.ci95_low * 100:.0f}]".replace("+0 pp", "0 pp"),
               ha="center", va="bottom", fontsize=7)
    b.set_xticks(range(len(rec)), [c[0] for c in CHAIN], fontsize=7.5)
    b.set_ylim(0, 1.05)
    b.set_ylabel("Recall, 0 to 50 m")
    b.text(-0.13, 1.07, "(b)", transform=b.transAxes, fontweight="bold")
    fig.tight_layout(w_pad=2.0)
    return fig


def node_latency():
    """(ms, label) of YOLO11n on the STM32N6 from the committed CSVs, Developer Cloud first."""
    for f in ("devcloud_summary_yolo11n.csv", "devcloud_summary.csv"):
        p = os.path.join(MC, "results", f)
        if os.path.exists(p):
            d = pd.read_csv(p)
            r = d[d.model.str.contains("YOLO11n", case=False)]
            if len(r):
                return float(r.duration_ms_mean.iloc[0]), "Dev Cloud"
    m = pd.read_csv(os.path.join(MC, "model_comparison.csv"))
    r = m[m.model.str.startswith("YOLO11n") & (m.device == "STM32N6570-DK") & m.latency_ms.notna()]
    if r.empty:
        raise SystemExit("no YOLO11n STM32N6 latency in devcloud_summary*.csv or model_comparison.csv")
    return float(r.latency_ms.iloc[0]), "ST zoo"


def fig_4_2(plt):
    R = pd.read_csv(os.path.join(RES, "checks_size_ladder.csv")).set_index("detector")
    ms, src = node_latency()
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    t = R.loc["Autoware on 256 px tiles"]
    ax.axhspan(t.ci95_low, t.ci95_high, color="0.9", lw=0, zorder=0)
    ax.axhline(t.recall_0_50, color="0.35", lw=1.2, ls=(0, (5, 3)), zorder=1)
    L = R.loc[LADDER]
    ax.errorbar(L.GMACs_256, L.recall_0_50, yerr=[L.recall_0_50 - L.ci95_low, L.ci95_high - L.recall_0_50],
                color="0.1", lw=1.4, marker="o", ms=5, capsize=3, elinewidth=0.9, zorder=3)
    for name, r in L.iterrows():
        ax.annotate(name.split()[0], (r.GMACs_256, r.recall_0_50), xytext=(6, -10), textcoords="offset points",
                    fontsize=8)
    x_n = float(L.GMACs_256.iloc[0])
    ax.axvline(x_n, color="0.35", lw=1.0, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(x_n / 1.6, float(L.GMACs_256.iloc[-1]) * 1.6)
    ax.set_ylim(0.3, 0.85)
    ax.text(x_n * 1.05, 0.31, f"YOLO11n on STM32N6: {ms:.2f} ms ({src})", ha="left", va="bottom", fontsize=7.5,
            color="0.25")
    ax.text(float(L.GMACs_256.iloc[-1]) * 1.55, t.ci95_high + 0.01, "Autoware, 256 px tiles", ha="right",
            va="bottom", fontsize=7.5, color="0.25")
    ticks = [0.5, 1, 2, 5]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("GMAC per 256 px crop (log scale)")
    ax.set_ylabel("Recall, 0 to 50 m")
    fig.tight_layout()
    return fig, ms, src


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "hatch.linewidth": 0.6})
    os.makedirs(FIG, exist_ok=True)
    f1 = fig_4_1(plt)
    f2, ms, src = fig_4_2(plt)
    for fig, name in ((f1, "report_4_2_fig4_1"), (f2, "report_4_2_fig4_2")):
        for ext in ("png", "pdf"):
            path = os.path.join(FIG, f"{name}.{ext}")
            fig.savefig(path, dpi=300)
            print("wrote", path)
    print(f"Fig 4.2 latency label: {ms:.2f} ms ({src})")


if __name__ == "__main__":
    main()
