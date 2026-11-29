"""
make_figures.py -- Report figures for the STM32N6 vs Autoware detector comparison.

Purpose: Table 1 of model_comparison.md as a typeset figure, and one chart of compute per frame vs STM32N6 latency
         with the 33.3 ms frame budget, for the progress report and the interim report.
Inputs:  ../model_comparison.csv (table values) and ../results/onnx_profile.csv (unrounded GMACs for the estimates).
Outputs: ../figures/table1_model_comparison.{png,pdf} and ../figures/fig_gmacs_vs_latency.{png,pdf}.
         DERIVED latencies are computed as in model_comparison.md note c: latency = GMACs / rate, with the rates of the
         two zoo anchors (YOLO11n and YOLOX-nano d033 at 256 px: GMACs MEASURED, latency SOURCED).
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M03_offline_analysis/model_comparison/scripts/make_figures.py
"""
import csv
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
CSV = os.path.join(STUDY, "model_comparison.csv")
PROFILE = os.path.join(STUDY, "results", "onnx_profile.csv")
FIG = os.path.join(STUDY, "figures")

FOV_DEG = 64.6          # nuScenes front camera HFOV, DERIVED from SOURCED intrinsics (fx = 1266 px)
BUDGET_MS = 1000 / 30   # 30 fps frame budget
PEAK_GMACS = 288.0      # 288 MAC/cycle at 1 GHz [5]; 100 % utilisation ASSUMED

# Reference palette (dataviz skill, light mode): text inks, recessive rules, first three categorical slots.
INK, INK2, RULE, BAND = "#191919", "#666666", "#d9d9d9", "#f2f2f2"
C_ZOO, C_BRIDGE, C_TINY = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "mathtext.default": "regular"})


def num(s):
    try:
        return float(s.split()[0])
    except (ValueError, IndexError, AttributeError):
        return None


def load():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))

    def get(model_prefix, px, group):
        for r in rows:
            if r["model"].startswith(model_prefix) and r["input_px"] == px and r["group"] == group:
                return r
        raise KeyError((model_prefix, px, group))

    prof = {}
    for r in csv.reader(open(PROFILE, encoding="utf-8")):
        if len(r) >= 6 and r[3] == "TOTAL":
            prof[(r[1], r[2])] = float(r[5])          # (model file, input) -> GMACs, last row wins
    return get, prof


def sup(text, lab):
    """Cell text with its label as a small superscript (one text object, so alignment stays exact)."""
    return f"{text}$^{{{lab}}}$" if lab else text


def main():
    get, prof = load()
    g11 = prof[("yolo11n.onnx", "256x256")]
    gnano = prof[("st_yoloxn_d033_w025_256_qdq.onnx", "256x256")]
    yolo11n, nano = get("YOLO11n", "256", "n6"), get("ST YOLOX-nano d033_w025", "256", "n6")
    r11, rnano = g11 / num(yolo11n["latency_ms"]) * 1000, gnano / num(nano["latency_ms"]) * 1000   # GMAC/s
    lo_rate, hi_rate = min(r11, rnano), max(r11, rnano)
    exact = {("YOLOX-s+ opt det-only", "256"): prof[("yolox_splus_det_256.onnx", "256x256")],
             ("YOLOX-s+ opt det-only", "320"): prof[("yolox_splus_det_320.onnx", "320x320")],
             ("YOLOX-tiny (Autoware weights)", "256"): prof[("yolox-tiny.onnx", "256x256")],
             ("YOLOX-tiny (Autoware weights)", "224"): prof[("yolox-tiny.onnx", "224x224")],
             ("YOLOX-tiny (Autoware weights)", "192"): prof[("yolox-tiny.onnx", "192x192")]}

    def est(g):                                         # (fast, slow) latency in ms, DERIVED
        return g / hi_rate * 1000, g / lo_rate * 1000

    pxdeg = lambda px: f"{int(px.split('x')[0]) / FOV_DEG:.1f}"

    # ------------------------------------------------------------------ Table 1
    rows = []                                           # ("group", title) or list of 8 cell strings
    rows.append(("group", "Autoware camera detector (central GPU, Autoware 0.52)"))
    for pref, px, name in (("YOLOX-s+ opt seg16cls", "960", "YOLOX-s+, default (det + seg)"),
                           ("YOLOX-s+ opt (detection part only)", "960", "YOLOX-s+, detection part"),
                           ("YOLOX-tiny", "960x608", "YOLOX-tiny")):
        r = get(pref, px, "autoware")
        lat = sup("27 (GPU)", "M,b") if r["latency_ms"] == "27" else "n/r"
        rows.append([name, px.replace("x", " x "), sup(pxdeg(px), "D"), sup(r["params_M"], "M"),
                     sup(r["gmacs"], "M"), lat, "GPU", "n/a"])
    rows.append(("group", "Autoware weights on the STM32N6 (estimates, not measured on the board)"))
    for pref, px, name in (("YOLOX-s+ opt det-only", "256", "YOLOX-s+, detection part"),
                           ("YOLOX-s+ opt det-only", "320", "YOLOX-s+, detection part"),
                           ("YOLOX-tiny (Autoware weights)", "256", "YOLOX-tiny"),
                           ("YOLOX-tiny (Autoware weights)", "224", "YOLOX-tiny"),
                           ("YOLOX-tiny (Autoware weights)", "192", "YOLOX-tiny")):
        r = get(pref, px, "bridge")
        a, b = est(exact[(pref, px)])
        fit = "no" if a > BUDGET_MS * 1.05 else "borderline"
        rows.append([name, px, sup(pxdeg(px), "D"), sup(r["params_M"], "M"), sup(r["gmacs"], "M"),
                     sup(f"{a:.0f} to {b:.0f}", "D"), sup(f"{num(r['params_M']) * 1e6 / 2 ** 20:.2f}", "D"),
                     sup(fit, "D")])
    rows.append(("group", "STM32N6 model zoo (STM32N6570-DK NPU, int8, COCO person)"))
    for pref, px, name in (("YOLO11n", "256", "YOLO11n"), ("YOLOv8n", "256", "YOLOv8n"), ("YOLO26n", "256", "YOLO26n"),
                           ("ST YOLOX-nano d033_w025", "256", "ST YOLOX-nano d033"),
                           ("ST YOLOX-nano d050_w040", "256", "ST YOLOX-nano d050"),
                           ("ST YOLO-LC v1", "256", "ST YOLO-LC v1")):
        r = get(pref, px, "n6")
        lab = "S" if "1423c78" in r["latency_label"] else "S*"
        fl = num(r["weights_flash_kib"])
        rows.append([name, px, sup(pxdeg(px), "D"), sup(r["params_M"], "M") if r["params_M"] else "n/p",
                     sup(r["gmacs"], "M") if r["gmacs"] else "n/p", sup(f"{num(r['latency_ms']):.2f}", lab),
                     sup(f"{fl / 1024:.2f}", lab) if fl else "n/e",
                     sup("yes" if num(r["latency_ms"]) <= BUDGET_MS else "no", lab)])

    cols = ["Model", "Input (px)", "px/deg", "Params (M)", "GMACs", "N6 latency (ms)", "Weights (MiB)", "Fits 33.3 ms"]
    widths = [0.235, 0.085, 0.085, 0.105, 0.08, 0.145, 0.12, 0.145]
    left = [sum(widths[:i]) for i in range(len(widths))]
    pad = 0.012
    notes = [
        "Labels: M = MEASURED (own ONNX graph count or run); S = SOURCED (ST model zoo READMEs, zoo commit 1423c78, ST Edge "
        "AI Core 4.0.0); S* = SOURCED via the author's research note, not yet re-checked; D = DERIVED.",
        "b: the Autoware 27 ms is end to end (capture to YOLOX output, 6 cameras sharing an RTX 3060 Laptop GPU, M02 replay); "
        "all N6 latencies are network only, so the two are not compared.",
        f"Estimates: MEASURED GMACs divided by the N6 rate of the two profiled zoo models ({lo_rate:.1f} and {hi_rate:.1f} "
        "GMAC/s); optimistic for large weights. YOLOX-tiny at 256 / 224 / 192 px is a graph count; the model was not run "
        "at these sizes and its accuracy there is unknown.",
        "px/deg = input width / 64.6 deg (nuScenes front camera, one node covering one camera). Weights: int8 at 1 byte per "
        "parameter (D) or ST's weights-flash figure (S; YOLO11n unit assumed KiB).",
        "n/r = not run on the N6; n/p = not profiled; n/e = not extracted. Zoo models detect 1 class (person), Autoware's 8; "
        "accuracy is not compared here. Source: model_comparison.csv, scripts/make_figures.py.",
    ]
    wrapped = [textwrap.fill(n, 150) for n in notes]
    note_lines = sum(w.count("\n") + 1 for w in wrapped)
    n_rows = len(rows)
    unit = 0.23                                         # inches per table row
    total = 1.6 + 1.2 + n_rows + 0.6 + note_lines * 0.62 + 0.4
    fig = plt.figure(figsize=(7.4, total * unit))
    ax = fig.add_axes([0.03, 0.0, 0.94, 1.0]); ax.set_axis_off()
    ax.set_xlim(0, 1); ax.set_ylim(total, 0)
    ax.text(0, 0.9, "Table 1. Camera 2D detectors: Autoware vs what fits on the STM32N6 (preliminary, 2026-11-29)",
            fontsize=8.6, fontweight="bold", va="center")
    y = 1.6
    ax.plot([0, 1], [y, y], color=INK, lw=0.9)
    for j, c in enumerate(cols):
        if j == 0 or j == 7:
            ax.text(left[j] + (0.006 if j == 0 else pad), y + 0.6, c, ha="left", va="center", fontweight="bold", fontsize=7.2)
        else:
            ax.text(left[j] + widths[j] - pad, y + 0.6, c, ha="right", va="center", fontweight="bold", fontsize=7.2)
    y += 1.2
    ax.plot([0, 1], [y, y], color=INK, lw=0.6)
    for item in rows:
        if item[0] == "group":
            ax.add_patch(plt.Rectangle((0, y), 1, 1, color=BAND, lw=0, zorder=0))
            ax.text(0.006, y + 0.5, item[1], va="center", fontweight="bold", fontsize=7.0)
            y += 1
            continue
        for j, c in enumerate(item):
            muted = c in ("n/r", "n/p", "n/e", "n/a", "GPU")
            col = INK2 if muted else INK
            if j == 0:
                ax.text(0.006, y + 0.5, c, ha="left", va="center", fontsize=7.0, color=col)
            elif j == 7:
                ax.text(left[j] + pad, y + 0.5, c, ha="left", va="center", fontsize=7.0, color=col)
            else:
                ax.text(left[j] + widths[j] - pad, y + 0.5, c, ha="right", va="center", fontsize=7.0, color=col)
        y += 1
        ax.plot([0, 1], [y, y], color=RULE, lw=0.4)
    ax.plot([0, 1], [y, y], color=INK, lw=0.9)
    y += 0.5
    for w in wrapped:
        ax.text(0, y, w, va="top", fontsize=5.9, color=INK2, linespacing=1.35)
        y += (w.count("\n") + 1) * 0.62
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"table1_model_comparison.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------ Figure: GMACs vs N6 latency
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.set_xscale("log"); ax.set_yscale("log")
    xg = [0.12, 80]
    ax.fill_between(xg, 0.5, BUDGET_MS, color="#eef4fc", lw=0, zorder=0)
    ax.axhline(BUDGET_MS, color=INK, lw=1.0, zorder=1)
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    ax.text(2.2, BUDGET_MS * 0.9, "33.3 ms frame budget (30 fps); below = fits", fontsize=7.2, color=INK, va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="#eef4fc", ec="none"), zorder=2)
    ax.plot(xg, [g / PEAK_GMACS * 1000 for g in xg], color=INK2, lw=0.9, ls=(0, (1, 2)), zorder=1)
    ax.plot(xg, [g / hi_rate * 1000 for g in xg], color=INK2, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.text(1.55, 2.3, "NPU peak, 288 GMAC/s\n(100 % utilisation, ASSUMED)", fontsize=6.6, color=INK2, ha="left", va="top")
    ax.text(3.2, 125, f"rate the zoo models reach,\nabout {lo_rate:.0f} to {hi_rate:.0f} GMAC/s (DERIVED)",
            fontsize=6.6, color=INK2, ha="left", va="top", bbox=box, zorder=2)
    ax.axvline(51.07, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(51.07 * 0.93, 1.1, "Autoware default\n(detection part, 960 px):\n51.07 GMACs, not\nrun on the N6",
            fontsize=6.6, color=INK2, ha="right", va="bottom")
    for g, r, lab, off in ((g11, yolo11n, "YOLO11n 256", (7, -6)), (gnano, nano, "YOLOX-nano d033 256", (7, 6))):
        l = num(r["latency_ms"])
        ax.scatter([g], [l], s=46, color=C_ZOO, edgecolor="white", lw=1.5, zorder=4)
        ax.annotate(lab, (g, l), xytext=off, textcoords="offset points", fontsize=7, va="center", bbox=box, zorder=5)
    for key, col, lab, off in ((("YOLOX-s+ opt det-only", "256"), C_BRIDGE, "YOLOX-s+ det 256", (8, 0)),
                               (("YOLOX-s+ opt det-only", "320"), C_BRIDGE, "YOLOX-s+ det 320", (8, 0)),
                               (("YOLOX-tiny (Autoware weights)", "256"), C_TINY, "YOLOX-tiny 256", (8, 0)),
                               (("YOLOX-tiny (Autoware weights)", "224"), C_TINY, "224", (8, 0)),
                               (("YOLOX-tiny (Autoware weights)", "192"), C_TINY, "192", (-9, 7))):
        g = exact[key]; a, b = est(g)
        ax.plot([g, g], [a, b], color=col, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([g], [(a * b) ** 0.5], s=46, facecolor="white", edgecolor=col, lw=1.8, zorder=4)
        ax.annotate(lab, (g, (a * b) ** 0.5), xytext=off, textcoords="offset points", fontsize=7, va="center",
                    ha="left" if off[0] > 0 else "right", bbox=box, zorder=5)
    ax.set_xlim(*xg); ax.set_ylim(1, 1000)
    ax.set_xlabel("Compute per frame (GMACs, log scale)")
    ax.set_ylabel("Latency on the STM32N6 NPU (ms, log scale)")
    ax.set_title("What fits the frame budget on the STM32N6: zoo models vs Autoware's own weights", fontsize=8.5,
                 loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, which="major", color=RULE, lw=0.5); ax.set_axisbelow(True)
    leg = [Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor=C_ZOO, markeredgecolor="white",
                  label="ST model zoo (latency SOURCED, GMACs MEASURED)"),
           Line2D([], [], marker="o", ls="-", lw=2, markersize=6.5, markerfacecolor="white", markeredgecolor=C_BRIDGE,
                  color=C_BRIDGE, label="Autoware YOLOX-s+ weights, estimate (DERIVED)"),
           Line2D([], [], marker="o", ls="-", lw=2, markersize=6.5, markerfacecolor="white", markeredgecolor=C_TINY,
                  color=C_TINY, label="Autoware YOLOX-tiny weights, estimate (DERIVED)")]
    ax.legend(handles=leg, loc="upper left", fontsize=6.8, frameon=False)
    fig.text(0.01, 0.005, "Estimates = MEASURED GMACs / rate of the two zoo models (bar = range of the two rates); "
             "optimistic for large weights.\nSource: model_comparison.csv, scripts/make_figures.py.", fontsize=5.8,
             color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_gmacs_vs_latency.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"written: figures/ (table1_model_comparison, fig_gmacs_vs_latency; png + pdf); anchor rates "
          f"{lo_rate:.2f} / {hi_rate:.2f} GMAC/s")


if __name__ == "__main__":
    main()
