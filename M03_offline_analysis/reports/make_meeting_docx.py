"""Build the copromotor meeting brief as a Word document (figures + docx).

Purpose: make the 9-page Word version of the copromotor meeting prep. Numbers are typed in this script
(copied from existing results) or taken from existing figures; nothing is measured here.
Inputs: argv[1] = path of M03_offline_analysis (required). Reads existing figures in
    figures/ (nuscenes_relative_recall.png, fusion_pareto.png, ...).
Outputs: figures/meeting_n6_model_times.png, figures/meeting_layout_recall.png (drawn here with
    matplotlib) and reports/meeting_prep_copromotor.docx.
Usage (repository root):
    M03_offline_analysis/.venv/Scripts/python.exe M03_offline_analysis/reports/make_meeting_docx.py M03_offline_analysis
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(sys.argv[1])  # M03_offline_analysis
FIG = ROOT / "figures"
OUT = ROOT / "reports" / "meeting_prep_copromotor.docx"

ACCENT = RGBColor(0x0F, 0x6E, 0x7A)
MUTED = RGBColor(0x5B, 0x67, 0x70)
LAB_COL = {"M": RGBColor(0x0F, 0x6E, 0x7A), "S": RGBColor(0x6A, 0x4F, 0xA3),
           "D": RGBColor(0x4D, 0x6B, 0x85), "A": RGBColor(0xA8, 0x6B, 0x0C)}

# ---------- figures ----------
plt.rcParams.update({"font.family": "Arial", "font.size": 10})

rows = [
    ("ST YOLO-LC v1 256 (detection)", 2.9, "s"),
    ("YOLOX-nano 256 (detection)", 9.42, "s"),
    ("YOLO26n 256 (detection)", 20.99, "s"),
    ("YOLOv8n 256 (detection)", 23.83, "s"),
    ("FastDepth 224 (depth)", 24.49, "s"),
    ("YOLO11n 256 (detection)", 26.39, "s"),
    ("DeepLabv3-MNv2 256 (segmentation)", 26.58, "s"),
    ("YOLOv8n-seg 256 (instance seg.)", 32.16, "s"),
    ("YOLOX-nano 256 + DeepLabv3 256 (sum)", 36.0, "d"),
    ("YOLOv8n 416 (detection)", 54.67, "s"),
    ("FastDepth 256 (depth)", 75.01, "s"),
]
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
names = [r[0] for r in rows][::-1]
vals = [r[1] for r in rows][::-1]
kinds = [r[2] for r in rows][::-1]
cols = ["#2f7d4a" if v <= 28.3 else "#a86b0c" if v <= 33.3 else "#b03a2e" for v in vals]
bars = ax.barh(names, vals, color=cols, height=0.62)
for b, k in zip(bars, kinds):
    if k == "d":
        b.set_alpha(0.55)
        b.set_hatch("//")
for i, v in enumerate(vals):
    ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=9, color="#333")
ax.axvline(28.3, ls="--", color="#1b2329", lw=1)
ax.axvline(33.3, ls=":", color="#1b2329", lw=1.2)
ax.text(28.0, len(vals) - 0.35, "28.3 ms network budget", ha="right", fontsize=8.5)
ax.text(33.6, len(vals) - 0.35, "33.3 ms frame (30 fps)", ha="left", fontsize=8.5)
ax.set_xlim(0, 82)
ax.set_xlabel("Network time on STM32N6 (ms, model only)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#e3e6e8")
ax.set_axisbelow(True)
fig.tight_layout()
f1 = FIG / "meeting_n6_model_times.png"
fig.savefig(f1)
plt.close(fig)

bins = ["0-10", "10-20", "20-30", "30-40", "40-50", "50+"]
series = [
    ("Central detector 1280 px", [0.716, 0.512, 0.351, 0.192, 0.091, 0.027], "#1b2329", "--"),
    ("1 node per camera", [0.643, 0.300, 0.070, 0.032, 0.015, 0.016], "#b03a2e", "-"),
    ("3 nodes", [0.718, 0.509, 0.291, 0.160, 0.112, 0.045], "#4d6b85", "-"),
    ("5 nodes, 50 % overlap (proposed)", [0.725, 0.517, 0.310, 0.167, 0.117, 0.056], "#0f6e7a", "-"),
    ("12 nodes", [0.672, 0.519, 0.352, 0.226, 0.168, 0.088], "#6a4fa3", "-"),
]
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
for name, v, c, ls in series:
    ax.plot(bins, v, ls, color=c, marker="o", ms=4, lw=2.4 if ls == "--" else 1.9, label=name)
ax.set_ylim(0, 0.8)
ax.set_xlabel("Distance (m)")
ax.set_ylabel("Pedestrian 2D recall (IoU 0.3)")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#e3e6e8")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
f2 = FIG / "meeting_layout_recall.png"
fig.savefig(f2)
plt.close(fig)

# ---------- document helpers ----------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.0))
sec.top_margin = sec.bottom_margin = Cm(1.8)

st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(4)
for lvl, size in ((1, 18), (2, 13)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.color.rgb = ACCENT if lvl == 1 else RGBColor(0x1B, 0x23, 0x29)
    h.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
doc.styles["Title"].font.name = "Calibri"
doc.styles["Title"].font.size = Pt(24)


def shade(cell_or_par, hex_fill):
    el = cell_or_par._tc if hasattr(cell_or_par, "_tc") else cell_or_par._p
    pr = el.get_or_add_tcPr() if hasattr(cell_or_par, "_tc") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    pr.append(shd)


def add_rich(par, text, size=None, color=None):
    """Write text; tokens like [M] [S] [D] [A] become coloured labels; **x** bold."""
    import re
    for part in re.split(r"(\[[MSDA]\]|\*\*[^*]+\*\*)", text):
        if not part:
            continue
        if re.fullmatch(r"\[[MSDA]\]", part):
            r = par.add_run(part[1])
            r.bold = True
            r.font.size = Pt(8.5)
            r.font.color.rgb = LAB_COL[part[1]]
            r.font.superscript = False
            r.font.name = "Consolas"
        elif part.startswith("**"):
            r = par.add_run(part[2:-2])
            r.bold = True
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size) if not re.fullmatch(r"\[[MSDA]\]", part) else r.font.size
        if color and not re.fullmatch(r"\[[MSDA]\]", part):
            r.font.color.rgb = color
    return par


def say(text):
    p = doc.add_paragraph()
    shade(p, "E0F0F1")
    p.paragraph_format.left_indent = Cm(0.3)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("SAY:  ")
    r.bold = True
    r.font.color.rgb = ACCENT
    add_rich(p, text, size=12.5)


def bullets(items, numbered=False):
    for it in items:
        p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
        add_rich(p, it)


def note(text):
    p = doc.add_paragraph()
    add_rich(p, text, size=9.5, color=MUTED)


def table(header, data, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(10)
        shade(c, "E9EDF0")
    for row in data:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            color = None
            if v in ("Drop", "No"):
                color = RGBColor(0xB0, 0x3A, 0x2E)
            elif v in ("Keep", "Yes", "Alone"):
                color = RGBColor(0x2F, 0x7D, 0x4A)
            elif v.startswith(("Partly", "Unknown", "720p")):
                color = RGBColor(0xA8, 0x6B, 0x0C)
            add_rich(p, v, size=10, color=color)
            if color:
                for r in p.runs:
                    r.bold = True
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, caption, width=16.5):
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    add_rich(p, caption, size=9.5, color=MUTED)


def new_page():
    doc.add_page_break()


# ---------- content ----------
doc.add_paragraph("Smart camera nodes: literature phase results", style="Title")
p = doc.add_paragraph()
add_rich(p, "Node track, meeting with the copromotor, week of 16 Nov 2026. Speaking order; each section starts with the sentence to say.", color=MUTED)
p = doc.add_paragraph()
add_rich(p, "Labels: [M] measured by my scripts (nuScenes mini)   [S] sourced, vendor figures to verify   [D] derived by arithmetic   [A] assumed", size=10, color=MUTED)

doc.add_heading("Agenda (about 25 min)", 1)
table(["#", "Topic", "Min"], [
    ["1", "Framing: where the value of a node can be", "2"],
    ["2", "Done since the last meeting", "1"],
    ["3", "Literature: what exists, where the gap is", "4"],
    ["4", "Which deep-learning preprocessing fits on a node", "5"],
    ["5", "Are many low-res nodes useful?", "5"],
    ["6", "What a node should send", "3"],
    ["7", "Proposed direction: gate and crop", "2"],
    ["8", "Plan for the next weeks", "1"],
    ["9", "Decisions I need", "3"],
], [1.2, 13.0, 1.5])

doc.add_heading("1. Framing", 1)
say("Smart camera nodes do not win on accuracy, bandwidth or energy. They can win on scaling: the central computer's camera load follows scene content instead of number of cameras times megapixels.")
bullets([
    "Study question was \"can many cheap low-res nodes replace a conventional suite?\". Measurements and literature both say: not as a replacement of the central detector, but as the part that decides **where** the central computer looks.",
    "Object-list nodes keep about 29 % of the conventional tracked mAP [M]; ROI nodes fused with LiDAR points keep about 72 % [M].",
    "Node MCU/MPU is not chosen yet; the STM32N6 is the reference device here because it has published benchmarks.",
])

doc.add_heading("2. Done since the last meeting (11 Nov)", 1)
table(["Date", "Work", "Output"], [
    ["16 Nov", "Fusion-level testbench: camera, LiDAR, radar, 38 architectures, Autoware fusion nodes reimplemented", "fusion/, report sec. 9"],
    ["16 Nov", "Autoware-complete interface bundles and central compute scaling model", "report sec. 11"],
    ["16 Nov", "Literature positioning: ROI cascades, split computing, edge vs central, MCU nodes, stixels", "research gaps report"],
    ["16 Nov", "Device survey: what fits a 33.3 ms frame on MCU and MPU nodes", "node throughput notes"],
    ["16-17 Nov", "Go/no-go checks: node gating cascade (A), central SoC input limits (B)", "gating_check.py"],
    ["17 Nov", "Node setup options (7 node types) and gate-and-crop proposal", "figures/*.html"],
    ["17 Nov", "CARLA + Autoware closed-loop baseline harness, first demo run; matrix not started", "M04_carla_autoware_baseline/"],
], [2.2, 9.6, 4.9])

new_page()
doc.add_heading("3. Literature: what exists and where the gap is", 1)
say("Each building block exists. I did not find a per-camera MCU detector that selects regions for a central full-resolution model, with central load measured against camera count.")
table(["Topic", "What exists", "What is missing"], [
    ["Look cheap, then zoom", "Dynamic Zoom-in Net: >50 % fewer pixels, same accuracy [1]; FOVEA [2]; SAHI", "All inside one computer, one image"],
    ["ROI selection in driving", "RT-BEV: 1.5x lower mean, 19.3x lower worst-case latency [3]; Panopticus 2.1x [4]", "Selection is central, after full frames arrive"],
    ["Split computing", "Head on device, tail on server, mostly V2X / cloud [5]", "Features can exceed raw size; poor fit for tiny node"],
    ["Column free space (stixels)", "StixelNet, StixelNExT, StixelNExT++ (29 M params, GPU) [6]", "No MCU version, no byte counts, no Autoware input"],
    ["MCU camera nodes", "Nano-drones, in-cabin monitoring; ST model zoo [7]", "No multi-node vehicle system, no automotive qualification"],
], [3.6, 7.4, 5.7])
doc.add_heading("Arguments for smart nodes: what survives", 2)
table(["Argument", "Status", "Why"], [
    ["Raw link bandwidth", "Drop", "Orin: 16 CSI lanes, 40 Gbps [8]; 6 cameras at 2 MP about 4.3 Gbps [D]"],
    ["Energy saving", "Drop", "No measured comparison found"],
    ["Nodes are more accurate", "Drop", "Object-list nodes reach 29 % of tracked mAP [M]"],
    ["Feature-level split inference", "Drop", "Ties central model to node backbone"],
    ["Central ISP / input limits", "Keep", "Orin ISP 1.85 GPix/s [8] vs 14 x 8 Mpx x 30 Hz = 3.36 GPix/s [D][A]; saturates at about 7 such cameras [D]"],
    ["Content-proportional central compute", "Keep", "Crops cover 20 % of image on average, 51 % at p95 [M]"],
    ["Failure isolation", "Keep", "No blind direction after one node failure with 2x overlap [M]"],
], [4.6, 1.8, 10.3])
note("Search was partial (agent web search). RT-BEV figures from an abstract-level summary; Thor figures unverified.")

new_page()
doc.add_heading("4. Which deep-learning preprocessing fits on a node?", 1)
say("At 30 fps an MCU node runs one network per frame at about 256 px. A 2D detector fits with margin, segmentation fits alone; depth, two networks or tiles do not fit without dropping frame rate.")
figure(f1, "Figure 1. Network time on the STM32N6 (ST model zoo, STM32N6570-DK, int8, model only) [S] [7]. Hatched: sum of two networks [D]. 28.3 ms = 33.3 ms frame minus 5 ms for capture, resize, NMS [A]. Excludes ISP, copy and post-processing; one forum report shows a model 180x slower than its README [9], so all must be re-measured on a board.")
table(["On the node", "Model at 256 px", "Fits 30 fps", "Usefulness (testbench)"], [
    ["2D detection, ROIs", "YOLOv8n 23.8, YOLO11n 26.4, YOLOX-nano 9.4 ms [S]", "Yes", "ROIs + LiDAR: 72 % of tracked mAP; 0.7 Mbit/s all cameras [M]"],
    ["Gate + full-res crops", "detector + frame buffer in PSRAM", "Partly: crop path to verify", "Recall matches central detector with 5+ nodes/camera [M]"],
    ["Semantic masks (paint LiDAR)", "DeepLabv3-MNv2 26.6 ms [S]", "Alone", "Best mAP 0.201, 53-65 B/mask; nothing left if LiDAR fails [M]"],
    ["Free-space columns", "segmentation, first obstacle per column", "Alone", "Wrongly clears 15-23 % of object area vs 5.6 % LiDAR [M]"],
    ["Monocular depth", "FastDepth 224: 24.5; 256: 75.0 ms [S]", "Partly: only at 224", "No driving-scale benefit shown"],
    ["Detector + segmentation", "YOLOX-nano 256 + DeepLabv3 256 = 36.0 ms [D]", "No", "Alternate frames (15 fps each) or 2 nodes"],
    ["Stixels", "no MCU model exists", "Unknown", "100-300 B [A]; would need design and training"],
    ["H.264 compression only", "HW encoder 720p30, 1080p15 [S]", "720p only", "Saves link only; control experiment"],
], [3.6, 5.0, 2.6, 5.5])
bullets([
    "Step up if needed: MPU class (TI AM62A: YOLOX-nano 416 in 8.7 ms [S]; Hailo-8) runs about 3 inferences per frame, so one node could cover a whole camera.",
    "Int8 costs almost nothing in emulation: 34.8 px (int8) vs 35.5 px (float32) pedestrian height for 50 % of plateau recall [M]. Not yet with the vendor quantiser on a board.",
])

new_page()
doc.add_heading("5. Are many low-res nodes useful?", 1)
say("Yes, if each node is narrow. Detection follows pixels on target, not pixels per sensor. Five 256 px nodes per camera match the central 1280 px detector; one node per camera (= central gating on a downscaled stream) fails beyond about 15 m.")
figure(f2, "Figure 2. Pedestrian recall by distance after gate + crop per node layout, vs YOLO11n on the full image at 1280 px [M] (fusion/gating_check.py, 2,424 nuScenes images, YOLO11n int8 gate, crops 2x the object, at least 192 px).", width=15.5)
table(["Layout per camera", "Px/deg", "Recall ped.", "Recall veh.", "Central cost mean / p95"], [
    ["Central detector, full image 1280 px", "24.8", "0.35", "0.54", "1.00 / 1.00"],
    ["1 node (= central gate on 256 px stream)", "4.0", "0.18", "0.43", "0.14 / 0.42"],
    ["3 nodes, no overlap", "11.9", "0.33", "0.56", "0.28 / 0.90"],
    ["5 nodes, 50 % overlap (proposed)", "11.9", "0.35", "0.58", "0.35 / 1.04"],
    ["12 nodes", "24.8", "0.37", "0.58", "0.51 / 1.74"],
], [6.4, 1.7, 2.2, 2.2, 4.2])
note("All rows [M]. Central cost = YOLO11n on the crops relative to YOLO11n on the whole image. Absolute recall is low (small model, occluded labels); compare rows.")
bullets([
    "Overlap matters: without it 22 % of objects are cut by a seam (relative recall 0.84); 10-20 % overlap restores 0.99-1.02 [M].",
    "Narrow nodes miss near vehicles (0.22 under 10 m); one wide node per camera fixes it (1.03) [M].",
    "Node count grows with ODD speed: 30 km/h 8 nodes, 50 km/h 18 nodes (bare coverage, requirements [A]); no lens reaches the 130 m needed on the highway.",
])
figure(FIG / "nuscenes_relative_recall.png", "Figure 3 (backup). Recall relative to the 1280 px reference by distance and node field of view [M].", width=14)

new_page()
doc.add_heading("6. What should a node send?", 1)
say("Object lists see as much but place it worse. Sending ROIs or masks and fusing them with central LiDAR gives 2 to 3 times the mAP. That interface choice is the biggest lever I measured.")
table(["Design", "Link", "Tracked mAP", "Object area wrongly free"], [
    ["B0 conventional: full images + LiDAR, central detector", "124 Mbit/s", "0.212", "5.7 %"],
    ["B1 node ROIs + LiDAR points", "22 Mbit/s", "0.152", "16.1 %"],
    ["B2 object lists everywhere", "1.6 Mbit/s", "0.061", "14.9 %"],
    ["B3 camera nodes + radar, no LiDAR", "1.2 Mbit/s", "0.062", "22.6 %"],
], [8.0, 2.6, 2.6, 3.5])
note("All [M] (fusion/bundles.py, 404 nuScenes mini keyframes, classical LiDAR clustering: relative results only).")
figure(FIG / "fusion_pareto.png", "Figure 4. mAP against link load for the fusion architectures in the testbench [M].", width=15)

new_page()
doc.add_heading("7. Proposed direction: gate and crop", 1)
say("Each camera gets a few 256 px gate nodes that report where objects are. The central computer runs its own detector only on full-resolution crops of those regions, under a fixed crop budget. Everything after the detector stays Autoware.")
bullets([
    "**Node:** one int8 detector per frame at 30 fps, about 100 ms frame buffer, crops on request (2x the object, at least 192 px), camera health checks.",
    "**Central region manager:** merge duplicates across nodes, rank by risk, request at most N crops per frame.",
    "**Claim to test:** same driving quality as the CARLA baseline, while the central camera load becomes a designed budget that does not grow with camera count.",
    "**Fallback** if crops are too slow on the node: ROI node (B1), measured at 72 % of tracked mAP.",
    "**Baselines needed:** raw central detection, central gating from a downscaled stream (strongest competitor), node-gated system.",
], numbered=True)
doc.add_heading("Backup: central SoC input limits (Check B)", 2)
table(["Central SoC", "ISP", "Camera input", "8.3 MP x 30 Hz cameras before saturation"], [
    ["Jetson AGX Orin", "1.85 GPix/s [8]", "16 CSI lanes, 40 Gbps [8]", "about 7 (ISP), 13 (CSI) [D]"],
    ["TI TDA4VM", "720 MP/s (theoretical)", "20 Gbps CSI", "about 3 (ISP), 6 (CSI) [D]"],
], [3.4, 3.4, 4.4, 5.5])
note("TDA4VM values from datasheet snippets, to verify. Cameras with their own ISP remove the ISP limit, so the port limit is the robust argument.")

doc.add_heading("8. Plan for the next weeks", 1)
bullets([
    "Choose the node device (STM32N6 vs MPU class) from the board measurements below.",
    "On a board: end-to-end latency at 256 and 192 px (capture, ISP, inference, NMS, transmit) against 33.3 ms.",
    "Accuracy of the vendor-quantised detector on the same nuScenes tiles (vs the 34.8 px emulation curve).",
    "Crop path: PSRAM frame buffer and time to cut and send one crop.",
    "Add the central-gating baseline and a crop-budget sweep to the testbench.",
    "Hand the gate-and-crop interface to the CARLA study once the baseline matrix runs.",
], numbered=True)

new_page()
doc.add_heading("9. Decisions I need from you", 1)
table(["#", "Question", "Why it matters"], [
    ["Q1", "May nodes send ROIs, masks or crops, or only object lists?", "Moves mAP by a factor 2 to 3 in my testbench [M]"],
    ["Q2", "Is reframing the thesis as a scaling study (gate and crop) acceptable?", "Instead of \"nodes replace the suite\""],
    ["Q3", "Is LiDAR in the target sensor set?", "Without it node free space wrongly clears 23 % of object area [M]"],
    ["Q4", "Which ODD: urban up to 30 or 50 km/h, highway out of scope?", "8 vs 18 nodes at bare coverage"],
    ["Q5", "Which board can I measure on; is MPU class (AM62A, Hailo) allowed as node?", "Sets what fits per frame"],
    ["Q6", "Is 30 Hz a requirement or a target?", "At 256 px the STM32N6 keeps about 4-7 ms margin on paper [S]"],
], [1.2, 8.0, 7.5])

doc.add_heading("Questions to expect", 2)
for q, a in [
    ("\"A 256 px image cannot see far.\"", "Range depends on pixels per degree. An 11.6 deg node has the focal length of the 1600 px camera: 1.07 relative recall at 20-30 m [M]. The price is node count."),
    ("\"The central computer can just downscale and gate itself.\"", "That is the 1-node row: pedestrian recall 0.07 vs 0.35 at 20-30 m [M]. A cheap gate must keep pixels on target; the node puts that work at the edge. Still to add as an explicit baseline."),
    ("\"Does the DNN work disappear?\"", "No, it moves. Same pixels on target for 14 cameras of 8 Mpx would need about 1,700 nodes of 256x256 [D]. The gain: central load follows content and stays below input limits."),
    ("\"Are the board numbers real?\"", "Not yet. Timings are vendor model-zoo values without capture and post-processing; int8 accuracy is an ONNX Runtime emulation."),
]:
    p = doc.add_paragraph()
    add_rich(p, "**" + q + "**  ")
    add_rich(p, a)

doc.add_heading("References", 2)
refs = [
    "M. Gao, R. Yu, A. Li, V. I. Morariu and L. S. Davis, \"Dynamic zoom-in network for fast object detection in large images,\" in Proc. IEEE/CVF CVPR, 2018.",
    "C. Thavamani, M. Li, N. Cebron and D. Ramanan, \"FOVEA: Foveated image magnification for autonomous navigation,\" in Proc. IEEE/CVF ICCV, 2021.",
    "S. Liu, H. Lee and K. G. Shin, \"RT-BEV: Enhancing real-time BEV perception for autonomous vehicles,\" in Proc. IEEE RTSS, 2024.",
    "Lee, Jung, Kim and Cha, \"Panopticus,\" in Proc. ACM MobiCom, 2024, arXiv:2410.01270.",
    "Y. Matsubara, M. Levorato and F. Restuccia, \"Split computing and early exiting for deep learning applications: Survey and research challenges,\" ACM Comput. Surv., vol. 55, no. 5, 2022.",
    "M. Vosshans, O. Ait-Aider, Y. Mezouar and M. Enzweiler, \"StixelNExT++: Lightweight monocular scene segmentation and representation for collective perception,\" arXiv:2507.06687, 2025.",
    "STMicroelectronics, \"stm32ai-modelzoo,\" GitHub (object_detection, semantic_segmentation, depth_estimation READMEs), accessed Nov. 2026.",
    "NVIDIA, \"Jetson AGX Orin series data sheet,\" DS-10662-001 v1.5.",
    "ST Community, \"Model inference on STM32N6570-DK much slower than reported (3.6 s vs 20 ms),\" forum thread.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    add_rich(p, f"[{i}]  {r}", size=9.5)

doc.save(OUT)
print("saved", OUT)
