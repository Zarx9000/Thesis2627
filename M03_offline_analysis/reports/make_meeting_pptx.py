"""Build the copromotor meeting deck (16:9 .pptx) with python-pptx.

Story: start from the baseline (nuScenes sensor suite, processed centrally by stock Autoware),
find the perception module before prediction that can take preprocessed camera data,
then show what runs on the node and that it fits a low-power MCU/MPU.

Usage: .venv/Scripts/python.exe reports/make_meeting_pptx.py
All numbers are copied from existing results (labels M / S / D / A as in PROGRESS.md).
"""
import re
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "meeting_prep_copromotor.pptx"

# palette: deep teal dominates, amber marks what changes relative to the baseline
TEAL = RGBColor(0x0B, 0x4F, 0x5C)
TEAL_SOFT = RGBColor(0xE3, 0xEF, 0xF1)
INK = RGBColor(0x1E, 0x2A, 0x30)
MUTED = RGBColor(0x5B, 0x67, 0x70)
GREY = RGBColor(0xDD, 0xE3, 0xE6)
GREY_D = RGBColor(0x9A, 0xA6, 0xAD)
AMBER = RGBColor(0xD9, 0x8E, 0x04)
AMBER_SOFT = RGBColor(0xFC, 0xEF, 0xD6)
GREEN = RGBColor(0x2F, 0x7D, 0x4A)
RED = RGBColor(0xB0, 0x3A, 0x2E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LAB = {"M": TEAL, "S": RGBColor(0x6A, 0x4F, 0xA3), "D": RGBColor(0x4D, 0x6B, 0x85), "A": AMBER}
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
state = {"n": 0}


# ---------------- helpers ----------------
def rich(par, text, size=16, color=INK, bold=False, font=BODY):
    """Write text into a paragraph. [M]/[S]/[D]/[A] become small coloured labels, **x** is bold."""
    for part in re.split(r"(\[[MSDA]\]|\*\*[^*]+\*\*)", text):
        if not part:
            continue
        r = par.add_run()
        if re.fullmatch(r"\[[MSDA]\]", part):
            r.text = part[1]
            r.font.size = Pt(max(9, size - 5))
            r.font.bold = True
            r.font.color.rgb = AMBER_SOFT if color == WHITE else LAB[part[1]]
            r.font.name = BODY
            continue
        if part.startswith("**"):
            r.text = part[2:-2]
            r.font.bold = True
        else:
            r.text = part
            r.font.bold = bold
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.name = font


def textbox(slide, x, y, w, h, paras, size=16, color=INK, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT,
            bullets=False, space=6, font=BODY, bold=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(paras, str):
        paras = [paras]
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.28)))
            pPr.set("indent", str(-Inches(0.28)))
            pPr.append(parse_xml(f'<a:buFont {nsdecls("a")} typeface="Arial"/>'))
            pPr.append(parse_xml(f'<a:buChar {nsdecls("a")} char="&#8226;"/>'))
        rich(p, t, size=size, color=color, font=font, bold=bold)
    return tb


def chip(slide, x, y, w, h, text, fill=GREY, fg=INK, size=13, outline=None, bold_first=True):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.12
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if outline:
        s.line.color.rgb = outline
        s.line.width = Pt(2)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(0.08))
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = text.split("\n")
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        rich(p, t, size=size if i == 0 else size - 2, color=fg, bold=(bold_first and i == 0))
    return s


def arrow(slide, x1, y1, x2, y2, color=GREY_D, width=2.0, label=None, lsize=11, lcolor=MUTED, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        ln.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="dash"/>'))
    ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))
    if label:
        textbox(slide, min(x1, x2) - 0.2, min(y1, y2) - 0.36, abs(x2 - x1) + 0.4, 0.32, label, size=lsize,
                color=lcolor, align=PP_ALIGN.CENTER, space=0)
    return c


def table(slide, x, y, widths, rows, size=13, header_fill=TEAL, row_h=0.42, status_col=None):
    nr, nc = len(rows), len(widths)
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * nr))
    tbl = gs.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "1")
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 else RGBColor(0xF3, 0xF6, 0xF7)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            color = WHITE if r == 0 else INK
            bold = r == 0
            if r > 0 and status_col is not None and c == status_col:
                bold = True
                color = {"yes": GREEN, "no": RED}.get(val.split()[0].lower().strip(",:"), AMBER)
            if isinstance(val, tuple):  # (text, fill) for highlighted cells
                val, fill = val
                cell.fill.fore_color.rgb = fill
            rich(p, val, size=size if r else size - 1, color=color, bold=bold)
    return tbl


def slide(title, kicker=None, dark=False):
    state["n"] += 1
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = TEAL if dark else WHITE
    if kicker:
        textbox(s, 0.6, 0.32, 12, 0.35, kicker.upper(), size=12, color=(TEAL_SOFT if dark else TEAL), bold=True, space=0)
    textbox(s, 0.6, 0.62, 12.1, 0.9, title, size=30, color=(WHITE if dark else INK), font=HEAD, bold=True,
            space=0)
    if not dark:
        textbox(s, 0.6, 7.05, 8, 0.3, "Smart camera nodes · node track · copromotor meeting, Nov 2026", size=10,
                color=GREY_D, space=0)
        textbox(s, 12.0, 7.05, 0.8, 0.3, str(state["n"]), size=10, color=GREY_D, align=PP_ALIGN.RIGHT, space=0)
    return s


def legend_labels(s, x=0.6, y=6.65):
    textbox(s, x, y, 12, 0.3, "[M] measured in my nuScenes testbench   [S] sourced (vendor figure, verify on board)   "
                              "[D] derived   [A] assumed", size=11, color=MUTED, space=0)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


FIG = ROOT / "figures"
SRC = FIG / "sources"
EXP_COL = {"E1": RGBColor(0x4D, 0x6B, 0x85), "E2": RGBColor(0x6A, 0x4F, 0xA3), "E3": TEAL,
           "E4": RGBColor(0x2F, 0x7D, 0x4A), "E5": AMBER, "E6": RGBColor(0x8A, 0x3B, 0x5E)}


def badge(s, *codes):
    """'from E3' tags top right: which experiment the slide's numbers come from."""
    x = 12.75
    for code in reversed(codes):
        w = 0.62
        x -= w
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(0.3), Inches(w), Inches(0.36))
        b.adjustments[0] = 0.3
        b.fill.solid()
        b.fill.fore_color.rgb = EXP_COL[code]
        b.line.fill.background()
        tf = b.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        rich(tf.paragraphs[0], code, size=12, color=WHITE, bold=True)
        x -= 0.08
    textbox(s, x - 1.3, 0.32, 1.3, 0.34, "results from", size=11, color=MUTED, align=PP_ALIGN.RIGHT, space=0)


def pic(s, path, x, y, w=None, h=None, crop=(0, 0, 0, 0), border=True):
    """Insert an image cropped by fractions (left, top, right, bottom), keeping its aspect ratio."""
    import pymupdf
    pm = pymupdf.Pixmap(str(path))
    l, t, r, b = crop
    aspect = (pm.width * (1 - l - r)) / (pm.height * (1 - t - b))
    if w is None:
        w = h * aspect
    else:
        h = w / aspect
    p = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    p.crop_left, p.crop_top, p.crop_right, p.crop_bottom = l, t, r, b
    if border:
        p.line.color.rgb = GREY_D
        p.line.width = Pt(0.75)
    return p, w, h


# ---------------- 1. title ----------------
state["n"] += 1
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = TEAL
textbox(s, 0.8, 1.6, 11.5, 0.4, "NODE TRACK · MEETING WITH THE COPROMOTOR · NOV 2026", size=13, color=TEAL_SOFT,
        bold=True)
textbox(s, 0.8, 2.1, 11.5, 2.0, "Where a smart camera node plugs into Autoware, and what it can run",
        size=40, color=WHITE, font=HEAD, bold=True)
textbox(s, 0.8, 4.3, 11.0, 1.2,
        "Starting point: the nuScenes sensor suite processed centrally by stock Autoware. "
        "Question: which perception module before prediction can take preprocessed camera data, "
        "and what must run on a low-power MCU/MPU node to feed it?", size=18, color=TEAL_SOFT)
textbox(s, 0.8, 6.4, 11, 0.4, "Labels on every number: M measured · S sourced · D derived · A assumed", size=12,
        color=TEAL_SOFT)
notes(s, "Goal of my part: agree where the node plugs into the Autoware pipeline, what it runs, and get "
         "decisions on the interface and the target device.")

# ---------------- 2b. what I ran ----------------
s = slide("What I ran: six experiments, from geometry to closed loop", "overview of my simulations")
exps = [
    ("E1", "Node emulation", "nuScenes mini + KITTI", "3 detectors,\n364,085 detections",
     "recall vs pixels on target"),
    ("E2", "Analytic + Monte Carlo", "11 geometry scripts,\nurban + highway sim", "failure injection, ODD sweep",
     "node count, coverage, range"),
    ("E3", "Fusion testbench", "404 keyframes,\ncamera + LiDAR + radar", "38 architectures, Autoware\nfusion in Python",
     "what should a node send"),
    ("E4", "Autoware bundles", "14,008 images at 12 Hz", "tracker, free space,\n39.3 min GPU",
     "tracked mAP per interface"),
    ("E5", "Gate + crop check", "2,424 camera images", "4 node layouts,\n3.6 min GPU",
     "nodes per camera, crop cost"),
    ("E6", "CARLA + Autoware", "Town01, nuScenes kit,\nstock Autoware 0.52", "harness + 1 demo run;\nmatrix not started",
     "end-to-end driving (next)"),
]
cw, gap = 1.95, 0.1
for i, (code, name, data, how, answers) in enumerate(exps):
    x = 0.6 + i * (cw + gap)
    col = EXP_COL[code]
    head = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.65), Inches(cw), Inches(1.05))
    head.adjustments[0] = 0.1
    head.fill.solid()
    head.fill.fore_color.rgb = col
    head.line.fill.background()
    tf = head.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    rich(p0, code, size=22, color=WHITE, bold=True, font=HEAD)
    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    rich(p1, name, size=13, color=WHITE, bold=True)
    body = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.8), Inches(cw), Inches(3.0))
    body.adjustments[0] = 0.05
    body.fill.solid()
    body.fill.fore_color.rgb = RGBColor(0xF3, 0xF6, 0xF7)
    body.line.fill.background()
    textbox(s, x + 0.08, 2.9, cw - 0.16, 0.3, "DATA", size=10, color=MUTED, bold=True, space=0)
    textbox(s, x + 0.08, 3.15, cw - 0.16, 0.75, data, size=13, space=0)
    textbox(s, x + 0.08, 3.95, cw - 0.16, 0.3, "SETUP", size=10, color=MUTED, bold=True, space=0)
    textbox(s, x + 0.08, 4.2, cw - 0.16, 0.75, how, size=13, space=0)
    textbox(s, x + 0.08, 4.95, cw - 0.16, 0.3, "ANSWERS", size=10, color=MUTED, bold=True, space=0)
    textbox(s, x + 0.08, 5.2, cw - 0.16, 0.6, answers, size=13, color=col, bold=True, space=0)
arrow(s, 0.6, 6.15, 12.75, 6.15, color=GREY_D, width=1.5)
textbox(s, 0.6, 6.2, 6, 0.3, "offline, cheap, many configurations", size=11, color=MUTED, space=0)
textbox(s, 6.75, 6.2, 6, 0.3, "closer to a real car: closed loop, full Autoware", size=11, color=MUTED,
        align=PP_ALIGN.RIGHT, space=0)
textbox(s, 0.6, 6.6, 12.2, 0.35, "The coloured tag in the top right of each result slide says which experiment "
                                 "its numbers come from. All offline runs used nuScenes v1.0-mini on an RTX 3060 "
                                 "laptop (6 GB).", size=11, color=MUTED, space=0)
notes(s, "E1 to E5 are offline Python studies in M03_offline_analysis/ (scripts in emulation/, analytic/, sim/, fusion/). "
         "E6 is the CARLA + Autoware closed-loop harness in M04_carla_autoware_baseline/: built and one demo run, the "
         "baseline matrix (60 runs, about 37 h assumed) waits for a go.")

# ---------------- 2a. results at a glance ----------------
s = slide("Results at a glance", "overview of my simulations")
glance = [
    ("E1", "Detection follows pixels on target: a pedestrian needs 35 px. One 256 px node per camera loses "
           "pedestrians beyond about 15 m; narrow 256 px nodes match the full camera [M].", "holds"),
    ("E2", "Urban 50 km/h needs 18 nodes (34 with every direction seen twice). Highway range needs radar. Random "
           "node failures leave no blind spot; dirt or a lost bus segment can [D][A].", "depends on ODD"),
    ("E3", "What the node sends matters most: node ROIs + LiDAR reach 0.148 mAP, object lists 0.067; node ROIs "
           "equal central ROIs in class-aware recall [M].", "ROIs, not objects"),
    ("E4", "Tracked over time: node ROIs keep 72 % of the baseline, object lists 29 %; camera link 0.7 instead of "
           "103 Mbit/s [M].", "holds"),
    ("E5", "5 nodes per camera match the central detector. Central crops cost 0.35x a full-image pass on average "
           "but 1.04x in busy frames [M].", "no crop gain at nuScenes res."),
    ("E6", "CARLA + stock Autoware 0.52 with the nuScenes sensor kit drives closed loop (1 demo run). Baseline "
           "matrix not started.", "next"),
]
for i, (code, text, verdict) in enumerate(glance):
    y = 1.5 + i * 0.86
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(y + 0.12), Inches(0.7), Inches(0.5))
    b.adjustments[0] = 0.3
    b.fill.solid()
    b.fill.fore_color.rgb = EXP_COL[code]
    b.line.fill.background()
    b.text_frame.margin_left = b.text_frame.margin_right = 0
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    b.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    rich(b.text_frame.paragraphs[0], code, size=15, color=WHITE, bold=True)
    textbox(s, 1.5, y, 8.9, 0.8, text, size=14, anchor=MSO_ANCHOR.MIDDLE, space=0)
    textbox(s, 10.6, y, 2.15, 0.8, verdict, size=13, color=EXP_COL[code], bold=True, anchor=MSO_ANCHOR.MIDDLE,
            space=0)
legend_labels(s)
notes(s, "Go over this quickly; every later result slide carries the tag of the experiment it comes from.")

# ---------------- 2. answer first ----------------
s = slide("The answer in three lines", "summary")
cards = [
    ("Where it plugs in", "The 2D camera detector stage. Autoware's camera-LiDAR fusion consumes "
                          "**rois{i}** per camera. The node produces those ROIs; fusion, tracking, "
                          "prediction and planning stay unchanged."),
    ("What runs on the node", "ISP, one int8 2D detector at 256 px per frame, NMS, mapping boxes to "
                              "full-image coordinates, a timestamped packet of about 12 B per box [M]."),
    ("Can it run there", "Yes on an STM32N6-class MCU: YOLOv8n 256 px in 23.8 ms of a 33.3 ms frame [S]. "
                         "Needs several narrow nodes per camera for range; board numbers still to measure."),
]
for i, (h, b) in enumerate(cards):
    x = 0.6 + i * 4.1
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.9), Inches(3.8), Inches(4.3))
    box.adjustments[0] = 0.05
    box.fill.solid()
    box.fill.fore_color.rgb = AMBER_SOFT if i == 0 else TEAL_SOFT
    box.line.fill.background()
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.3), Inches(2.2), Inches(0.6), Inches(0.6))
    circ.fill.solid()
    circ.fill.fore_color.rgb = AMBER if i == 0 else TEAL
    circ.line.fill.background()
    ct = circ.text_frame
    ct.paragraphs[0].alignment = PP_ALIGN.CENTER
    rich(ct.paragraphs[0], str(i + 1), size=18, color=WHITE, bold=True)
    textbox(s, x + 0.3, 3.0, 3.3, 0.5, h, size=20, font=HEAD, bold=True)
    textbox(s, x + 0.3, 3.6, 3.3, 2.5, b, size=15)
legend_labels(s)
notes(s, "Main message first. Amber is used throughout the deck for what changes relative to the baseline.")

# ---------------- 2c. one frame through the testbench ----------------
s = slide("One nuScenes keyframe through the testbench", "what the simulations look like")
badge(s, "E3")
pic(s, FIG / "scenario_input.png", 0.6, 1.5, w=12.1)
textbox(s, 0.6, 6.25, 12.1, 0.4, "Input to every setup: real nuScenes data of one keyframe (scene-0916): 6 cameras "
                                 "1600x900, one 32-beam LiDAR sweep, radar points, 3D labels. Only the camera path "
                                 "differs between setups; all are scored against the same labels.", size=13,
        color=MUTED)
notes(s, "Figure from the 17 Nov scenario script (figures/scenario_input.png). The next slide shows what each "
         "camera setup detects in CAM_FRONT for this same moment.")

# ---------------- 2d. CAM_FRONT, annotated ----------------
s = slide("Same camera, same frame: why one 256 px node finds one car", "what the simulations look like")
badge(s, "E3")
crop = (0.0, 0.085, 0.0, 0.31)      # keep the top two rows: labels, central, 1 node, 12 nodes
p_img, iw, ih = pic(s, FIG / "scenario_node_outputs.png", 0.6, 1.5, h=5.0, crop=crop)


def panel_tag(letter, fx, fy, col):
    """Letter marker placed at a fraction of the original figure (fx, fy)."""
    x = 0.6 + iw * fx
    y = 1.5 + ih * (fy - crop[1]) / (1 - crop[1] - crop[3])
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.42), Inches(0.42))
    c.fill.solid()
    c.fill.fore_color.rgb = col
    c.line.color.rgb = WHITE
    c.line.width = Pt(1.5)
    c.text_frame.margin_left = c.text_frame.margin_right = 0
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    rich(c.text_frame.paragraphs[0], letter, size=14, color=WHITE, bold=True)


panel_tag("A", 0.035, 0.415, RED)
panel_tag("B", 0.53, 0.415, TEAL)
textbox(s, 0.6 + iw + 0.3, 1.55, 12.75 - (0.6 + iw + 0.3), 5.0, [
    "Top: labels and the central detector on the full image.",
    "**A: 1 node per camera.** 65 deg in 256 px = **4.0 px/deg**. A pedestrian at 20 m is then about 20 px tall; "
    "the detector needs 35 px [M]. Only the near car is found.",
    "**B: 12 nodes per camera.** Tiles of about 10 deg at 256 px = **24.8 px/deg**, the camera's own resolution. "
    "Pedestrians and cars come back [M].",
    "Same sensor, same network: only px/deg differs.",
], size=13, bullets=True, space=7)
notes(s, "Pedestrian height 1.75 m (nuScenes class mean). At 20 m a pedestrian spans about 5.0 deg; at 4.0 px/deg "
         "that is 20 px. The int8 YOLO11n node detector reaches 50 % of its plateau recall at 34.8 px (E1). "
         "The thin grey lines in panel B are the 12 node tiles.")

# ---------------- 3. baseline pipeline ----------------
s = slide("Baseline: nuScenes suite, all central in Autoware", "1 · the reference")
col_s, col_d, col_f = 0.6, 3.0, 5.75
# sensors
chip(s, col_s, 1.75, 2.0, 0.95, "6 cameras\n1600x900, 12 Hz", fill=AMBER_SOFT, outline=AMBER)
chip(s, col_s, 2.95, 2.0, 0.95, "LiDAR 32-beam\n20 Hz")
chip(s, col_s, 4.15, 2.0, 0.95, "5 radars\n13 Hz, objects")
# detection
chip(s, col_d, 1.75, 2.35, 0.95, "tensorrt_yolox x6\n2D boxes on GPU", fill=AMBER_SOFT, outline=AMBER)
chip(s, col_d, 2.95, 2.35, 0.95, "CenterPoint + clustering\n3D objects, clusters")
chip(s, col_d, 4.15, 2.35, 0.95, "radar objects\n(position, velocity)")
# fusion
chip(s, col_f, 1.75, 2.45, 2.15, "Camera-LiDAR fusion\nroi_cluster_fusion\nroi_detected_object_fusion",
     fill=TEAL_SOFT, fg=INK)
# downstream row
row_y = 5.6
chip(s, 3.0, row_y, 2.35, 0.9, "object merger\n+ validators")
chip(s, 5.75, row_y, 2.45, 0.9, "multi_object_tracker\ntracked objects")
chip(s, 8.6, row_y, 2.3, 0.9, "map_based_prediction\npredicted objects", fill=TEAL, fg=WHITE)
chip(s, 11.3, row_y, 1.45, 0.9, "planning\ncontrol")
arrow(s, 2.6, 2.22, 3.0, 2.22)
arrow(s, 2.6, 3.42, 3.0, 3.42)
arrow(s, 2.6, 4.62, 3.0, 4.62)
arrow(s, 5.35, 2.22, 5.75, 2.22, color=AMBER, width=2.5)
textbox(s, 5.0, 1.38, 1.6, 0.35, "rois{i}", size=13, color=AMBER, bold=True, align=PP_ALIGN.CENTER, space=0)
arrow(s, 5.35, 3.42, 5.75, 3.42)
arrow(s, 4.17, 5.1, 4.17, row_y)
arrow(s, 6.9, 3.9, 4.9, row_y)
arrow(s, 5.35, 6.05, 5.75, 6.05)
arrow(s, 8.2, 6.05, 8.6, 6.05)
arrow(s, 10.9, 6.05, 11.3, 6.05)
# hook callout
call = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.6), Inches(1.75), Inches(4.15), Inches(3.35))
call.adjustments[0] = 0.05
call.fill.solid()
call.fill.fore_color.rgb = AMBER_SOFT
call.line.fill.background()
textbox(s, 8.75, 1.85, 3.9, 3.2, [
    "**What the camera ROIs do in Autoware** [5]",
    "**roi_cluster_fusion:** gives LiDAR clusters a class.",
    "**roi_detected_object_fusion:** updates the class of LiDAR (CenterPoint) objects.",
    "**roi_pointcloud_fusion:** makes unknown objects from LiDAR points inside ROIs.",
    "ROIs never make a 3D object on their own. The occupancy grid is LiDAR only.",
], size=13, space=6)
textbox(s, 0.6, 6.6, 12.2, 0.4, "Mode camera_lidar_radar_fusion, as in our CARLA baseline. The detector is off by "
                                "default: Autoware expects the ROIs from another computer [5] (next slide).",
        size=11, color=MUTED)
notes(s, "This is exactly what our CARLA + Autoware baseline runs (M04_carla_autoware_baseline/docs/ARCHITECTURE.md). "
         "Amber = the camera branch, the only part a camera node replaces. Teal = prediction, where the "
         "perception output is handed off. The callout quotes the Autoware tuning documentation (next slide).")

# ---------------- 3b. source: Autoware expects ROIs from another machine ----------------
s = slide("Source: Autoware already reads camera ROIs from outside", "evidence for the edit point")
_, _, dh = pic(s, SRC / "autoware_docs_enable_2d_detection.png", 0.6, 1.5, w=6.5, crop=(0.185, 0.36, 0.17, 0.0))
_, _, lh = pic(s, SRC / "autoware_launch_2d_detection.png", 0.6, 1.65 + dh, w=12.15,
               crop=(0.29, 0.43, 0.0, 0.49))
textbox(s, 0.6, 1.68 + dh + lh, 12.15, 0.3, "camera_lidar_detector.launch.xml, line 95: the built-in 2D detector "
                                           "is off by default [5]", size=11, color=MUTED, space=0)
textbox(s, 7.35, 1.55, 5.4, 1.9, [
    "Camera-LiDAR fusion only needs ROIs per camera on roisN; who computes them is free.",
    "Per-camera timestamp offsets (rois_timestamp_offsets) are already a parameter: node latency can be "
    "set there.",
], size=14, bullets=True)
lim = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.35), Inches(3.4), Inches(5.4), Inches(1.85))
lim.adjustments[0] = 0.06
lim.fill.solid()
lim.fill.fore_color.rgb = AMBER_SOFT
lim.line.fill.background()
textbox(s, 7.5, 3.47, 5.1, 1.75, [
    "**How many cameras can Autoware fuse?**",
    "**Fusion node:** any number (rois_number); above 8 only a performance warning [5].",
    "**Stock launch files:** wired for rois0 to rois8 only. That is where \"9 cameras\" comes from.",
    "**For 30 nodes:** own launch file, or group the nodes into 6 virtual cameras.",
], size=13, space=3)
textbox(s, 0.6, 6.72, 12, 0.3, "Screenshots: Autoware documentation, \"Tuning perception\", and autoware_launch on "
                               "GitHub, main branch, accessed 18 Nov 2026. Highlights added.", size=11,
        color=MUTED, space=0)
notes(s, "Left: the Autoware tuning tutorial says the fusion reads ROIs from roisN and assumes YOLOX runs on another "
         "computer. Right: the launch argument that switches the built-in detector off by default. Main branch, "
         "not pinned to 0.52; our 0.52 image behaves the same (our CARLA harness had to start YOLOX itself).")

# ---------------- 4. hand-off options ----------------
s = slide("Which module before prediction can take node data?", "2 · the edit point")
badge(s, "E3", "E4")
rows = [
    ["Entry point (before prediction)", "Node sends", "Autoware change", "Measured effect", "Verdict"],
    [("rois{i} into camera-LiDAR fusion", AMBER_SOFT), "2D boxes + class, about 12 B/box",
     "none: replace tensorrt_yolox by a node adapter", "node ROIs vs central ROIs: class-aware recall "
                                                         "-0.002 [-0.031, +0.025] [M]", "Yes, main"],
    ["Same, plus crops for a central detector", "boxes + full-res crops on request",
     "region manager + YOLOX on crops, still publishes rois{i}", "crop recall 0.35 vs 0.35 ped. (5 nodes/cam) [M]",
     "Option, hi-res only"],
    ["Mask into point-cloud fusion (paint)", "3-class mask, 53-65 B", "mask{i} into segmentation fusion",
     "best mAP 0.201, nothing left if LiDAR fails [M]", "Option"],
    ["3D objects into merger / tracker", "3D object list, about 16 B/object", "extra tracker input channel",
     "29 % of baseline tracked mAP [M]", "No, control"],
    ["Compressed images", "H.264 video", "decoder before tensorrt_yolox", "central load unchanged",
     "No, control"],
]
table(s, 0.6, 1.65, [3.0, 2.3, 2.75, 2.9, 1.2], rows, size=13, row_h=0.72, status_col=4)
textbox(s, 0.6, 6.2, 12.2, 0.4, "Pick the ROI entry point: it is the only one that keeps Autoware unchanged after the "
                                "detector and keeps LiDAR for range and free space.", size=15, bold=True, color=TEAL)
legend_labels(s, y=6.65)
notes(s, "Measured numbers come from the fusion testbench (Autoware fusion reimplemented in Python on 404 nuScenes "
         "mini keyframes; relative results). The recall difference is node ROIs (12 nodes per camera) minus the "
         "central 1280 px detector in the same ROI-depth fusion, with a scene bootstrap interval.")

# ---------------- 5. what changes ----------------
s = slide("Relative to the baseline, only the camera branch moves", "3 · what changes")
badge(s, "E3")
textbox(s, 0.6, 1.55, 3, 0.35, "BASELINE", size=12, color=MUTED, bold=True, space=0)
y1 = 1.95
chip(s, 0.6, y1, 2.3, 0.95, "camera\nraw image, Gbit/s")
chip(s, 3.3, y1, 2.3, 0.95, "central ISP\nper-pixel work")
chip(s, 6.0, y1, 2.3, 0.95, "tensorrt_yolox\non GPU, per camera")
chip(s, 9.4, y1, 3.35, 0.95, "fusion > tracker > prediction\nunchanged", fill=TEAL_SOFT)
arrow(s, 2.9, y1 + 0.47, 3.3, y1 + 0.47)
arrow(s, 5.6, y1 + 0.47, 6.0, y1 + 0.47)
arrow(s, 8.3, y1 + 0.47, 9.4, y1 + 0.47, label="rois{i}")
textbox(s, 0.6, 3.2, 3, 0.35, "WITH SMART CAMERA NODES", size=12, color=AMBER, bold=True, space=0)
y2 = 3.6
node = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(y2 - 0.15), Inches(5.3), Inches(1.25))
node.adjustments[0] = 0.08
node.fill.background()
node.line.color.rgb = AMBER
node.line.width = Pt(1.5)
node.line.dash_style = 4
chip(s, 0.6, y2, 2.3, 0.95, "camera + ISP\non the node", fill=AMBER_SOFT, outline=AMBER)
chip(s, 3.3, y2, 2.35, 0.95, "int8 detector 256 px\nNMS, box remap", fill=AMBER_SOFT, outline=AMBER)
chip(s, 6.0, y2, 2.3, 0.95, "node adapter\npacket > rois{i}", fill=AMBER_SOFT, outline=AMBER)
chip(s, 9.4, y2, 3.35, 0.95, "fusion > tracker > prediction\nunchanged", fill=TEAL_SOFT)
arrow(s, 2.9, y2 + 0.47, 3.3, y2 + 0.47)
arrow(s, 5.65, y2 + 0.47, 6.0, y2 + 0.47, color=AMBER)
arrow(s, 8.3, y2 + 0.47, 9.4, y2 + 0.47, label="rois{i}")
rows = [
    ["Component", "Baseline", "With nodes"],
    ["Sensors, poses, LiDAR, radar", "nuScenes suite", "same"],
    ["Camera link", "about 103 Mbit/s JPEG for 6 cameras [M]", "0.7 Mbit/s of boxes for all cameras [M]"],
    ["2D detection", "tensorrt_yolox on the central GPU", "int8 detector on each node"],
    ["Fusion, tracking, prediction, planning", "Autoware", "Autoware, unchanged"],
]
table(s, 0.6, 4.95, [4.0, 4.1, 4.1], rows, size=13, row_h=0.36)
notes(s, "Everything downstream of the rois{i} topic is untouched, so the CARLA baseline and the node setup can be "
         "compared end to end with the same fusion, tracker, prediction and planning.")

# ---------------- 6. interface contract ----------------
s = slide("The interface: what the node must deliver per frame", "4 · the contract")
rows = [
    ["rois{i} field (DetectedObjectsWithFeature)", "Filled from the node", "Why it matters"],
    ["header.stamp", "exposure time from a synchronised clock", "fusion matches ROIs to the LiDAR scan by time"],
    ["header.frame_id", "the camera's optical frame", "fusion projects LiDAR points with this TF"],
    ["feature.roi (x, y, w, h)", "box in full camera-image pixels", "existing camera_info stays valid"],
    ["object.classification", "label + probability, Autoware classes", "class-aware fusion and tracking"],
]
table(s, 0.6, 1.65, [4.1, 4.0, 4.1], rows, size=14, row_h=0.55)
textbox(s, 0.6, 4.6, 6.0, 2.0, [
    "**On the wire:** about 12 B per box; 0.7 Mbit/s for all cameras [M].",
    "**Bus:** 10BASE-T1S, 10 Mbit/s shared by up to 8 nodes [S] [10].",
    "**Central side:** one small adapter node per camera turns packets into rois{i}; "
    "no ROS stack needed on the MCU.",
], size=15, bullets=True)
textbox(s, 7.0, 4.6, 5.8, 2.0, [
    "**Several nodes per camera:** each maps its tile boxes into the shared camera image, the adapter "
    "merges them and runs cross-node NMS (duplicates 0.13 to 0.23 per object [M]).",
    "**Own sensor per node:** then each node needs its own camera_info and TF frame, "
    "and fusion needs one ROI input per node.",
], size=15, bullets=True)
legend_labels(s)
notes(s, "Message type and fields as used in M02_autoware_nuscenes_replay/docs/02_interfaces.md and our CARLA camera "
         "detector launch. Check in the 0.52 fusion launch how many ROI inputs it accepts if every node gets its "
         "own camera frame.")

# ---------------- 7. what runs on the node ----------------
s = slide("What runs on the node, inside one 33.3 ms frame", "5 · on the node")
steps = [
    ("1 Capture + ISP", "debayer, exposure,\nhardware pipe"),
    ("2 Resize / tile", "own tile to\n256x256"),
    ("3 int8 detector", "YOLOv8n or YOLOX-\nnano on the NPU"),
    ("4 NMS + remap", "boxes to full-\nimage pixels"),
    ("5 Pack + send", "stamp, class,\nabout 12 B/box"),
]
for i, (h, b) in enumerate(steps):
    x = 0.6 + i * 2.5
    chip(s, x, 1.7, 2.1, 1.15, h + "\n" + b, fill=AMBER_SOFT, outline=AMBER, size=14)
    if i < 4:
        arrow(s, x + 2.1, 2.27, x + 2.5, 2.27, color=AMBER)
cd = CategoryChartData()
cd.categories = ["STM32N6, YOLOv8n 256"]
cd.add_series("network (vendor) [S]", (23.8,))
cd.add_series("capture, resize, NMS, pack [A]", (5.0,))
cd.add_series("margin [D]", (4.5,))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED, Inches(0.6), Inches(3.2), Inches(7.4), Inches(2.0), cd)
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12)
ch.legend.font.color.rgb = MUTED
for ser, col in zip(ch.plots[0].series, (TEAL, AMBER, GREY_D)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
ch.plots[0].gap_width = 40
ch.plots[0].has_data_labels = True
dl = ch.plots[0].data_labels
dl.number_format = '0.0" ms"'
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.CENTER
dl.font.size = Pt(13)
dl.font.bold = True
dl.font.color.rgb = WHITE
va = ch.value_axis
va.maximum_scale = 33.3
va.minimum_scale = 0
va.has_major_gridlines = False
va.tick_labels.font.size = Pt(11)
va.tick_labels.font.color.rgb = MUTED
ch.category_axis.tick_labels.font.size = Pt(12)
ch.category_axis.tick_labels.font.color.rgb = MUTED
textbox(s, 8.4, 3.2, 4.4, 3.2, [
    "**Not on the node:** fusion, tracking, LiDAR, free space, traffic lights.",
    "**Optional extras that fit:** camera health checks (blocked lens, frozen image).",
    "**Does not fit together with the detector:** segmentation or depth in the same frame (36.0 ms [D]).",
], size=15, bullets=True)
legend_labels(s)
notes(s, "The 5 ms for capture, resize and post-processing is an assumption; vendor times are model-only. "
         "Step 4 is what makes the node output drop-in compatible with Autoware: boxes in full-image pixels "
         "with the camera's own camera_info.")

# ---------------- 8. device feasibility ----------------
s = slide("Can it actually run on a low-power MCU or MPU?", "6 · feasibility")
models = [("ST YOLO-LC v1 256", 2.9), ("YOLOX-nano 256", 9.42), ("YOLO26n 256", 20.99), ("YOLOv8n 256", 23.83),
          ("YOLO11n 256", 26.39), ("DeepLabv3 256 (seg.)", 26.58), ("YOLOv8n 320", 29.93),
          ("YOLOv8n-seg 256", 32.16), ("YOLOX-nano + DeepLabv3", 36.0), ("YOLOv8n 416", 54.67),
          ("FastDepth 256 (depth)", 75.01)]
cd = CategoryChartData()
cd.categories = [m for m, _ in models][::-1]
cd.add_series("ms", [v for _, v in models][::-1])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.55), Inches(7.0), Inches(4.95), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "STM32N6 network time, ms (ST model zoo, int8) [S]"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = INK
pl = ch.plots[0]
pl.gap_width = 45
pl.has_data_labels = True
pl.data_labels.font.size = Pt(11)
pl.data_labels.font.color.rgb = INK
pl.data_labels.number_format = "0.0"
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
for idx, v in enumerate([v for _, v in models][::-1]):
    pt = pl.series[0].points[idx]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = GREEN if v <= 28.3 else (AMBER if v <= 33.3 else RED)
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 80
va.major_gridlines.format.line.color.rgb = GREY
va.tick_labels.font.size = Pt(11)
va.tick_labels.font.color.rgb = MUTED
ch.category_axis.tick_labels.font.size = Pt(11)
ch.category_axis.tick_labels.font.color.rgb = INK
textbox(s, 0.6, 6.45, 7, 0.3, "Green: fits with 5 ms headroom (28.3 ms). Amber: fits the 33.3 ms frame only. "
                              "Red: does not fit.", size=11, color=MUTED, space=0)
rows = [
    ["Device", "Published timing", "Per frame"],
    ["STM32N6 MCU, 0.6 TOPS", "YOLOv8n 256: 23.8 ms [S]", "1 inference"],
    ["STM32N6 MCU", "YOLOX-nano 256: 9.4 ms [S]", "3 inferences"],
    [("NXP i.MX 93 MPU, Ethos-U65 0.5 TOPS", AMBER_SOFT), ("hand detection, 2 models: 19.9 ms [S] [11]", AMBER_SOFT),
     ("fits, 2 models", AMBER_SOFT)],
    ["NXP i.MX 8M Plus, 2.3 TOPS", "same pipeline: 41.1 ms [S] [11]", "over 33.3 ms"],
]
table(s, 7.85, 1.6, [1.95, 2.15, 0.9], rows, size=12, row_h=0.55)
textbox(s, 7.85, 4.5, 5.0, 2.1, [
    "**i.MX 93:** NXP publishes no YOLO timing for it. My i.MX 93 plan estimates YOLO11n at 256 px at 5 to 30 ms, "
    "scaled from the STM32N6 [D].",
    "All vendor times are model or demo only: **measure on a board first** [9].",
], size=14, bullets=True)
notes(s, "Device not chosen yet. STM32N6 is the MCU reference because ST publishes per-model timings. The NXP "
         "i.MX 93 is the MPU candidate (Linux on 2x Cortex-A55, Ethos-U65 behind a Cortex-M33, GbE with TSN). NXP's "
         "AN14272 shows the i.MX 93 faster than the 2.3 TOPS i.MX 8M Plus on the same 2-model vision pipeline "
         "(19.9 vs 41.1 ms) despite the lower TOPS.")

# ---------------- 8b. sources for the timings ----------------
s = slide("Source: the node timings, and why to re-measure", "evidence for feasibility")
_, _, zh = pic(s, SRC / "st_modelzoo_yolov8n_256.png", 0.6, 1.55, w=6.6, crop=(0.24, 0.33, 0.0, 0.235))
textbox(s, 0.6, 1.62 + zh, 6.6, 0.6, "ST model zoo, YOLOv8n README: 256x256 int8 on the STM32N6570-DK, "
                                     "23.83 ms, 41.9 inferences/s [7]", size=11, color=MUTED)
_, _, fh = pic(s, SRC / "st_forum_slower_than_reported.png", 7.55, 1.55, w=5.2, crop=(0.07, 0.30, 0.3, 0.24))
textbox(s, 7.55, 1.62 + fh, 5.2, 0.6, "ST community forum: a zoo model ran at 3.6 s per frame instead of the "
                                     "20 ms in its README [9]", size=11, color=MUTED)
textbox(s, 0.6, 4.75, 6.6, 1.8, [
    "The 23.8 ms that the whole node budget rests on is a **vendor figure**: model only, on ST's own board.",
    "The forum case shows how far a real deployment can drift (layers falling back to the CPU).",
    "So the first board task is an end-to-end timing of my own model.",
], size=14, bullets=True)
_, _, nh = pic(s, SRC / "nxp_an14272_imx93_timing.png", 7.55, 4.3, w=4.3)
textbox(s, 7.55, 4.32 + nh, 5.2, 0.3, "NXP AN14272, Table 3: i.MX 93 vs i.MX 8M Plus [11]", size=10, color=MUTED,
        space=0)
textbox(s, 0.6, 6.72, 12, 0.3, "Screenshots: GitHub STMicroelectronics/stm32ai-modelzoo (main), community.st.com and "
                               "NXP AN14272 Rev. 2.0, accessed 18 Nov 2026. Highlights added.", size=11, color=MUTED,
        space=0)
notes(s, "This is why every node timing in the deck carries the S label and 'verify on board'.")

# ---------------- 8c. pixels per degree ----------------
import math
PED_H = 1.75          # m, nuScenes pedestrian class mean (constants.yaml, MEASURED)
H50, H90 = 34.8, 59.1  # px box height for 50 % / 90 % of plateau recall, YOLO11n int8 node detector (E1, MEASURED)


def ped_deg(d):
    return math.degrees(2 * math.atan(PED_H / 2 / d))


def ped_range(ppd, px):
    return PED_H / 2 / math.tan(math.radians(px / ppd / 2))


s = slide("How many pixels per degree does a pedestrian need?", "7 · why not just downscale")
badge(s, "E1")
dists = [10, 15, 20, 25, 30, 35, 40, 45, 50]
cd = CategoryChartData()
cd.categories = [f"{d} m" for d in dists]
cd.add_series("needed for 50 % recall", [round(H50 / ped_deg(d), 1) for d in dists])
cd.add_series("needed for 90 % recall", [round(H90 / ped_deg(d), 1) for d in dists])
cd.add_series("1 node per camera (4.0)", [4.0] * len(dists))
cd.add_series("3 or 5 nodes per camera (11.9)", [11.9] * len(dists))
cd.add_series("full camera / 12 nodes (24.8)", [24.8] * len(dists))
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.5), Inches(1.5), Inches(7.4), Inches(5.0), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Pixels per degree vs pedestrian distance [D from M]"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(11)
styles = [(INK, 3, None), (INK, 3, 4), (RED, 2, 7), (AMBER, 2, 7), (TEAL, 2, 7)]
for ser, (col, wd, dash) in zip(ch.plots[0].series, styles):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(wd)
    if dash:
        ser.format.line.dash_style = dash
    ser.smooth = False
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 30
va.has_title = True
va.axis_title.text_frame.text = "px / deg"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11)
va.major_gridlines.format.line.color.rgb = GREY
va.tick_labels.font.size = Pt(11)
va.tick_labels.font.color.rgb = MUTED
ch.category_axis.tick_labels.font.size = Pt(11)
ch.category_axis.tick_labels.font.color.rgb = MUTED
rows = [["Layout per camera", "px/deg", "Ped. 50 %", "Ped. 90 %"]]
for name, ppd in [("1 node (= downscale to 256)", 256 / 64.6), ("3 or 5 nodes", 11.9), ("full camera / 12 nodes", 24.8)]:
    rows.append([name, f"{ppd:.1f}", f"{ped_range(ppd, H50):.0f} m", f"{ped_range(ppd, H90):.0f} m"])
table(s, 8.1, 1.55, [2.2, 0.75, 0.8, 0.8], rows, size=12, row_h=0.42)
textbox(s, 8.2, 3.45, 4.6, 3.1, [
    "Needed at the 50 km/h stopping distance of 24.4 m [A]: **8.5 px/deg** (50 %) or **14.4 px/deg** (90 %) [D].",
    "Downscaling the same camera to 256 px gives 4.0 px/deg: pedestrians only to about 11 m. **Not an option.**",
    "A 256 px node reaches 14.4 px/deg with a lens of 256 / 14.4 = 18 deg, so about 4 nodes per 65 deg camera, "
    "5 with overlap.",
], size=14, bullets=True, space=8)
textbox(s, 0.6, 6.55, 12.2, 0.35, "Pedestrian 1.75 m tall [M]; node detector YOLO11n int8 needs 34.8 px (50 %) and "
                                  "59.1 px (90 % of plateau recall) box height [M, E1]. Ranges by geometry [D].",
        size=11, color=MUTED, space=0)
notes(s, "Key slide for 'why not just run the same cameras at 256 px'. Detection depends on pixels on target. "
         "Required px/deg = needed box height in px / angular height of a pedestrian. The 24.4 m stopping "
         "distance is the requirement assumed in r1_requirement_layout.py (50 km/h).")

# ---------------- 9. how many nodes ----------------
s = slide("A 256 px node needs a narrow view: several nodes per camera", "7 · layout")
badge(s, "E1", "E5")
bins = ["0-10 m", "10-20 m", "20-30 m", "30-40 m", "40-50 m", "50+ m"]
series = [
    ("Central YOLO11n 1280 px", [0.716, 0.512, 0.351, 0.192, 0.091, 0.027], INK),
    ("1 node per camera", [0.643, 0.300, 0.070, 0.032, 0.015, 0.016], RED),
    ("3 nodes", [0.718, 0.509, 0.291, 0.160, 0.112, 0.045], GREY_D),
    ("5 nodes, 50 % overlap", [0.725, 0.517, 0.310, 0.167, 0.117, 0.056], AMBER),
    ("12 nodes", [0.672, 0.519, 0.352, 0.226, 0.168, 0.088], TEAL),
]
cd = CategoryChartData()
cd.categories = bins
for n, v, _ in series:
    cd.add_series(n, v)
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(1.55), Inches(7.6), Inches(4.9), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Pedestrian 2D recall by distance [M]"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(11)
for ser, (_, _, col) in zip(ch.plots[0].series, series):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(3 if col in (AMBER, INK) else 2)
    ser.smooth = False
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.rgb = col
    ser.marker.format.line.color.rgb = col
ch.plots[0].series[0].format.line.dash_style = 4
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 0.8
va.major_gridlines.format.line.color.rgb = GREY
va.tick_labels.font.size = Pt(11)
va.tick_labels.font.color.rgb = MUTED
ch.category_axis.tick_labels.font.size = Pt(11)
ch.category_axis.tick_labels.font.color.rgb = MUTED
textbox(s, 8.5, 1.6, 4.3, 4.9, [
    "Detection follows **pixels on target**, not pixels per sensor.",
    "One 256 px node per camera (4 px/deg) loses pedestrians beyond about 15 m. That equals a central "
    "computer gating on a downscaled stream.",
    "**5 nodes per camera** (11.9 px/deg, 50 % overlap) match the central detector: 0.35 vs 0.35 "
    "pedestrians, 0.58 vs 0.54 vehicles [M].",
    "So the nuScenes rig needs about 30 nodes for 6 cameras.",
], size=15, bullets=True, space=10)
legend_labels(s)
notes(s, "Measured with fusion/gating_check.py on 2,424 nuScenes camera images: YOLO11n int8 gate per node, then "
         "YOLO11n on 256 px crops (2x the object, at least 192 px), IoU 0.3. Absolute recall is low because the "
         "model is small and labels include occluded objects; compare the lines with each other.")

# ---------------- 9b. why five nodes, and what is not covered yet ----------------
s = slide("Five nodes per nuScenes camera came out best, so far", "7 · layout choice")
badge(s, "E1", "E2", "E5")
rows = [
    ["Layout per camera", "px/deg", "Overlap", "Recall ped.", "Recall veh.", "Central cost mean / p95"],
    ["Central detector, full image", "24.8", "", "0.35", "0.54", "1.00 / 1.00"],
    ["1 node", "4.0", "", "0.18", "0.43", "0.14 / 0.42"],
    ["3 nodes", "11.9", "0 %", "0.33", "0.56", "0.28 / 0.90"],
    [("5 nodes (chosen)", AMBER_SOFT), ("11.9", AMBER_SOFT), ("50 %", AMBER_SOFT), ("0.35", AMBER_SOFT),
     ("0.58", AMBER_SOFT), ("0.35 / 1.04", AMBER_SOFT)],
    ["12 nodes", "24.8", "", "0.37", "0.58", "0.51 / 1.74"],
]
table(s, 0.6, 1.55, [2.9, 0.85, 0.95, 1.15, 1.15, 1.9], rows, size=13, row_h=0.42)
textbox(s, 0.6, 4.2, 8.9, 2.4, [
    "**5 is the smallest count that matches the central detector** on both classes [M, E5].",
    "Why the overlap: without it 22 % of objects are cut by a tile seam and keep only 0.84 relative recall; "
    "adding nodes for overlap lifts overall relative recall 0.85, 0.94, 0.98 for 3, 4, 5 nodes [M, E1].",
    "12 nodes only add far range, at 2.4x the nodes and 1.5x the central crop cost [M].",
], size=14, bullets=True, space=8)
note = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.75), Inches(1.55), Inches(3.0), Inches(5.0))
note.adjustments[0] = 0.05
note.fill.solid()
note.fill.fore_color.rgb = AMBER_SOFT
note.line.fill.background()
textbox(s, 9.9, 1.65, 2.75, 4.85, [
    "**Not covered yet**",
    "**Body positions:** all nodes sit at the 6 roof camera poses. Low nodes on bumpers or mirrors see less "
    "over parked cars and get dirty together [E2].",
    "**Redundancy:** this is 1x coverage. Seeing every direction twice takes 34 instead of 18 nodes at "
    "50 km/h [E2, A].",
    "**Lens per sector:** forward needs range, sides need width; not equal tiles.",
    "**Near field:** a wide node per camera is still needed below 10 m [M].",
], size=12, space=6)
notes(s, "The 5-node result re-tiles each existing nuScenes camera image (gating_check.py layouts). It answers 'how "
         "many 256 px nodes replace one nuScenes camera', not 'where should nodes sit on the car'. The requirement-"
         "driven layout (r1_requirement_layout.py, requirements assumed) and the Monte Carlo simulator cover "
         "positions and failures at geometry level only.")

# ---------------- 9c. separate camera modules ----------------
s = slide("Our setup: separate small cameras, so far emulated as tiles", "7 · caveat")
badge(s, "E1", "E2", "E3")
textbox(s, 0.6, 1.5, 5.6, 0.35, "EMULATED IN THE STUDY", size=12, color=MUTED, bold=True, space=0)
chip(s, 0.6, 1.9, 2.3, 1.0, "1 nuScenes camera\n1600x900, 65 deg")
for k in range(5):
    chip(s, 3.35 + k * 0.6, 2.0, 0.52, 0.8, "256", fill=AMBER_SOFT, outline=AMBER, size=11)
arrow(s, 2.9, 2.4, 3.35, 2.4)
textbox(s, 0.6, 3.0, 5.6, 0.6, "5 tiles cut from one image, resized to 256 px: same viewpoint, same instant, same "
                               "calibration, same image quality.", size=13, color=MUTED)
textbox(s, 0.6, 3.85, 5.6, 0.35, "PLANNED SETUP", size=12, color=AMBER, bold=True, space=0)
for k in range(5):
    chip(s, 0.6 + k * 1.1, 4.25, 0.95, 1.0, f"node {k + 1}\nown lens", fill=AMBER_SOFT, outline=AMBER, size=11)
textbox(s, 0.6, 5.35, 5.6, 0.9, "5 modules, each its own lens, sensor, clock and pose. The pixels per degree per "
                                "node are the same, so the recall results carry over [D].", size=13, color=MUTED)
rows = [
    ["New with separate modules", "What we know so far"],
    ["Calibration per node", "1 deg yaw error costs 0.036 mAP in ROI fusion [M]"],
    ["Clock per node", "free-running 30 Hz: up to 0.46 m error at 50 km/h [D]; Autoware has per-camera "
                       "timestamp offsets [5]"],
    ["Different poses", "parallax at tile seams; duplicates already 0.13 to 0.23 per object when co-located [M]"],
    ["Cheap modules", "noise, exposure, low light: not tested"],
    ["Autoware ROI inputs", "fusion node takes any rois_number, warns above 8 [5]; stock launch files wire only "
                            "rois0 to rois8: own launch file, or group nodes per camera"],
]
table(s, 6.6, 1.55, [2.1, 4.05], rows, size=12, row_h=0.72)
notes(s, "The emulation equals ideal co-located narrow cameras. The detection results depend on pixels per degree, "
         "which the planned modules keep, so recall should carry over; what is new are the system effects listed "
         "here. The yaw sensitivity is from the fusion testbench (E3), the sync error from the analytic study (E2).")

# ---------------- 10. expected effect ----------------
s = slide("Expected effect: node ROIs keep most of the baseline", "8 · measured in the testbench")
badge(s, "E4")
for i, (num, lab, col) in enumerate([("72 %", "of baseline tracked mAP with\nnode ROIs + LiDAR points [M]", TEAL),
                                     ("29 %", "with object lists only, the\nnode decides too much [M]", RED),
                                     ("0.7", "Mbit/s for all camera nodes,\nvs 103 Mbit/s JPEG [M]", AMBER)]):
    x = 0.6 + i * 4.15
    textbox(s, x, 1.6, 3.9, 1.0, num, size=54, color=col, font=HEAD, bold=True, space=0)
    textbox(s, x, 2.65, 3.9, 0.9, lab, size=15, color=MUTED)
rows = [
    ["Design", "Link", "Tracked mAP", "Free space from", "Wrongly free"],
    ["B0 baseline: images to central YOLOX + LiDAR", "124 Mbit/s", "0.212", "LiDAR only", "5.7 %"],
    [("B1 node ROIs + LiDAR points (this proposal)", AMBER_SOFT), ("22 Mbit/s", AMBER_SOFT),
     ("0.152", AMBER_SOFT), ("LiDAR + node columns", AMBER_SOFT), ("16.1 %", AMBER_SOFT)],
    ["B2 object lists everywhere", "1.6 Mbit/s", "0.061", "LiDAR + node columns", "14.9 %"],
    ["B3 camera nodes + radar, no LiDAR", "1.2 Mbit/s", "0.062", "node columns only", "22.6 %"],
]
table(s, 0.6, 3.75, [4.9, 1.6, 1.6, 2.6, 1.45], rows, size=14, row_h=0.46)
textbox(s, 0.6, 6.1, 12.2, 0.55, "Wrongly free = share of object footprints the free-space map declares free. The "
                                 "extra error in B1 and B2 comes from the nodes' own free-space columns added in these "
                                 "bundles. With ROIs only, as proposed, free space stays the LiDAR grid of B0.",
        size=12, color=MUTED)
legend_labels(s)
notes(s, "Testbench: Autoware fusion reimplemented in Python, 404 nuScenes mini keyframes, classical LiDAR clustering; "
         "relative results. The objects in B0 and B1 use the same fusion; only the ROI source differs (central 1280 px "
         "detector vs 12 nodes per camera). Autoware's occupancy grid uses LiDAR only, so camera ROIs cannot change it.")

# ---------------- 10b. what the central computer ends up with ----------------
s = slide("What the central computer ends up with, per interface", "same keyframe, top view")
badge(s, "E3", "E4")
pic(s, FIG / "scenario_central_bev.png", 0.6, 1.5, h=5.1)
textbox(s, 8.25, 1.6, 4.5, 4.9, [
    "Top view, 80 m x 80 m, forward is up. Black outlines are labels; filled boxes are what reaches tracking.",
    "**Top middle (B1, this proposal):** node ROIs + LiDAR give the same frame recall as the baseline "
    "(0.55, 44 objects) [M].",
    "**Bottom middle (B2, object lists):** high recall but 340 reports and boxes metres off.",
    "**Bottom right (B3, no LiDAR):** the free space (green) runs through objects.",
], size=14, bullets=True, space=10)
notes(s, "Single frame only, to make the interfaces visible; the scored numbers are on the previous slide.")

# ---------------- 10c. computational scaling ----------------
GF_256, GF_1280 = 1.04, 14.96          # GFLOPs per YOLO11n inference (MEASURED)
GF_PER_MPX = GF_1280 / (1280 * 720 / 1e6)
ORIN_BUDGET = 275e3 * 0.30             # GFLOPs/s: Orin 64GB INT8 TOPS [18 in report] x 30 % utilisation (ASSUMED)
s = slide("Computational scaling: the central camera load stops growing", "9 · scaling")
badge(s, "E4")
cams = list(range(1, 15))
cd = CategoryChartData()
cd.categories = [str(n) for n in cams]
cd.add_series("central, 8 Mpx cameras at 30 Hz [D][A]", [round(n * 8 * GF_PER_MPX * 30) for n in cams])
cd.add_series("central, nuScenes cameras (1280 px, 12 Hz) [D]", [round(n * GF_1280 * 12) for n in cams])
cd.add_series("node ROIs: central camera DNN = 0", [0] * len(cams))
cd.add_series("one Orin at 30 % utilisation [S][A]", [round(ORIN_BUDGET)] * len(cams))
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.5), Inches(1.5), Inches(7.0), Inches(5.0), cd)
ch = gf.chart
ch.has_title = True
ch.chart_title.text_frame.text = "Central camera DNN load (GFLOPs/s) vs number of cameras"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(11)
for ser, (col, wd, dash) in zip(ch.plots[0].series, [(RED, 3, None), (INK, 3, None), (AMBER, 3.5, None),
                                                     (GREY_D, 2, 4)]):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(wd)
    if dash:
        ser.format.line.dash_style = dash
    ser.smooth = False
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 90000
va.major_gridlines.format.line.color.rgb = GREY
va.tick_labels.font.size = Pt(11)
va.tick_labels.font.color.rgb = MUTED
va.tick_labels.number_format = '#,##0'
va.tick_labels.number_format_is_linked = False
ch.category_axis.tick_labels.font.size = Pt(11)
ch.category_axis.tick_labels.font.color.rgb = MUTED
rows = [
    ["nuScenes rig", "Central cam. DNN", "On nodes", "Camera link"],
    ["Baseline, 6 cameras", "1,077 GFLOPs/s [D]", "0", "103 Mbit/s [M]"],
    [("30 ROI nodes", AMBER_SOFT), ("0", AMBER_SOFT), ("936 GFLOPs/s [D]", AMBER_SOFT), ("0.7 Mbit/s [M]", AMBER_SOFT)],
]
table(s, 7.75, 1.55, [1.55, 1.35, 1.15, 0.95], rows, size=11, row_h=0.5)
textbox(s, 7.75, 3.25, 5.0, 3.3, [
    "With ROI nodes the central computer runs **no camera DNN**, whatever the number of cameras. Central work "
    "follows the number of objects, not cameras x megapixels.",
    "14 cameras of 8 Mpx would need about 66 % of an Orin centrally [S][A].",
    "**Caveat:** the DNN work moves to the nodes, it does not disappear (936 vs 1,077 GFLOPs/s).",
], size=13, bullets=True, space=7)
textbox(s, 0.6, 6.55, 12.2, 0.4, "YOLO11n 1.04 GFLOPs at 256 px and 14.96 at 1280 px [M]; nodes at 30 Hz [A]; central "
                                 "cost linear in pixels [A]. Model: fusion/scaling.py.", size=11, color=MUTED, space=0)
notes(s, "Derived from measured per-inference GFLOPs. 30 nodes x 1.04 GFLOPs x 30 Hz = 936 GFLOPs/s on the nodes; "
         "6 x 14.96 x 12 Hz = 1,077 GFLOPs/s centrally today. Central fusion still projects LiDAR clusters into "
         "every camera input, which grows a little with the number of ROI inputs; not modelled here.")

# ---------------- 11. gate and crop ----------------
s = slide("Gate and crop: only worth it with high-resolution sensors", "10 · option")
badge(s, "E5")
chip(s, 0.6, 1.8, 2.6, 1.1, "gate nodes\n256 px detector", fill=AMBER_SOFT, outline=AMBER)
chip(s, 3.8, 1.8, 2.8, 1.1, "region manager\nmerge, rank, budget N", fill=AMBER_SOFT, outline=AMBER)
chip(s, 7.2, 1.8, 2.6, 1.1, "tensorrt_yolox\non crops only", fill=AMBER_SOFT, outline=AMBER)
chip(s, 10.4, 1.8, 2.35, 1.1, "fusion onward\nunchanged", fill=TEAL_SOFT)
arrow(s, 3.2, 2.35, 3.8, 2.35, color=AMBER, label="regions")
arrow(s, 6.6, 2.35, 7.2, 2.35, color=AMBER, label="crops")
arrow(s, 9.8, 2.35, 10.4, 2.35, label="rois{i}")
textbox(s, 0.6, 3.3, 6.1, 3.2, [
    "Node keeps its full sensor frame and sends a crop on request; the central detector runs on crops only.",
    "Measured on nuScenes (crops of the 1600x900 image): 0.35x the cost of one full-image pass on average, "
    "**1.04x at p95** (about 15 crops in busy frames) [M]. At this resolution: no saving when it matters.",
    "**In our setup** each node is its own small-FOV camera: there is no larger image to crop. Crops only add "
    "something if the node sensor has more pixels than its 256 px network uses.",
], size=14, bullets=True, space=8)
textbox(s, 7.0, 3.3, 5.8, 2.2, [
    "**Where it could pay:** high-resolution sensors (crop cost stays fixed, full image grows with Mpx) and a "
    "crop cap; Orin ISP 1.85 GPix/s [8] saturates at about 7 cameras of 8.3 MP at 30 Hz [D].",
    "Not measured: recall loss under a crop cap.",
], size=14, bullets=True)
pic(s, SRC / "orin_datasheet_isp.png", 7.0, 5.55, w=5.75, crop=(0.13, 0.43, 0.1, 0.38))
textbox(s, 7.0, 6.35, 5.75, 0.3, "NVIDIA Jetson AGX Orin data sheet, p. 12 [8], highlight added", size=10,
        color=MUTED, space=0)
legend_labels(s)
notes(s, "Cost = crops x 1.04 GFLOPs (YOLO11n at 256 px) / 14.96 GFLOPs (YOLO11n on the whole image at 1280 px), per "
         "image (gating_check.py). Mean 5.06 crops per image with 5 nodes per camera, about 15 at p95. Each detected "
         "object gets its own crop; overlapping crops are not merged and there is no cap in this measurement. More or "
         "better nodes find more objects, so they request more crops. Literature: no published system lets a "
         "per-camera MCU detector select regions for a central model (closest: RT-BEV, Panopticus).")

# ---------------- 12. literature in one slide ----------------
s = slide("Literature: why the node's job is to decide where to look", "10 · positioning")
rows = [
    ["Argument for smart nodes", "Status", "Evidence"],
    ["Raw link bandwidth", "No, drop", "Orin: 16 CSI lanes, 40 Gbps [8]"],
    ["Energy saving", "No, drop", "no measured comparison found"],
    ["Nodes are more accurate", "No, drop", "object lists reach 29 % of tracked mAP [M]"],
    ["Central ISP / input limits", "Yes, keep", "1.85 GPix/s ISP [8] vs 3.36 GPix/s for 14 x 8 Mpx x 30 Hz [D][A]"],
    ["Content-proportional central compute", "Yes, keep", "crops cover 20 % of the image, 51 % at p95 [M]"],
    ["Failure isolation", "Yes, keep", "no blind direction after one node failure, 2x overlap [M]"],
]
table(s, 0.6, 1.6, [4.0, 1.6, 6.6], rows, size=14, row_h=0.5, status_col=1)
textbox(s, 0.6, 5.3, 12.2, 1.2, [
    "Gap: ROI cascades [1], [2] and ROI selection in driving [3], [4] all select **inside** the central computer after "
    "full frames arrive. Not found: a per-camera MCU detector that selects regions, with central load measured "
    "against camera count. Search was partial.",
], size=14, bullets=True)
legend_labels(s)
notes(s, "Dead ends: bandwidth, energy, accuracy, feature-level split inference. Surviving: input limits, "
         "content-proportional compute, failure isolation.")

# ---------------- 13. plan ----------------
s = slide("Plan: measure the node, then plug it into the CARLA baseline", "11 · next weeks")
plan = [
    ("Board", "End-to-end latency at 256 and 192 px: capture, ISP, inference, NMS, transmit vs 33.3 ms"),
    ("Accuracy", "Vendor-quantised detector on the same nuScenes tiles vs the 34.8 px emulation curve"),
    ("Adapter", "Node packet to rois{i}: one ROS 2 node per camera, cross-node NMS, timestamps"),
    ("CARLA", "Emulated node detector in the CARLA baseline, same fusion; compare driving score with B0"),
    ("Crops", "PSRAM frame buffer and time per crop, only if gate and crop is chosen"),
]
for i, (h, b) in enumerate(plan):
    y = 1.65 + i * 0.98
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), Inches(y), Inches(0.62), Inches(0.62))
    c.fill.solid()
    c.fill.fore_color.rgb = TEAL
    c.line.fill.background()
    rich(c.text_frame.paragraphs[0], str(i + 1), size=16, color=WHITE, bold=True)
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    textbox(s, 1.45, y - 0.02, 2.0, 0.6, h, size=18, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, 3.4, y - 0.02, 9.4, 0.7, b, size=15, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Steps 1 and 2 decide the device. Step 4 is the end-to-end test: same Autoware after rois{i}.")

# ---------------- 14. decisions ----------------
s = slide("Decisions I need from you", "12 · discussion", dark=True)
qs = [
    "Is the 2D detection stage (rois{i}) the agreed edit point, with everything after it unchanged?",
    "May nodes send boxes only, or also masks and crops? Masks or crops change mAP by a factor 2 to 3 [M].",
    "Target device: STM32N6-class MCU only, or is an NXP i.MX 93-class MPU acceptable as a node?",
    "Which board can I measure on, and is 30 Hz a requirement or a target?",
    "Is LiDAR part of the target sensor set? Without it, node free space clears 23 % of object area [M].",
]
for i, q in enumerate(qs):
    y = 1.75 + i * 0.95
    textbox(s, 0.8, y, 0.8, 0.7, f"Q{i + 1}", size=22, color=AMBER, font=HEAD, bold=True)
    textbox(s, 1.6, y + 0.04, 11.0, 0.8, q, size=18, color=WHITE)
notes(s, "Q1 and Q3 decide the next month of work.")

# ---------------- 15. references ----------------
s = slide("References", "backup")
refs = [
    "[1] M. Gao et al., \"Dynamic zoom-in network for fast object detection in large images,\" in Proc. IEEE/CVF CVPR, 2018.",
    "[2] C. Thavamani et al., \"FOVEA: Foveated image magnification for autonomous navigation,\" in Proc. IEEE/CVF ICCV, 2021.",
    "[3] S. Liu, H. Lee and K. G. Shin, \"RT-BEV: Enhancing real-time BEV perception for autonomous vehicles,\" in Proc. IEEE RTSS, 2024.",
    "[4] Lee, Jung, Kim and Cha, \"Panopticus,\" in Proc. ACM MobiCom, 2024, arXiv:2410.01270.",
    "[5] Autoware Foundation, \"autoware.universe\" and \"autoware_launch,\" v0.52, GitHub (perception launch, image_projection_based_fusion).",
    "[6] H. Caesar et al., \"nuScenes: A multimodal dataset for autonomous driving,\" in Proc. IEEE/CVF CVPR, 2020.",
    "[7] STMicroelectronics, \"stm32ai-modelzoo,\" GitHub, object detection, segmentation and depth READMEs, accessed Nov. 2026.",
    "[8] NVIDIA, \"Jetson AGX Orin series data sheet,\" DS-10662-001 v1.5.",
    "[9] ST Community, \"Model inference on STM32N6570-DK much slower than reported (3.6 s vs 20 ms),\" forum thread.",
    "[10] Avnet, \"Will Ethernet cancel CAN?\" (10BASE-T1S), web article.",
    "[11] NXP Semiconductors, \"Computer vision with i.MX MPUs,\" Application Note AN14272, Rev. 2.0, Feb. 2025.",
    "Own sources: M03_offline_analysis/PROGRESS.md, report.md sections 9 and 11, research_notes/, M04_carla_autoware_baseline/docs/ARCHITECTURE.md.",
]
textbox(s, 0.6, 1.6, 12.2, 5.2, refs, size=13, space=5)

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
