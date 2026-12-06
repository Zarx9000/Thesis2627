"""Excel workbook of the STM32N6 vs Autoware detector comparison: an overview table (size, latency) and three charts.

Purpose : the preliminary comparison as a spreadsheet (size, latency, pedestrian recall), with a separate
          "Source" and "How it was obtained" column. The Jetson rows are left out on purpose.
Inputs  : ../model_comparison.csv                (sizes, Autoware latency, ST zoo latencies)
          ../results/devcloud_summary.csv        (own STM32N6570-DK Developer Cloud runs)
          M06 results/zoo_summary.csv            (node model recall)
          M06 results/baseline_recall_vs_distance.csv (Autoware recall per distance bin)
Output  : ../results/model_comparison.xlsx
Usage   : python M03_offline_analysis/model_comparison/scripts/make_excel.py   (needs openpyxl)
"""
import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Alignment, Font, PatternFill

HERE = Path(__file__).resolve().parent.parent
M06 = HERE.parent.parent / "M06_node_perception_model" / "results"
OUT = HERE / "results" / "model_comparison.xlsx"


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


MODELS = read(HERE / "model_comparison.csv")
BOARD = read(HERE / "results" / "devcloud_summary.csv")
ZOO = read(M06 / "zoo_summary.csv")
BASE = read(M06 / "baseline_recall_vs_distance.csv")


def row(group, model_start, input_px):
    """The one row of model_comparison.csv with this group, model name start and input size."""
    hits = [r for r in MODELS
            if r["group"] == group and r["model"].startswith(model_start) and r["input_px"] == input_px]
    assert len(hits) == 1, (group, model_start, input_px, len(hits))
    return hits[0]


def board(model, input_px):
    """Own board run: (mean latency in ms, number of runs, ST zoo latency)."""
    r = next(r for r in BOARD if r["model"] == model and r["input_px"] == str(input_px))
    return round(float(r["duration_ms_mean"]), 2), int(r["n_runs"]), float(r["zoo_ms"])


def node_recall(model_start, size, tiling):
    """Node pedestrian recall 0 to 50 m at the equal false-positive threshold."""
    hits = [r for r in ZOO
            if r["model"].startswith(model_start) and r["size"] == str(size) and r["tiling"] == tiling]
    # one row per fixed score, all with the same equal false-positive recall; the ST model in M06 is d033_w025
    values = {(r["model"], r["recall_at_autoware_fp"]) for r in hits}
    assert len(values) == 1, (model_start, size, tiling, values)
    return round(float(values.pop()[1]), 2)


def autoware_recall():
    """Autoware pedestrian recall 0 to 50 m: distance bins up to 50 m, weighted by their number of labels."""
    bins = [r for r in BASE if r["group"] == "person" and r["iou"] == "0.3"
            and r["dist_bin"] in ("(0, 10]", "(10, 20]", "(20, 30]", "(30, 40]", "(40, 50]")]
    assert len(bins) == 5
    column = "Autoware YOLOX-s+ 960 px (FP32)"
    return round(sum(int(r["n"]) * float(r[column]) for r in bins) / sum(int(r["n"]) for r in bins), 2)


# Short label used in this script -> model name as on GitHub (ST model zoo folders, Autoware model files).
GITHUB_NAMES = (("YOLOX-s+", "yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls"),
                ("YOLOX-tiny", "yolox-tiny"),
                ("ST YOLOX-nano d033", "st_yoloxn_d033_w025"),
                ("ST YOLOX-nano d050", "st_yoloxn_d050_w040"),
                ("YOLO26n", "yolo26n"),
                ("YOLOv8n", "yolov8n"),
                ("YOLO11n", "yolov11n"))


def github_name(label):
    for short, full in GITHUB_NAMES:
        label = label.replace(short, full)
    return label


def write_table(ws, headers, rows, widths):
    rows = [[github_name(r[0])] + r[1:] for r in rows]
    ws.append(headers)
    for r in rows:
        ws.append(r)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="D9E1F2")
    for line in ws.iter_rows(min_row=1, max_row=len(rows) + 1):
        for cell in line:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for i, width in enumerate(widths):
        ws.column_dimensions["ABCDEFGHIJKLM"[i]].width = width


def bar_chart(ws, title, axis_title, label_col, value_cols, n_rows, anchor, number_format):
    """Horizontal bars: one category per table row, one series per value column."""
    chart = BarChart()
    chart.type = "bar"
    chart.varyColors = False
    chart.title = title
    chart.y_axis.title = axis_title
    chart.title.overlay = False
    chart.y_axis.title.overlay = False
    for col in value_cols:
        chart.add_data(Reference(ws, min_col=col, min_row=1, max_row=n_rows + 1), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=label_col, min_row=2, max_row=n_rows + 1))
    chart.x_axis.scaling.orientation = "maxMin"   # first table row on top
    chart.y_axis.crosses = "max"                  # keeps the value axis at the bottom
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.y_axis.majorGridlines = None
    chart.dataLabels = DataLabelList()
    chart.dataLabels.showVal = True
    for flag in ("showSerName", "showCatName", "showLegendKey"):
        setattr(chart.dataLabels, flag, False)
    chart.dataLabels.numFmt = number_format
    if len(value_cols) == 1:
        chart.legend = None
    else:
        chart.legend.position = "b"
        chart.legend.overlay = False
    chart.width = 24
    chart.height = 11
    ws.add_chart(chart, anchor)


wb = Workbook()

# Sheet 1: latency
ws = wb.active
ws.title = "Latency"
aw = row("autoware", "YOLOX-s+ opt seg16cls", "960")
latency = [["Autoware YOLOX-s+ 960, RTX 3060 (end to end)", "RTX 3060 Laptop, TensorRT int8",
            float(aw["latency_ms"]), 33.3, "Measured",
            "nuScenes replay (scene-0061, about 11.5 Hz per camera), 6 cameras sharing the GPU; from image capture to 2D "
            "detections, not network only"]]
zoo_how = "ST model zoo benchmark, network only [1]"
latency.append(["ST YOLOX-nano d033 192, STM32N6", "STM32N6570-DK NPU, int8",
                float(row("n6", "ST YOLOX-nano d033", "192")["latency_ms"]), 33.3, "Sourced [1]", zoo_how])
for label, model, px in (("ST YOLOX-nano d033 256, STM32N6", "ST YOLOX-nano d033_w025", 256),
                         ("ST YOLOX-nano d033 320, STM32N6", "ST YOLOX-nano d033_w025", 320),
                         ("ST YOLOX-nano d050 256, STM32N6", "ST YOLOX-nano d050_w040", 256)):
    ms, runs, zoo_ms = board(model, px)
    latency.append([label, "STM32N6570-DK NPU, int8", ms, 33.3, "Measured",
                    f"ST Edge AI Developer Cloud, 26 Nov, {runs} run(s), network only (ST zoo: {zoo_ms:.2f} ms)"])
for label, start in (("YOLO26n 256, STM32N6", "YOLO26n"), ("YOLOv8n 256, STM32N6", "YOLOv8n"),
                     ("YOLO11n 256, STM32N6", "YOLO11n")):
    latency.append([label, "STM32N6570-DK NPU, int8", float(row("n6", start, "256")["latency_ms"]), 33.3,
                    "Sourced [1]", zoo_how])
latency = [[r[0], r[1], r[2], r[4], r[5]] for r in latency]
latency.append(["Frame budget at 30 fps", "", 33.3, "Assumed", "1000 ms / 30"])
write_table(ws, ["Model", "Device, precision", "Latency (ms)", "Source", "How it was obtained"], latency,
            [46, 30, 14, 14, 70])
bar_chart(ws, "Latency per frame (Autoware: end to end; STM32N6: network only)", "ms", 1, [3], len(latency),
          "A14", "0.00")

# Sheet 2: pedestrian recall
ws = wb.create_sheet("Pedestrian recall")
emu = "onnxruntime int8 emulation on a laptop, not fine-tuned"
recall = [["Autoware YOLOX-s+ 960 (full image)", autoware_recall(), None, None, "Autoware's own data (not public), 8 classes", "Measured",
           "onnxruntime FP32 on a laptop, score above 0.35; not the deployed TensorRT int8 engine (difference not measured)"]]
for px in (192, 256, 320):
    recall.append([f"ST YOLOX-nano d033 {px}", None, node_recall("ST YOLOX-nano", px, "n1"),
                   node_recall("ST YOLOX-nano", px, "n3_o50"), "COCO person", "Measured", emu + ", ST's export"])
recall.append(["YOLO11n 256", None, node_recall("YOLO11n", 256, "n1"), node_recall("YOLO11n", 256, "n3_o50"),
               "COCO 80 classes (person output scored)", "Measured",
               emu + ", own quantisation of the Ultralytics model (not the ST file behind the latency)"])
write_table(ws, ["Model", "Autoware, full image", "1 node per camera", "5 nodes per camera", "Trained on", "Source",
                 "How it was obtained"], recall, [36, 20, 18, 20, 24, 12, 70])
ws.append([])
ws.append(["nuScenes mini, 2,424 camera images, IoU 0.3, visibility 2 or higher, pedestrians 0 to 50 m. Node "
           "thresholds allow at most Autoware's 0.46 false positives per image, chosen on the same frames. Not "
           "measured on the board."])
for note in ("Nodes are emulated as tiles cut from the nuScenes camera images (5 nodes per camera, each a third of the "
             "view, 50 % overlap, boxes merged centrally).",
             "Pilot result: 9 scenes with labelled pedestrians, wide intervals (Autoware minus YOLO11n at 5 nodes: "
             "+0.19, 95 % interval 0.12 to 0.23)."):
    ws.append([note])
bar_chart(ws, "Pedestrian recall, 0 to 50 m", "recall", 1, [2, 3, 4], len(recall), "A15", "0.00")

# Sheet 3: model size
ws = wb.create_sheet("Model size")
graph = "Counted from the ONNX graph with onnx_profile.py"
size = []
qdq = graph + ", ST's int8 QDQ export"
person = "1, person (COCO)"
for label, classes, r, how in (
        ("Autoware YOLOX-s+ 960, det + seg", "8 detection + 16 segmentation (TIER IV)", aw, graph),
        ("Autoware YOLOX-s+ 960, detection part", "8 (TIER IV)",
         row("autoware", "YOLOX-s+ opt (detection part only)", "960"), graph + ", backbone and detection head"),
        ("Autoware YOLOX-tiny 960 x 608", "not checked", row("autoware", "YOLOX-tiny", "960x608"), graph),
        ("ST YOLOX-nano d033 192", person, row("n6", "ST YOLOX-nano d033", "192"), qdq),
        ("ST YOLOX-nano d033 256", person, row("n6", "ST YOLOX-nano d033", "256"), graph + ", ST's W4A8 export"),
        ("ST YOLOX-nano d033 320", person, row("n6", "ST YOLOX-nano d033", "320"), qdq),
        ("ST YOLOX-nano d050 256", person, row("n6", "ST YOLOX-nano d050", "256"), qdq),
        ("YOLO26n 256", person, row("n6", "YOLO26n", "256"), graph + ", ST's person-only int8 export"),
        ("YOLOv8n 256", person, row("n6", "YOLOv8n", "256"), graph + ", ST's person-only int8 export"),
        ("YOLO11n 256", person, row("n6", "YOLO11n", "256"),
         "Counted from ST's person-only TFLite file with tflite_profile.py (same counting rule)")):
    size.append([label, classes, float(r["params_M"]), float(r["gmacs"]), "Measured", how])
write_table(ws, ["Model", "Classes (training data)", "Params (M)", "GMACs per frame", "Source",
                 "How it was obtained"], size, [40, 40, 12, 16, 12, 70])
ws.append([])
ws.append(["Counts are graph counts of Conv, ConvTranspose, MatMul and Gemm, not measurements on the board."])
bar_chart(ws, "Compute per frame", "GMACs", 1, [4], len(size), "A15", "0.00")

# First sheet: size and latency in one table. Recall is a separate test and stays on its own sheet.
ws = wb.create_sheet("Overview", 0)
lat = {r[0]: r for r in latency}
siz = {r[0]: r for r in size}
# (model, input, size row, latency row); None = that quantity is missing for this model
keys = [
    ("Autoware YOLOX-s+ (default, det + seg)", "960 x 960", "Autoware YOLOX-s+ 960, det + seg",
     "Autoware YOLOX-s+ 960, RTX 3060 (end to end)"),
    ("Autoware YOLOX-s+ (detection part only)", "960 x 960", "Autoware YOLOX-s+ 960, detection part", None),
    ("Autoware YOLOX-tiny", "960 x 608", "Autoware YOLOX-tiny 960 x 608", None),
    ("ST YOLOX-nano d033", "192 x 192", "ST YOLOX-nano d033 192", "ST YOLOX-nano d033 192, STM32N6"),
    ("ST YOLOX-nano d033", "256 x 256", "ST YOLOX-nano d033 256", "ST YOLOX-nano d033 256, STM32N6"),
    ("ST YOLOX-nano d033", "320 x 320", "ST YOLOX-nano d033 320", "ST YOLOX-nano d033 320, STM32N6"),
    ("ST YOLOX-nano d050", "256 x 256", "ST YOLOX-nano d050 256", "ST YOLOX-nano d050 256, STM32N6"),
    ("YOLO26n", "256 x 256", "YOLO26n 256", "YOLO26n 256, STM32N6"),
    ("YOLOv8n", "256 x 256", "YOLOv8n 256", "YOLOv8n 256, STM32N6"),
    ("YOLO11n", "256 x 256", "YOLO11n 256", "YOLO11n 256, STM32N6"),
]
overview = []
for model, px, s, l in keys:
    classes = siz[s][1] if s else "1, person (COCO)"
    params, gmacs, size_source = (siz[s][2], siz[s][3], siz[s][4]) if s else ("not yet profiled",) * 2 + ("",)
    device, ms, ms_source = (lat[l][1], lat[l][2], lat[l][3]) if l else ("", "not measured", "")
    how = [f"{name}: {table[key][column]}." for name, table, key, column in
           (("Size", siz, s, 5), ("Latency", lat, l, 4)) if key]
    overview.append([model, px, classes, params, gmacs, size_source, device, ms, ms_source, "\n".join(how)])
write_table(ws, ["Model", "Input (px)", "Classes (training data)", "Params (M)", "GMACs per frame", "Size source",
                 "Device, precision", "Latency (ms)", "Latency source", "How it was obtained"], overview,
            [38, 11, 22, 12, 12, 11, 22, 12, 12, 70])
ws.append([])
for note in ("Latency budget: 33.3 ms per frame (assumed target of 30 fps).",
             "Autoware and STM32N6 latencies differ in scope and are not directly comparable.",
             "The STM32N6 is a candidate node device; the node MCU/MPU is not chosen.",
             "Size and latency of the STM32N6 models are for person-only files; no 80-class results on this sheet.",
             "Pedestrian recall is a separate test: see the Pedestrian recall sheet.",
             "[1] see the References sheet."):
    ws.append([note])
wb.active = 0

ws = wb.create_sheet("References")
ws.column_dimensions["A"].width = 110
ws.append(['[1] STMicroelectronics, "STM32 model zoo," GitHub, commit 1423c78, Apr. 2026, object_detection/{st_yoloxn, yolo26n, yolov8n, yolov11n}/README.md (accessed Nov. 29, 2026; yolo26n Dec. 4, 2026). [Online]. Available: '
           "https://github.com/STMicroelectronics/stm32ai-modelzoo"])
ws["A1"].alignment = Alignment(wrap_text=True)

for sheet in wb.worksheets:
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToHeight = 0
    sheet.sheet_properties.pageSetUpPr.fitToPage = True

wb.save(OUT)
for name, table in (("overview", overview), ("latency", latency), ("recall", recall), ("size", size)):
    print(name)
    for r in table:
        print("  ", r[:4])
print("wrote", OUT.name)
