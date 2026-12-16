#!/usr/bin/env python3
"""
devcloud_reports_yolo11n.py -- YOLO11n (ST person model, int8, 256 px) on the STM32N6570-DK from the ST Edge AI
Developer Cloud "reports" export, next to the ST model zoo value.

Purpose: M03 scripts/devcloud_summary.py reads the older "benchmark-results" export and identifies each model by the
         sha256 of the uploaded file. The newer "reports" export (columns Type, Labels, Date, Model, Board,
         Optimization, Use ST Neural-ART Accelerator, Frequency, Version, Inference time (ms), Inference per second,
         Flash / Code RAM (KB), RAM / Data RAM (KB), MACC, COS) has no sha256, so this script MATCHES THE MODEL BY ITS
         FILE NAME ONLY: the row whose Model is yolo11n_256_quant_pc_uf_od_coco-person-st.tflite. That the uploaded
         file is ST's zoo file of that name is ASSUMED (the local copy's sha256 is logged for reference, it cannot be
         compared with the upload). Selection: Board STM32N6570-DK, Optimization "-" and NPU setting "default". In this
         export the setting values ("default", "internal-memories-only--default") sit in the column "Use ST Neural-ART
         Accelerator", while "Optimization" holds "-" (only the "balanced" run fills it); exactly one row must match.
         Checks:
           - MACC of the board report against the graph counts of the same network: between the TFLite count of ST's
             person model (M03 model_comparison.csv, 0.506 G) and the ONNX count of the 80-class FP32 export
             (results/checks_size_ladder_profile.csv, 0.519 G), 0.001 G tolerance;
           - the same export also lists the 2026-11-26 runs of ST YOLOX-nano d033_w025 256 px (default setting); their
             mean latency must match the sha256-matched M03 results/devcloud_summary.csv within 0.01 ms, so the
             two export formats report the same numbers.
         The zoo values (26.39 ms, internal RAM 656, weights flash 2535.83; zoo commit 1423c78, ST Edge AI Core 4.0.0)
         are read from the YOLO11n row of M03 model_comparison.csv (SOURCED there), not typed in here.
Inputs:  M03 model_comparison/results/devcloud_2026-12-16/st-edge-ai-reports-*.csv, results/devcloud_summary.csv,
         model_comparison.csv, models/downloaded/zoo_2026-12-04/yolo11n_256_quant_pc_uf_od_coco-person-st.tflite
         (git-ignored, sha256 only); M06 results/checks_size_ladder_profile.csv.
Outputs: M03 model_comparison/results/devcloud_summary_yolo11n.csv (one row: latency, inf/s, RAM, flash, MACC, COS,
         tool version, date, the zoo values and the latency difference; MEASURED on the board by the author through
         the Developer Cloud, zoo values SOURCED). Read by report_figures_4_2.py. Printed table.
Usage:   M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/devcloud_reports_yolo11n.py   (CPU, seconds)
"""
import glob
import hashlib
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
REPO = os.path.dirname(STUDY)
MC = os.path.join(REPO, "M03_offline_analysis", "model_comparison")
RUNS = os.path.join(MC, "results", "devcloud_2026-12-16")
TFLITE = "yolo11n_256_quant_pc_uf_od_coco-person-st.tflite"
LOCAL = os.path.join(MC, "models", "downloaded", "zoo_2026-12-04", TFLITE)
BOARD, SETTING = "STM32N6570-DK", "default"
NPU_COL = [c for c in ("Use ST Neural-ART Accelerator™", "Use ST Neural-ART Accelerator")]
CROSS = ("st_yoloxn_d033_w025_256_int8.tflite", "2026-11-26", "ST YOLOX-nano d033_w025", 256)


def main():
    files = sorted(glob.glob(os.path.join(RUNS, "st-edge-ai-reports-*.csv")))
    if len(files) != 1:
        raise SystemExit(f"expected one reports CSV in {RUNS}, found {len(files)}")
    R = pd.read_csv(files[0], dtype=str, keep_default_na=False)
    npu = next((c for c in NPU_COL if c in R.columns), None)
    if npu is None:
        raise SystemExit(f"no 'Use ST Neural-ART Accelerator' column in {files[0]}")
    default = (R.Board == BOARD) & (R.Optimization == "-") & (R[npu] == SETTING)
    sel = R[default & (R.Model == TFLITE)]
    if len(sel) != 1:
        raise SystemExit(f"{len(sel)} rows for {TFLITE} on {BOARD} with setting '{SETTING}', expected 1")
    r = sel.iloc[0]

    # check 1: MACC against the graph counts of the same network
    mcomp = pd.read_csv(os.path.join(MC, "model_comparison.csv"))
    zoo = mcomp[mcomp.model.str.startswith("YOLO11n") & (mcomp.device == BOARD)].iloc[0]
    prof = pd.read_csv(os.path.join(STUDY, "results", "checks_size_ladder_profile.csv"))
    onnx_g = float(prof[(prof.detector == "YOLO11n FP32") & (prof.branch == "TOTAL")].GMACs.iloc[0])
    lo, hi = sorted((float(zoo.gmacs), onnx_g))
    macc_g = int(r.MACC) / 1e9
    assert lo - 0.001 <= macc_g <= hi + 0.001, f"MACC {macc_g:.4f} G outside the graph counts {lo:.3f} to {hi:.3f} G"

    # check 2: the reports export agrees with the sha256-matched benchmark export for the 2026-11-26 runs
    name, day, model, px = CROSS
    old = R[default & (R.Model == name) & R.Date.str.startswith(day)]
    ref = pd.read_csv(os.path.join(MC, "results", "devcloud_summary.csv"))
    ref = ref[(ref.model == model) & (ref.input_px == px)].iloc[0]
    mean_ms = old["Inference time (ms)"].astype(float).mean()
    assert len(old) == int(ref.n_runs) and abs(mean_ms - ref.duration_ms_mean) < 0.01, \
        f"reports export {len(old)} runs, {mean_ms:.3f} ms; devcloud_summary.csv {ref.n_runs} runs, {ref.duration_ms_mean} ms"

    ms = float(r["Inference time (ms)"])
    sha = None
    if os.path.exists(LOCAL):
        with open(LOCAL, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    out = pd.DataFrame([dict(
        model="YOLO11n person (ST zoo tflite)", input_px=256, tflite=TFLITE, matched_by="file name (no sha256 in export)",
        local_tflite_sha256=sha, board=BOARD, npu_setting=SETTING, date=r.Date, tool_version=r.Version,
        duration_ms_mean=round(ms, 3), n_runs=1, inf_per_s=round(float(r["Inference per second (inf/s)"]), 2),
        flash_code_ram_kb=float(r["Flash / Code RAM (KB)"]), ram_data_ram_kb=float(r["RAM / Data RAM (KB)"]),
        macc_g=round(macc_g, 4), cos=round(float(r.COS), 6), zoo_ms=float(zoo.latency_ms),
        latency_vs_zoo_pct=round((ms / float(zoo.latency_ms) - 1) * 100, 1), zoo_internal_ram=float(zoo.ram_kib),
        zoo_weights_flash=float(zoo.weights_flash_kib), zoo_source="model_comparison.csv YOLO11n row (zoo commit "
        "1423c78, ST Edge AI Core 4.0.0)", source=os.path.relpath(files[0], MC).replace("\\", "/"),
        label="MEASURED (Developer Cloud, author's run); zoo values SOURCED")])
    path = os.path.join(MC, "results", "devcloud_summary_yolo11n.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    print(out.T.to_string(header=False))
    print(f"checks passed: MACC {macc_g:.4f} G in [{lo:.3f}, {hi:.3f}]; reports export reproduces devcloud_summary.csv "
          f"({mean_ms:.3f} ms over {len(old)} runs)")
    print("wrote", path)


if __name__ == "__main__":
    main()
