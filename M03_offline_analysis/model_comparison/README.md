# Model comparison: STM32N6 detectors vs Autoware's camera detector

Answers the supervisor remark of 29 Nov 2026 (M. Rusci): "a table of models tested on the STM32N6 vs. the ones that
run with Autoware so to have a preliminary assessment". Scope: camera 2D object detectors (the part an edge node
replaces). Deadline: progress report of Fri 4 Dec 2026. Frame budget 33.3 ms (30 fps).

Part of M03, the offline analysis (hardware capability table, interim report tests P1 and P4). Log: `../PROGRESS.md`.
The STM32N6 is a candidate node device (promotor's request), not the chosen node MCU/MPU.

## Files

| File | Content |
|---|---|
| `model_comparison.csv` | raw data, one row per model / input size / device; every number carries a label column |
| `model_comparison.md` | formatted table, conclusion bullets, IEEE references (draft) |
| `scripts/onnx_profile.py` | params and MACs from an ONNX graph, split per output branch (e.g. detection vs segmentation head) |
| `scripts/make_figures.py` | Table 1 and the GMACs-vs-latency chart as PNG and PDF in `figures/`, from `model_comparison.csv` and `results/onnx_profile.csv` |
| `scripts/tflite_profile.py` | params and MACs of a `.tflite` model, same counting rule as `onnx_profile.py` (needs the `tflite` package); its MACs equal the ONNX counts on four ST models (2026-12-04), params 1 to 3.5 % lower |
| `scripts/make_excel.py` | `results/model_comparison.xlsx`: an overview table of size and latency, then latency, pedestrian recall (kept separate) and model size with a chart each, without the Jetson rows (author's choice 2026-12-04: Japanese company slides) |
| `scripts/ort_cpu_timing.py` | Autoware's YOLOX and CenterPoint (and two small detectors) timed on the CPU with onnxruntime; writes `results/ort_cpu_timing.csv` |
| `results/autoware_cuda_packages_2026-11-29.txt` | Autoware Universe packages that declare a CUDA / TensorRT dependency, with the search command |
| `scripts/make_bridge_onnx.py` | Autoware YOLOX-s+ cut to detection only, input set to 256 / 320 px, checked with onnxruntime |
| `results/onnx_profile.csv` | output of `onnx_profile.py` (MEASURED graph counts) |
| `scripts/devcloud_summary.py` | the author's ST Edge AI Developer Cloud benchmark CSVs (STM32N6570-DK) per model, matched to the tflite file by sha256, next to the zoo values; writes `results/devcloud_summary.csv` |
| `results/devcloud_summary.csv` | output of `devcloud_summary.py`: latency, cycles, clock and memory per model next to the zoo values (MEASURED / DERIVED) |
| `results/devcloud_summary_yolo11n.csv` | YOLO11n (ST person tflite, 256 px) on the STM32N6570-DK from the 2026-12-16 Developer Cloud "reports" export (`results/devcloud_2026-12-16/`), matched by file name (that export has no sha256), next to the zoo value; written by `M06_node_perception_model/checks/devcloud_reports_yolo11n.py` |
| `results/devcloud_2026-11-26/` | the benchmark CSVs as downloaded from the Developer Cloud on 2026-11-26 (MEASURED; exports overlap, 5 unique runs) |
| `results/st_yoloxn_readme_excerpt_1423c78.md`, `results/yolov11n_readme_excerpt_1423c78.md`, `results/yolov8n_readme_excerpt_1423c78.md` | verbatim rows of the ST model zoo READMEs (commit 1423c78) behind the "checked" zoo values |
| `models/` | generated ONNX files (git-ignored; rebuild with `make_bridge_onnx.py`) |
| `models/downloaded/` | third-party models for profiling (git-ignored): Autoware `yolox-tiny.onnx` (URL and sha256 in Autoware `ansible/roles/artifacts/tasks/main.yaml`), ST `st_yoloxn_d033_w025_256` int8 TFLite and W4A8 QDQ ONNX (zoo commit 1423c78) |

Reproduce (repository root, `M03_offline_analysis/.venv`, CPU only, under 1 min):

```
python M03_offline_analysis/model_comparison/scripts/make_bridge_onnx.py --sizes 256 320
python M03_offline_analysis/model_comparison/scripts/onnx_profile.py \
    M02_autoware_nuscenes_replay/data/ml_models/tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx \
    --size 960 --csv M03_offline_analysis/model_comparison/results/onnx_profile.csv
python M03_offline_analysis/model_comparison/scripts/onnx_profile.py \
    M03_offline_analysis/model_comparison/models/downloaded/yolox-tiny.onnx [--size 256 | 224 | 192] \
    --csv M03_offline_analysis/model_comparison/results/onnx_profile.csv
python M03_offline_analysis/model_comparison/scripts/onnx_profile.py \
    M03_offline_analysis/model_comparison/models/downloaded/st_yoloxn_d033_w025_256_qdq.onnx \
    --csv M03_offline_analysis/model_comparison/results/onnx_profile.csv
python M03_offline_analysis/model_comparison/scripts/onnx_profile.py \
    M03_offline_analysis/data/weights/yolo11n.onnx --size 256 \
    --csv M03_offline_analysis/model_comparison/results/onnx_profile.csv
```

The YOLO11n counter check uses the same command with `--size 640`.

Profiles added on 2026-12-04 (`onnx_profile.py`, rows in `results/onnx_profile.csv`): the `st_yoloxn_d033_w025`
192 / 256 / 320 `qdq_int8.onnx` files (M06 `data/models/st_zoo/`); in `models/downloaded/zoo_2026-12-04/` the
`st_yoloxn_d050_w040_256_qdq_int8.onnx` (zoo commit 1423c78, sha256 equal to its LFS pointer) and
`yolo26_256_qdq_int8_od_coco-person-st.onnx` (stm32-hotspot/ultralytics, main, sha256 8e319775...); and an
Ultralytics `yolov8n.onnx` export in `../data/weights/`, profiled with `--size 256` (80 classes; not used in the
workbook, which takes the person-only `yolov8_256_qdq_int8_od_coco-person.onnx` from stm32-hotspot, sha256
f2a35b0b...).

Board runs (needs the three git-ignored `models/downloaded/st_yoloxn_*_int8.tflite` from the ST zoo, commit 1423c78):

```
python M03_offline_analysis/model_comparison/scripts/devcloud_summary.py
```

## Status (2026-11-30)

| Step | State |
|---|---|
| 1. Autoware numbers | default model, launch chain, precision and preprocessing verified in source; params/MACs MEASURED at 960/640/320/256. `yolox-tiny.onnx` downloaded (sha256 verified) and profiled: fixed input 960x608, 5.21 M params, 10.73 GMACs; graph counts at 256 / 224 / 192 px: 1.20 / 0.92 / 0.68 GMACs. Not pursued for 4 Dec (promotor-style review 2026-11-29): `yolox-sPlus-T4-960x960-pseudo-finetune.onnx`, YOLOX-tiny training data |
| 2. ST numbers | ST YOLOX-nano rows (d033 192 to 416 px, d050 256 px) checked against the `st_yoloxn` README at zoo commit 1423c78 (ST Edge AI Core 4.0.0, 2026-11-29): all values match; README rows saved in `results/st_yoloxn_readme_excerpt_1423c78.md`; d033 256 profiled (0.92 M params, 0.196 GMACs). YOLO11n and YOLOv8n also checked against their READMEs (same commit; excerpts `results/yolov11n_readme_excerpt_1423c78.md`, `results/yolov8n_readme_excerpt_1423c78.md`): all values match, YOLO11n memory added (656 KiB RAM, 2535.83 KiB weights flash); the 35.6 ms YOLOv8n figure in another research note is not in the README. YOLO26n and YOLO-LC still via `../research_notes/Node device throughput/node_device_throughput.md` (stated as a limitation; the message does not depend on them); MACs of the other zoo models not profiled (not needed for the message); the author's own Developer Cloud runs (2026-11-26: 9.70 / 13.51 / 20.13 ms, 0.1 to 3.0 % above the zoo, MEASURED) are in `results/devcloud_summary.csv` and note e of `model_comparison.md`; the GMAC/s and Resize share of the week-8 logbook came from the unsaved web report |
| 3. Autoware on its own hardware | 2026-11-30: Autoware's detector compared on Jetson boards (Orin computers are listed as Autoware-tested), not on the N6. YOLOX-S+-Opt (matches the detection part in params and GMACs within 0.7 %, same network not confirmed; 14.8 M params, 102.9 GFLOPS) int8 at 960 x 960: Xavier GPU 10.05 ms, Xavier DLA 31.17 ms, Orin about 4.1 ms (GPU) and 11.69 ms (DLA), network only ASSUMED, SOURCED from a TIER IV talk (2023); Orin GPU/DLA mapping still to verify on slide 50. Rows `jetson` in `model_comparison.csv`, note j. No source found for Orin Nano / Orin NX. The former bridge test (Autoware weights on the N6) is dropped: estimates stay in the CSV (group `bridge`) and in note c; `make_bridge_onnx.py` is kept |
| 4. Same-data accuracy | pedestrians only, done in M06 (2026-11-30): Autoware YOLOX-s+ vs ST YOLOX-nano and YOLO11n int8 on the same nuScenes mini frames (`../../M06_node_perception_model/PROGRESS.md`); 8-class comparison after fine-tuning (semester 2) |
| 5. Write-up | draft in `model_comparison.md` |

## Findings so far

- Default Autoware camera detector, verified in source: `object_recognition_camera_lidar_radar.launch.xml` sets
  `camera_2d_detector/model_path` to `yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx` [2], included through
  `camera_2d_detector.launch.xml` -> `yolox.launch.xml`, which loads `yolox_s_plus_opt.param.yaml` [1].
- **Precision is int8 on the GPU, not FP16**: `precision: "int8"`, `calibration_algorithm: "Entropy"` in
  `yolox_s_plus_opt.param.yaml` [1]. Only `yolox_tiny.param.yaml` uses fp16. The comparison is therefore int8 NPU vs
  int8 TensorRT GPU for the default model.
- Input 960x960 is fixed in the ONNX graph (MEASURED) and the preprocessing letterboxes with
  `scale = min(960/W, 960/H)` (`tensorrt_yolox.cpp` line 285 [1]): 1600x900 nuScenes becomes 960x540.
- The model also has a 16-class semantic segmentation head on the same backbone. Totals at 960 px: 15.52 M params,
  60.60 GMACs; detection part only: 14.82 M params, 51.07 GMACs (MEASURED, `onnx_profile.py`).
- The graph is resolution-agnostic (all Resize ops use scale factors, Reshapes use -1, the grid decode is in C++), so
  the same weights run at 256 or 320 px without retraining. Ops: Conv, Relu, Add, Concat, Resize (nearest),
  Reshape, Transpose, Sigmoid. Detection-only at 256 px: 3.63 GMACs; at 320 px: 5.67 GMACs (MEASURED on the built
  ONNX files, `results/onnx_profile.csv`). Checked in FP32 with onnxruntime only; accuracy at 256 px is unknown.
- Autoware's weights on the N6 (the former bridge test): dropped on 2026-11-30, the question is Autoware's detector
  on Jetson-class hardware (step 3). The estimates (about 175 to 185 ms at 256 px for the YOLOX-s+ detection part,
  DERIVED) are summarised in note c of `model_comparison.md`; the full reasoning (compute floor, weights in flash) is in
  git history, commit a1e71fd.
- Counter check: YOLO11n at 640 px gives 2.616 M params and 3.27 GMACs (MEASURED), consistent with Ultralytics' 2.6 M
  and 6.5 GFLOPs [7], i.e. 3.25 GMACs (DERIVED, assuming 1 MAC = 2 FLOPs); one model checked. The profiler counts
  Conv, ConvTranspose, MatMul and Gemm only.
- Comparison scope: the Autoware 27 ms [6] is end to end in a replay pipeline (6 cameras sharing one RTX 3060 Laptop);
  the N6 latencies are network only. Zoo models are COCO-person (1 class), Autoware's model detects 8 classes.

## Open points

- Sources: YOLO26n and YOLO-LC READMEs not re-checked; the STM32N6 clock and MAC figures (DS14791) and the 4.2 MB
  SRAM (DB5351) read only via search snippets. Both can be stated as limitations for 4 Dec: the latency estimates do
  not depend on them (they affect only the 12.6 ms floor, "7 % of peak" and the SRAM figure).
- Traceability of the Autoware source claims (int8 Entropy, 960 letterbox, launch chain): quote the relevant lines
  in `model_comparison.md` or a small result file, because the cited Autoware clones are not in this repository.
  Can wait until the 17 Dec draft.
- Orin GPU/DLA mapping of the 4.1 and 11.69 ms (TIER IV slide 50): verify on the slide image
  (https://www.docswell.com/s/TIER_IV/KGX2L8-2023-07-24-120048#p50). Latency of Autoware's current det + seg model
  on a Jetson: not sourced (the TIER IV numbers are for the detection network).
- 960 vs 1280 inconsistency: the tile test reference is YOLO11n at 1280 px, the Autoware baseline is YOLOX at 960 px
  (interim plan test P4). Now stated in the message paragraph of `model_comparison.md`.
- AI-use disclosure for these scripts and this table (promotor requirement of 2026-11-26): to be written by the author
  before 4 Dec.
- Where exactly the NPU reads weights from on the DK: the 2026-11-26 benchmark CSVs count the weights in internal RAM
  with 0 external flash (note e); sources and open points in
  `../research_notes/Interim inputs 2026-11-30/deployment_pipeline_and_memory.md`.

## References

See `model_comparison.md`.
