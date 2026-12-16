# M06 checks: robustness checks on step 2 numbers

Checks for interim report 4.2 (2026-12-16). They reuse the step 2 functions (`../zoo/zoo_analyse.py`,
`../zoo/zoo_fp_budget.py`, `../zoo/probes_analyse.py`, `../baseline/downscaled_by_group.py`) and change no earlier
script, CSV or figure. Summary with tables: [`../docs/CHECKS_4.2.md`](../docs/CHECKS_4.2.md).

| Script | Role | Runtime |
|---|---|---|
| [`heldout_thresholds.py`](heldout_thresholds.py) | A: equal-FP thresholds chosen on one fixed half of the 10 mini scenes and scored on the other, for the rows of `probes_summary.csv` (n3_o50, n1) and `downscaled_by_group.csv`, plus the n3_o50 gap chain; writes `../results/checks_heldout_*.csv` | CPU, 1.4 min (MEASURED) |
| [`size_ladder_dets.py`](size_ladder_dets.py) | B runner: COCO YOLO11s and YOLO11m FP32 on the node tiles with the probe's settings; YOLO11n rerun as a same-settings check; weights download and 256 px ONNX export; caches in `../data/zoo_cache/`, weights in `../data/models/yolo11/` | GPU, 2.3 to 3.5 min per model (MEASURED) |
| [`size_ladder_analyse.py`](size_ladder_analyse.py) | B analysis: recall on the n3_o50 tiles at Autoware's FP per image with scene-bootstrap intervals, params and GMACs at 256 px (M03 `onnx_profile.py`); writes `../results/checks_size_ladder*.csv` | CPU, 14 s (MEASURED) |
| [`size_ladder_figure.py`](size_ladder_figure.py) | B figure (interim report Figure 4.2): recall with 95 % intervals against GMACs per 256 px tile for YOLO11 n/s/m and Autoware on the tiles, Autoware full image as reference; draws `../results/checks_size_ladder*.csv` only and asserts they agree; writes `../figures/checks_size_ladder.png` | CPU, 1.5 s (MEASURED) |
| [`size_ladder_paired.py`](size_ladder_paired.py) | B: paired scene-bootstrap intervals (2,000 draws, as `probes_analyse.py`) for YOLO11s - n, m - n, m - s and Autoware on the tiles minus each; asserts agreement with `checks_size_ladder_differences.csv`; writes `../results/checks_size_ladder_paired.csv` | CPU, 12 s (MEASURED) |
| [`devcloud_reports_yolo11n.py`](devcloud_reports_yolo11n.py) | YOLO11n on the STM32N6570-DK from the Developer Cloud "reports" export, matched by file name (no sha256 in that export), next to the ST zoo value; checks MACC against the graph counts and the export against M03 `devcloud_summary.csv`; writes M03 `model_comparison/results/devcloud_summary_yolo11n.csv` | CPU, seconds |
| [`report_figures_4_2.py`](report_figures_4_2.py) | interim report Figures 4.1 (resolution test per group; n3_o50 gap chain) and 4.2 (size ladder against GMAC per crop, with YOLO11n's STM32N6 latency) in report style, from committed CSVs only; writes `../figures/report_4_2_fig4_{1,2}.{png,pdf}` | CPU, 3 s (MEASURED) |

```
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/heldout_thresholds.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --download
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --model n   # check against the probe cache
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --model s
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --model m
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_dets.py --export-onnx
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_analyse.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_figure.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/size_ladder_paired.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/devcloud_reports_yolo11n.py
M03_offline_analysis/.venv/Scripts/python.exe M06_node_perception_model/checks/report_figures_4_2.py   # after the two above
```
