# Deployment pipeline and weights in external memory (facts for the 4 Dec report)

Answers two open week-8 questions from the promotor: which deployment pipeline is used, and why the weights are
read from external memory. Facts only, with labels and sources; the reply is written by the author. The STM32N6 is a
candidate node device, not the chosen part. Collected 2026-11-30.

## 1. Pipeline used so far (week 8 runs)

| Step | What | Tool | Evidence |
|---|---|---|---|
| 1 | Pretrained int8 model, quantised by ST (COCO person) | ST model zoo, `st_yoloxn`, commit 1423c78 | files `st_yoloxn_d033_w025_256_int8.tflite`, `..._320_int8.tflite`, `st_yoloxn_d050_w040_256_int8.tflite`; sha256 in `../../model_comparison/results/devcloud_summary.csv` (via the benchmark CSVs) |
| 2 | Compile for the Neural-ART NPU: graph to NPU epochs, memory placement, C code | ST Edge AI Core inside the ST Edge AI Developer Cloud (version used by the cloud on 26 Nov not recorded) | [S1], [S2] |
| 3 | Benchmark on a real STM32N6570-DK in ST's remote board farm | Developer Cloud "Benchmark" | MEASURED: `../../model_comparison/results/devcloud_2026-11-26/` (3 CSV exports, 5 unique runs) |

No own training, quantisation or firmware yet. The semester 2 path (M06 step 3) would be: fine-tune (Ultralytics
fork by ST or ST's YOLOX training service), export int8 TFLite or QDQ ONNX, compile with `stedgeai generate` for the
N6, deploy with ST's application code on an own DK [S1], [S3].

## 2. Measured on the board (MEASURED, `devcloud_summary.csv`, built by `scripts/devcloud_summary.py`)

| Model | Input | Runs | Latency ms | Zoo ms | Diff | internal_ram (KiB) | zoo internal RAM + weights flash (KiB) | external flash / RAM |
|---|---|---|---|---|---|---|---|---|
| ST YOLOX-nano d033_w025 | 256 | 3 | 9.699 (spread 0.001) | 9.42 | +3.0 % | 1508.91 | 624 + 884.91 = 1508.91 | 0 / 0 |
| ST YOLOX-nano d033_w025 | 320 | 1 | 13.511 | 13.29 | +1.7 % | 2020.03 | 1125 + 895.03 = 2020.03 | 0 / 0 |
| ST YOLOX-nano d050_w040 | 256 | 1 | 20.130 | 20.12 | +0.1 % | 3247.64 | 833 + 2414.64 = 3247.64 | 0 / 0 |

- Clock 800 MHz (DERIVED: cycles / duration, all runs).
- The board's `internal_ram` equals the zoo's activations plus weights exactly, and external flash is 0. Reading:
  in these benchmark runs the weights were counted in internal RAM, not read from external flash (interpretation of
  the CSV fields; the Developer Cloud memory report that would show the placement per buffer was not saved).
- Not in the CSVs, so not traceable yet: the 29 to 34 GMAC/s NPU throughput and the 16 to 24 % Resize-on-CPU share
  quoted in the week-8 logbook (they came from the web report). Repeat one run and save the full report to make
  them MEASURED.

## 3. Why weights can end up in external memory

- The STM32N657 has no internal flash: listed as "ROMless" with 4.2 MB RAM by a distributor [S4], to verify; ST's product pages
  give 4.2 Mbyte of contiguous SRAM plus an external memory controller [S5], to verify; the datasheet (DS14791) has sections on
  external flash boot [S6]. SOURCED via search results only, to verify in DS14791 (section to find).
- So in a deployed node, code and weights are stored in external NOR flash. The DK has a 1 Gbit Octo-SPI flash and a
  256 Mbit Hexadeca-SPI PSRAM (SOURCED [S7], via search, to verify). In ST's zoo application the weights file is placed in the XSPI2 external
  NOR flash (SOURCED [S8], community tutorial, to verify).
- At run time the NPU can read weights directly from memory-mapped external flash (its DMAs need memory-mapped
  mode, not indirect mode [S9], community answer, to verify), or the compiler can place them in internal RAM. Which
  one is decided by the Neural-ART compiler from the memory-pool description file (`stm32n6.mpool` by default, custom
  file with `--load-mpool`) [S2].
- Effect on speed, as stated by ST staff on the community forum (to verify): weights are read once per inference,
  so external flash for weights is acceptable; latency degrades strongly when activations do not fit in the internal
  NPU RAMs (npuRAM1 to npuRAM4, 4 x 448 kB = 1792 kB) [S10].
- Weight traffic if weights stay in external flash (DERIVED, assumes every weight read once per frame at 30 fps):
  d033_w025 884.91 KiB x 30 = about 26 MiB/s; d050_w040 2414.64 KiB x 30 = about 71 MiB/s. The XSPI bandwidth of the
  DK is not sourced here, so whether this costs latency is open.

## 3b. The two Resize layers on the CPU (week-8 remark)

- Where they are (MEASURED, graph of `st_yoloxn_d033_w025_256_qdq.onnx`, zoo commit 1423c78): exactly 2 Resize ops,
  `Resize__1400` and `Resize__1451`, both inside the PAFPN neck (inputs `pafpn_c3p4_fpn` and `pafpn_c3p3_fpn`): the
  2x upsampling of feature maps in the feature pyramid. The graph has 114 Conv, 16 Concat, 7 Add, 3 MaxPool, 2 Resize.
- So they are not the input scaling: a sensor that outputs 256 x 256 directly does not remove them.
- Options to check (not tested): replace the nearest-neighbour upsampling by an operator the Neural-ART NPU runs
  (for example a transposed convolution or a depth-to-space rearrangement), retrain, and compare the latency; or ask
  Maarten Vandersteegen about vectorising the CPU kernel, as the promotor suggested. The 16 to 24 % share is still
  untraceable (unsaved report, section 2).

## 4. What the promotor's question needs, and what is open

- The week-8 question assumed the weights are read from external memory. The 26 Nov CSVs do not show that: they put
  weights and activations in internal RAM. If the logbook said otherwise, say that the earlier reading was not
  supported by the saved runs.
- Answer in short (for the author to phrase): the N6 has no internal flash, so weights are stored externally; in the
  Developer Cloud benchmarks they were counted in internal RAM (latency within 3 % of the zoo); whether a deployed
  node keeps them in internal RAM or reads them from flash is a compiler memory-pool choice.
- Open and cheap (one Developer Cloud session, no install): (a) rerun d033_w025 256 and save the full report
  (memory placement per buffer, NPU/CPU split); (b) rerun with weights forced to external flash (custom mpool, or
  the Developer Cloud option if offered) and compare latency. The week-8 "internal memories only" run got stuck at
  flashing (author's note), so check that option first.

## Sources

- [S1] STMicroelectronics, "How to deploy your AI model on STM32N6," ST Edge AI documentation. https://dev.st.com/edge-ai-docs/general/latest/en/docs/tutorials/how-to-deploy-ai-model-stm32n6-neural-art.html (search result, accessed 2026-11-30)
- [S2] STMicroelectronics, "ST Neural-ART compiler primer" and "Memory initializers," ST Edge AI embedded docs. https://stm32ai-cs.st.com/assets/embedded-docs/stneuralart_neural_art_compiler.html, https://stm32ai-cs.st.com/assets/embedded-docs/stneuralart_memory_initializers.html (search result, accessed 2026-11-30)
- [S3] STMicroelectronics, "STM32 model zoo," GitHub, commit 1423c78. https://github.com/STMicroelectronics/stm32ai-modelzoo
- [S4] DigiKey, STM32N657L0H3Q product listing ("ROMless", 4.2 MB RAM). https://www.digikey.com/en/products/detail/stmicroelectronics/STM32N657L0H3Q/25935641 (search result, accessed 2026-11-30)
- [S5] STMicroelectronics, STM32N657I0 product page. https://www.st.com/en/microcontrollers-microprocessors/stm32n657i0.html (search result, accessed 2026-11-30)
- [S6] STMicroelectronics, datasheet DS14791 (STM32N647xx / STM32N657xx). https://st.com/resource/en/datasheet/stm32n647x0.pdf (table of contents only, via search, accessed 2026-11-30)
- [S7] STMicroelectronics, STM32N6570-DK data brief DB5351. https://st.com/resource/en/data_brief/stm32n6570-dk.pdf (via search, accessed 2026-11-30)
- [S8] ST Community, "How to run AI models from model zoo on STM32N6." https://community.st.com/t5/stm32-mcus/how-to-run-ai-models-from-model-zoo-on-stm32n6/ta-p/814254 (via search, accessed 2026-11-30)
- [S9] ST Community, "Concurrent external flash usage when using AI." https://community.st.com/edge-ai-134/concurrent-external-flash-usage-when-using-ai-159452 (via search, accessed 2026-11-30)
- [S10] ST Community, "Model inference on STM32N6570-DK much slower than reported (3.6 s vs 20 ms)" and "Max size of the model on STM32N6570-DK." https://community.st.com/t5/edge-ai/model-inference-on-stm32n6570-dk-much-slower-than-reported-3-6-s/td-p/850770, https://community.st.com/t5/edge-ai/max-size-of-the-model-on-stm32n6570-dk/td-p/833739 (via search, accessed 2026-11-30)
