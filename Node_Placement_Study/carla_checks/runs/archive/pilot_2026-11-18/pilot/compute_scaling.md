# Central compute and data rate (B4)

GPU ms per image (MEASURED, YOLO11n fp32, RTX 3060 Laptop): {}

| Arm | Cameras | Images/s | Central GPU s/s | Data MB/s | Detections/image | Busiest node busy share | All nodes inference W |
|---|---|---|---|---|---|---|---|
| C90_mixed_native_sides | 35 | 1050 | 0.0 | 0.01 | 0.1 | 0.72 | 9.87 |
| C_mixed | 25 | 750 | 0.0 | 0.0075 | 0.13 | 0.72 | 7.05 |
| Cb_mixed_multicrop | 25 | 450 | 0.0 | 0.0045 | 0.13 | 0.72 | 4.23 |
| REF_nuscenes | 6 | 180 | None | 518.4 | 0.31 | - | - |

| Cameras | Central GPU s/s (central 1600x900) | Data MB/s central | Central GPU s/s edge | Data MB/s edge (5 boxes/frame) |
|---|---|---|---|---|
| 6 | None | 518.4 | 0 | 0.0158 |
| 12 | None | 1036.8 | 0 | 0.0317 |
| 24 | None | 2073.6 | 0 | 0.0634 |
| 35 | None | 3024.0 | 0 | 0.0924 |
| 48 | None | 4147.2 | 0 | 0.1267 |
