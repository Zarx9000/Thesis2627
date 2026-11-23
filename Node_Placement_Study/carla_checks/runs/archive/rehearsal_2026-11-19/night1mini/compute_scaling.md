# Central compute and data rate (B4)

GPU ms per image (MEASURED, YOLO11n fp32, RTX 3060 Laptop): {1280: 15.99, 1600: 14.48, 256: 13.17}

| Arm | Cameras | Images/s | Central GPU s/s | Data MB/s | Detections/image | Busiest node busy share | All nodes inference W |
|---|---|---|---|---|---|---|---|
| C90_mixed_native_sides | 35 | 1050 | 0.0 | 0.0115 | 0.19 | 0.72 | 9.87 |
| REF_nuscenes | 6 | 180 | 2.878 | 518.4 | 0.46 | - | - |

| Cameras | Central GPU s/s (central 1600x900) | Data MB/s central | Central GPU s/s edge | Data MB/s edge (5 boxes/frame) |
|---|---|---|---|---|
| 6 | 2.88 | 518.4 | 0 | 0.0158 |
| 12 | 5.76 | 1036.8 | 0 | 0.0317 |
| 24 | 11.51 | 2073.6 | 0 | 0.0634 |
| 35 | 16.79 | 3024.0 | 0 | 0.0924 |
| 48 | 23.03 | 4147.2 | 0 | 0.1267 |
