# Central compute and data rate (B4)

GPU ms per image (MEASURED, YOLO11n fp32, RTX 3060 Laptop): {1280: 16.49, 1600: 14.77, 256: 13.28}

| Arm | Cameras | Images/s | Central GPU s/s | Data MB/s | Detections/image | Busiest node busy share | All nodes inference W |
|---|---|---|---|---|---|---|---|
| C90_mixed_native_sides | 35 | 1050 | 0.0 | 0.0103 | 0.11 | 0.72 | 9.87 |
| C_mixed | 25 | 750 | 0.0 | 0.0078 | 0.15 | 0.72 | 7.05 |
| Cb_mixed_multicrop | 25 | 450 | 0.0 | 0.0047 | 0.15 | 0.72 | 4.23 |
| REF_nuscenes | 6 | 180 | 2.968 | 518.4 | 0.23 | - | - |

| Cameras | Central GPU s/s (central 1600x900) | Data MB/s central | Central GPU s/s edge | Data MB/s edge (5 boxes/frame) |
|---|---|---|---|---|
| 6 | 2.97 | 518.4 | 0 | 0.0158 |
| 12 | 5.94 | 1036.8 | 0 | 0.0317 |
| 24 | 11.87 | 2073.6 | 0 | 0.0634 |
| 35 | 17.31 | 3024.0 | 0 | 0.0924 |
| 48 | 23.75 | 4147.2 | 0 | 0.1267 |
