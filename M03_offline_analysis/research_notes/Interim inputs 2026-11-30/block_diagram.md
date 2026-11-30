# Software system block diagram (first draft, for the wk3 request and the methodology figure)

Draft of the full software system the thesis studies: processing blocks, data types and their relations, for the
conventional central architecture and the smart-node architecture side by side. Built from what the repository
implements or plans; the source of each block is in the table below. Rendered by GitHub (Mermaid). For the logbook,
export it as a picture (for example mermaid.live, or redraw in Affinity under `Research_graphics/`).

## 1. Conventional (baseline): raw pixels to a central computer

```mermaid
flowchart LR
  subgraph Sensors
    CAM["6 cameras<br/>1600x900, 12-30 Hz"]
    LID["LiDAR<br/>128 ch, 10 Hz (A14 sync)"]
    RAD["radars"]
  end
  subgraph Central["Central computer (GPU), Autoware 0.52"]
    YOLOX["camera 2D detector<br/>YOLOX-s+, 960 px<br/>(int8 TensorRT in Autoware's config)<br/>(det 8 cls + seg 16 cls)"]
    TL["traffic-light detector<br/>+ classifier"]
    CP["LiDAR 3D detector<br/>CenterPoint"]
    RF["camera-LiDAR fusion<br/>roi_cluster_fusion"]
    SEGF["segmentation_pointcloud_fusion"]
    MERGE["object merger<br/>+ tracker"]
    PRED["prediction"]
    OCC["occupancy grid"]
    PLAN["planning + control"]
  end
  CAM -- "raw images<br/>about 518 MB/s (YUV422, REF)" --> YOLOX
  CAM -- "images" --> TL
  LID -- "point cloud" --> CP
  LID -- "point cloud" --> RF
  LID -- "point cloud" --> SEGF
  LID -- "point cloud" --> OCC
  YOLOX -- "2D ROIs" --> RF
  YOLOX -- "semantic mask" --> SEGF
  RAD -- "radar objects" --> MERGE
  CP -- "3D objects" --> MERGE
  RF -- "labelled clusters" --> MERGE
  SEGF -- "filtered points" --> OCC
  MERGE -- "tracked objects" --> PRED
  PRED -- "predicted paths" --> PLAN
  OCC -- "occupancy grid" --> PLAN
  TL -- "light states" --> PLAN
```

## 2. Smart-node architecture: compact outputs to a central computer

```mermaid
flowchart LR
  subgraph Nodes["N smart camera nodes (MCU/MPU + NPU, device not chosen)"]
    SENS["low-res sensor<br/>256 px class"]
    NDET["int8 detector<br/>today: 1 class (COCO person)<br/>planned: 8 Autoware classes"]
    NFS["PLANNED: free-space head<br/>boundary per column (D3 open)"]
    NTL["PLANNED: traffic-light service<br/>crop or state on request"]
    SENS --> NDET
    SENS --> NFS
    SENS --> NTL
  end
  LID["LiDAR"]
  RAD["radars"]
  subgraph Central["Central computer, Autoware (GPU need open)"]
    RF["camera-LiDAR fusion"]
    CP["LiDAR 3D detector"]
    OCC["occupancy grid"]
    MERGE["object merger + tracker"]
    PLAN["prediction, planning, control"]
    ROI["map-based TL ROI request"]
  end
  NDET -- "2D boxes + class + score<br/>about 1 KB/frame (ASSUMED)" --> RF
  NFS -- "free-space boundary" --> OCC
  NTL -- "state or crop" --> PLAN
  ROI -- "ROI request" --> NTL
  LID -- "point cloud" --> CP
  LID -- "point cloud" --> RF
  LID -- "point cloud" --> OCC
  CP --> MERGE
  RF --> MERGE
  RAD -- "radar objects" --> MERGE
  MERGE --> PLAN
  OCC --> PLAN
  classDef planned stroke-dasharray: 5 5
  class NFS,NTL planned
```

Dashed blocks are planned (M06 steps 4 and 5), not built.

## 2b. Inside one node (detector path as benchmarked; device not chosen, STM32N6 as candidate)

```mermaid
flowchart LR
  S["image sensor<br/>RAW, 256 px class"] -- "RAW Bayer" --> ISP["ISP<br/>(on chip on the N6 class)"]
  ISP -- "RGB 256x256x3, uint8" --> NPU["NPU: int8 detector<br/>114 Conv (ST YOLOX-nano d033)"]
  NPU <-- "2 feature maps" --> CPU1["CPU: 2 Resize ops<br/>(PAFPN upsampling)"]
  NPU -- "raw head outputs, int8" --> POST["CPU: decode + NMS"]
  POST -- "boxes, class, score" --> SER["serialise"]
  SER -- "object list" --> LINK["link to central<br/>(bus open)"]
  W[("external NOR flash<br/>weights at rest")] -. "boot / memory-mapped" .-> NPU
```

Benchmarked span: the network on NPU and CPU (execution engine "NPU/MCU" in the zoo README; 9.70 ms for d033 at 256 px,
MEASURED, Developer Cloud). Not measured: sensor
readout, ISP, decode, NMS, serialisation, link. The N6 camera pipeline with ISP (up to 5 Mpixel at 30 fps) is SOURCED only via a mirror of the reference manual
RM0486 (`../Node device throughput/node_device_throughput.md`, to verify).

Bus between nodes and the central unit: open (author's position CAN FD / automotive Ethernet; promotor suggests SPI,
UART or similar for box outputs, wk3). The diagram shows the data, not the physical link.

## 3. Data types on the arrows

| Arrow | Data | Rate or size | Label and source |
|---|---|---|---|
| cameras to central (REF) | raw YUV422 images, 6 cameras | about 518 MB/s | ASSUMED format, `M05_carla_node_layouts/docs/NIGHT1_RESULTS.md` section 4 |
| nodes to central | 2D boxes, class, score (late fusion) | 0.005 to 0.010 MB/s for 25 to 35 nodes in CARLA | MEASURED, same section |
| nodes to central, per node | object list | about 1 KB per frame | ASSUMED until restated with its inputs (author's week-3 logbook reply) |
| node free space | boundary per image column | not measured | M03 `fusion/freespace.py` uses SegFormer-B0 columns as a stand-in |
| traffic light | central ROI request; node returns state (T2, under 0.01 Mbit/s) or crop (T1) | T2 under 0.01 Mbit/s | ASSUMED sizes, M03 `fusion/traffic_lights.py` |
| YOLOX outputs | 8-class boxes; 16-class mask | 960 px input | MEASURED from the model files, M06 `docs/PLAN.md` section 2 |

## 4. Where each block lives in the repository

| Block | Implemented in | State |
|---|---|---|
| Central Autoware chain (baseline) | M02 (nuScenes replay), M04 / M05 `carla_autoware/` (CARLA closed loop) | runs; M05 REF baseline under review |
| Node detector (emulated) | M03 node emulation, M06 `zoo/` (ST YOLOX-nano, YOLO11n int8 in onnxruntime) | runs offline |
| Node detector (board) | Developer Cloud benchmarks, `M03_offline_analysis/model_comparison/results/devcloud_summary.csv` | latency only |
| Node boxes into Autoware | M05 emulator arms (C90-emu) | wired, not yet validated (M05 plan step 1) |
| Free-space boundary | M03 `fusion/freespace.py` (stand-in) | design open (M06 D3) |
| Traffic-light interface | M03 `fusion/traffic_lights.py` (analytic) | design only |
