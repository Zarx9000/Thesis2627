"""
paths.py -- Folder layout of the Node Placement Study, derived from the location of this file.

Every host-side (Windows) script in carla_checks/ takes its paths from here, so the repository can be cloned
anywhere. Scripts that run inside the nodeplace container use the container paths instead (/home/aw/baseline,
/home/aw/carla_checks, /home/aw/placement; see carla_autoware/docker/compose.yaml).

    from paths import RAW, RUNS
"""
import os

STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../M05_carla_node_layouts
REPO = os.path.dirname(STUDY)                                         # repository root (Thesis2627)

CHECKS = os.path.join(STUDY, "carla_checks")                          # test code
RUNS = os.path.join(CHECKS, "runs")                                   # Tier 1/2 outputs and night logs (git-ignored)
STACK = os.path.join(STUDY, "carla_autoware")                         # CARLA + Autoware stack (bridge, tools, docker)
RAW = os.path.join(STACK, "results", "raw")                           # Autoware run folders (git-ignored)
PLACEMENT = os.path.join(STUDY, "placement")                          # layout design study
LAYOUTS = os.path.join(PLACEMENT, "layouts")                          # simulator-neutral node layouts (*.yaml)
VIDEOS = os.path.join(STUDY, "videos")                                # hard links to every run video

# Sibling projects in the same repository, used read-only
MANY_NODES = os.environ.get("MANY_NODES_STUDY", os.path.join(REPO, "M03_offline_analysis"))
YOLO11N = os.path.join(REPO, "M01_cv_kitti_playground", "smart_sensor_thesis", "weights", "yolo11n.pt")
