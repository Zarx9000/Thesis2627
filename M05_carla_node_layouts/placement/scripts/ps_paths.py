"""
ps_paths.py -- Folder layout of the placement study (M05_carla_node_layouts/placement), derived from this file's
location. Every script reads and writes only inside this folder; the many-nodes study's shared helpers (common.py,
sim/, the MEASURED recall curves in its results/calibration/) are imported read-only from ../../M03_offline_analysis in
the same repository, never copied. Set MANY_NODES_STUDY to use a different copy.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../M05_carla_node_layouts/placement
ROOT = os.path.dirname(HERE)                                          # .../M05_carla_node_layouts
REPO = os.path.dirname(ROOT)                                          # repository root (Thesis2627)
STUDY = os.environ.get("MANY_NODES_STUDY", os.path.join(REPO, "M03_offline_analysis"))   # parent study, read-only
CONFIGS = os.path.join(HERE, "configs")
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
REPORTS = os.path.join(HERE, "reports")
DATA = os.path.join(HERE, "data")                                     # large local assets (git-ignored)
MODELS = os.path.join(HERE, "models_3d")

if STUDY not in sys.path:
    sys.path.insert(0, STUDY)                                         # makes `import common` work


def out(name):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, name)


def savefig(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return path
