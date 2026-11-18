"""
ps_paths.py -- Folder layout of the placement study. Every script of this study reads and writes
only inside placement_study/; shared helpers of the many-nodes study (common.py) are imported, not copied.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../many_nodes_study/placement_study
STUDY = os.path.dirname(HERE)                                         # .../many_nodes_study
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
