# Moved

The node placement study moved on 2026-11-18 out of this folder. Since 2026-11-23 it is part of this repository again,
in its own top-level folder:

    Node_Placement_Study/placement/      (layout design)
    Node_Placement_Study/                (layout design plus the CARLA + Autoware tests; start with its README)

The history up to the first move is in this repository (commits d2e476a to b9061d2); the study's own history was
merged in with commit 21ff2c3. The study imports `many_nodes_study/common.py`, `sim/` and the MEASURED recall curves
from here read-only, so do not move or rename those.
