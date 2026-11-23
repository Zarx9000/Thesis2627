# CLAUDE.md

## Context

Master's thesis at KU Leuven EAVISE (promotor Manuele Rusci). Track 1 builds a smart camera
sensor node (MCU or MPU with NPU; target device not chosen yet, see `MCU_Selection/`). Study question: can many cheap
low-resolution smart sensor nodes replace a conventional SDV sensor suite without losing perception or end-to-end
driving performance?

The root `README.md` maps the whole repository; `DATA.md` lists the data outside git.

- Many-nodes study: `many_nodes_study/`. Start from `many_nodes_study/PROGRESS.md` and `many_nodes_study/INVENTORY.md`.
- Node Placement Study (layout design + CARLA/Autoware tests): `Node_Placement_Study/`. Start from
  `Node_Placement_Study/docs/ROADMAP.md`, then `docs/PROGRESS.md`. Merged into this repository on 2026-11-23.

## Standing rules

- Existing files outside `many_nodes_study/` and `Node_Placement_Study/` are read-only. Import or reference them, never copy or edit them.
- Label every number MEASURED, SOURCED [ref] or ASSUMED. Never invent numbers or references. Cite in IEEE style.
- Never use em dashes.
- Compute budget: RTX 3060 Laptop with 6 GB VRAM. Don't run CARLA alongside other GPU jobs. Only small models with inputs of 256x256 or smaller. Estimate VRAM and runtime before any GPU job.
- Autoware: never in `many_nodes_study/`. In `Node_Placement_Study/` it runs only in the `nodeplace` container, and test runs or nights start only on the user's explicit go.
- Paths: derive them from the script location (`Node_Placement_Study/carla_checks/paths.*`, `placement/scripts/ps_paths.py`); no absolute `D:/...` paths in code.
- Ask before installing anything over 2 GB.
- Don't spawn subagents. If one is unavoidable, use Sonnet.
- After every finished script or phase, update the study's PROGRESS log (`many_nodes_study/PROGRESS.md` or `Node_Placement_Study/docs/PROGRESS.md`) and make a small git commit.
