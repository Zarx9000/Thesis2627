# CLAUDE.md

## Context

Master's thesis at KU Leuven EAVISE (promotor Manuele Rusci). Track 1 builds a smart camera
sensor node (STM32N6-class MCU with NPU). Study question: can many cheap low-resolution smart
sensor nodes replace a conventional SDV sensor suite without losing perception or end-to-end
driving performance?

The many-nodes study lives in `many_nodes_study/`. Start from `many_nodes_study/PROGRESS.md`
and `many_nodes_study/INVENTORY.md`.

## Standing rules

- Existing files outside `many_nodes_study/` are read-only. Import or reference them, never copy or edit them.
- Label every number MEASURED, SOURCED [ref] or ASSUMED. Never invent numbers or references. Cite in IEEE style.
- Never use em dashes.
- Compute budget: RTX 3060 Laptop with 6 GB VRAM. Don't install or run Autoware. Don't run CARLA alongside other GPU jobs. Only small models with inputs of 256x256 or smaller. Estimate VRAM and runtime before any GPU job.
- Ask before installing anything over 2 GB.
- Don't spawn subagents. If one is unavoidable, use Sonnet.
- After every finished script or phase, update `many_nodes_study/PROGRESS.md` and make a small git commit.
