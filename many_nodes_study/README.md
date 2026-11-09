# Many-nodes study

**Question:** can many cheap low-resolution smart camera nodes (STM32N6-class MCU with NPU)
replace a conventional SDV sensor suite without losing perception or end-to-end driving
performance?

## Layout

| Folder | Contents |
|---|---|
| `configs/` | YAML configs for every run (node count, resolution, model, placement) |
| `analytic/` | Closed-form models: coverage, pixels per object vs distance, bandwidth, cost |
| `sim/` | Simulation of node layouts on recorded data (KITTI, nuScenes mini) |
| `emulation/` | Low-resolution model runs that emulate what one node would compute |
| `figures/` | Generated plots for the thesis text |
| `results/` | Raw outputs (CSV, JSON), one subfolder per run |

`INVENTORY.md` lists the earlier work and data this study builds on. `PROGRESS.md` is the
running log. Existing files outside this folder are read-only: scripts here import or
reference them by path, never copy them.

## How to run

Run scripts from the repository root, for example:

```
python many_nodes_study/<area>/<script>.py --config many_nodes_study/configs/<name>.yaml
```

Each script writes to `many_nodes_study/results/<script>_<timestamp>/` and its figures to
`many_nodes_study/figures/`.
