# Node Placement Study

Can many low-resolution smart camera nodes, placed well on the car, replace the nuScenes camera suite? Every result here is measured against that baseline (the nuScenes 6-camera rig on the same CARLA Prius, with the same LiDAR and radars).

| Folder | What |
|---|---|
| `placement/` | Layout design: literature rigs, automotive camera catalogue, CARLA Prius mesh, requirements (AASHTO, Euro NCAP, ISO 17387), proposals, geometric checks, Monte Carlo scenes, 3D models, interactive viewer. Start with `placement/README.md` and `placement/PROGRESS.md`. |
| `carla_autoware/` | Copy of the CARLA 0.9.16 + Autoware 0.52 closed-loop stack (see `COPIED_FROM.md`), adapted here for the node layouts. |
| `carla_checks/` | CARLA test tiers: open-loop perception, closed-loop AEB, Autoware end to end; scenario catalogue, metrics, videos. Start with `carla_checks/ROADMAP.md` (plan and next steps) and `carla_checks/SETUP_AND_PILOT.md` (setup). |

Python: `D:/Uni/Thesis/many_nodes_study/.venv` (shared with the parent study; set `MANY_NODES_STUDY` if it moves).
