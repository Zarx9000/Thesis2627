# baseline1c: REF baseline against NOCAM (MEASURED, one run per cell)

Target timing columns: 'first in output' and 'with right class' come from perception_eval.jsonl (2 Hz, so quantised to 0.5 s); 'CenterPoint / final at 10 Hz' come from the demo recorder (target_stage_trace.py) and are the ones to compare between arms.

| run | outcome | Autoware process died | target hit | collisions with | MRM events | target first in output (s after trigger / m) | with right class | CenterPoint at 10 Hz (s / m) | final at 10 Hz (s / m) | RTF |
|---|---|---|---|---|---|---|---|---|---|---|
| b2_S1E_NOCAM_r1 | arrived | no | no | - | 3 | -1.75 / 40.7 | -1.75 / 40.7 | 0.65 / 25.2 | 0.95 / 23.2 | 0.206 |
| b2_S1E_NOCAM_r2 | arrived | no | no | - | 2 | 1.2 / 21.4 | 1.2 / 21.4 | 0.6 / 25.5 | 0.9 / 23.5 | 0.203 |
| b2_S1E_NOCAM_r3 | arrived | no | no | - | 4 | -1.5 / 39.1 | -1.5 / 39.1 | -0.1 / 30.1 | 1.1 / 21.9 | 0.2 |
| b2_S1E_REFreal_r1 | arrived | no | no | - | 0 | -0.85 / 35.0 | -0.85 / 35.0 | 0.45 / 26.4 | 1.2 / 21.3 | 0.037 |
| b2_S1E_REFreal_r2 | arrived | no | no | - | 1 | 1.35 / 20.4 | 1.35 / 20.4 | -0.25 / 31.2 | 1.3 / 20.8 | 0.036 |
| b2_S1E_REFreal_r3 | arrived | no | no | - | 1 | 1.6 / 18.5 | 1.6 / 18.5 | 0.4 / 26.9 | 1.25 / 21.0 | 0.036 |
| b2_diag_junction_REF1600 | stuck | behavior_planning_container, motion_planning_container | no | - | 26 | -2.55 / 36.6 | -2.55 / 36.6 | - | - | 0.044 |

## Autoware output against ground truth per L1 range band (wp0_perception_eval.py)

| Cell | b2_S1E_NOCAM_r1 | b2_S1E_NOCAM_r2 | b2_S1E_NOCAM_r3 | b2_S1E_REFreal_r1 | b2_S1E_REFreal_r2 | b2_S1E_REFreal_r3 | b2_diag_junction_REF1600 |
|---|---|---|---|---|---|---|---|
| vehicle 0-18 m | n 91: found 1.00, class ok 1.00, unknown 0.00 | n 90: found 1.00, class ok 1.00, unknown 0.00 | n 89: found 1.00, class ok 1.00, unknown 0.00 | n 79: found 1.00, class ok 1.00, unknown 0.00 | n 82: found 1.00, class ok 1.00, unknown 0.00 | n 95: found 1.00, class ok 1.00, unknown 0.00 | n 31: found 0.97, class ok 0.97, unknown 0.00 |
| vehicle 18-36 m | n 56: found 1.00, class ok 1.00, unknown 0.00 | n 53: found 1.00, class ok 1.00, unknown 0.00 | n 56: found 1.00, class ok 1.00, unknown 0.00 | n 49: found 1.00, class ok 1.00, unknown 0.00 | n 52: found 1.00, class ok 1.00, unknown 0.00 | n 57: found 1.00, class ok 1.00, unknown 0.00 | n 292: found 0.91, class ok 0.90, unknown 0.00 |
| vehicle 36-54 m | n 34: found 0.88, class ok 0.88, unknown 0.00 | n 35: found 0.83, class ok 0.83, unknown 0.00 | n 36: found 0.83, class ok 0.83, unknown 0.00 | n 36: found 0.83, class ok 0.83, unknown 0.00 | n 36: found 0.86, class ok 0.86, unknown 0.00 | n 35: found 0.91, class ok 0.91, unknown 0.00 | n 23: found 0.96, class ok 0.78, unknown 0.00 |
| vehicle 54-80 m | n 53: found 0.47, class ok 0.47, unknown 0.00 | n 53: found 0.47, class ok 0.47, unknown 0.00 | n 50: found 0.48, class ok 0.48, unknown 0.00 | n 50: found 0.52, class ok 0.48, unknown 0.04 | n 52: found 0.46, class ok 0.42, unknown 0.04 | n 50: found 0.48, class ok 0.46, unknown 0.02 | n 131: found 0.21, class ok 0.19, unknown 0.00 |
| walker 0-18 m | n 37: found 0.41, class ok 0.41, unknown 0.00 | n 35: found 0.46, class ok 0.46, unknown 0.00 | n 36: found 0.42, class ok 0.42, unknown 0.00 | n 31: found 0.81, class ok 0.81, unknown 0.00 | n 32: found 0.91, class ok 0.91, unknown 0.00 | n 39: found 0.95, class ok 0.95, unknown 0.00 | n 252: found 0.67, class ok 0.67, unknown 0.00 |
| walker 18-36 m | n 11: found 0.18, class ok 0.18, unknown 0.00 | n 12: found 0.17, class ok 0.17, unknown 0.00 | n 12: found 0.08, class ok 0.08, unknown 0.00 | n 12: found 0.25, class ok 0.25, unknown 0.00 | n 12: found 0.17, class ok 0.17, unknown 0.00 | n 12: found 0.17, class ok 0.17, unknown 0.00 | n 24: found 0.38, class ok 0.38, unknown 0.00 |
| walker 36-54 m | n 12: found 0.08, class ok 0.08, unknown 0.00 | n 12: found 0.00, class ok 0.00, unknown 0.00 | n 12: found 0.08, class ok 0.08, unknown 0.00 | n 11: found 0.09, class ok 0.09, unknown 0.00 | n 12: found 0.00, class ok 0.00, unknown 0.00 | n 11: found 0.00, class ok 0.00, unknown 0.00 | n 117: found 0.04, class ok 0.04, unknown 0.00 |
| walker 54-80 m | n 18: found 0.00, class ok 0.00, unknown 0.00 | n 18: found 0.00, class ok 0.00, unknown 0.00 | n 17: found 0.00, class ok 0.00, unknown 0.00 | n 18: found 0.00, class ok 0.00, unknown 0.00 | n 17: found 0.00, class ok 0.00, unknown 0.00 | n 17: found 0.00, class ok 0.00, unknown 0.00 | n 60: found 0.00, class ok 0.00, unknown 0.00 |
| false objects / sample | 0.967 | 0.984 | 0.983 | 0.902 | 0.88 | 0.821 | 0.764 |
| samples | 181 | 183 | 180 | 174 | 175 | 173 | 127 |
b2_S1E_NOCAM_r1 labels: {'vehicle->car': 202, 'walker->pedestrian': 18}
b2_S1E_NOCAM_r2 labels: {'vehicle->car': 197, 'walker->pedestrian': 18}
b2_S1E_NOCAM_r3 labels: {'vehicle->car': 199, 'walker->pedestrian': 17}
b2_S1E_REFreal_r1 labels: {'vehicle->car': 182, 'vehicle->unknown': 2, 'walker->pedestrian': 29}
b2_S1E_REFreal_r2 labels: {'vehicle->car': 187, 'vehicle->unknown': 2, 'walker->pedestrian': 31}
b2_S1E_REFreal_r3 labels: {'vehicle->car': 207, 'vehicle->unknown': 1, 'walker->pedestrian': 39}
b2_diag_junction_REF1600 labels: {'vehicle->bicycle': 123, 'vehicle->car': 209, 'vehicle->motorcycle': 1, 'vehicle->pedestrian': 6, 'vehicle->truck': 5, 'vehicle->unknown': 1, 'walker->pedestrian': 183}
