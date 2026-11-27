# Multi-crop rate check (MEASURED, offline on the night-1 recordings; `carla_checks/multicrop_rate_check.py`)

C and Cb: same pods, crops and px/deg. Cb's tele crops are taken in turn (10 to 15 Hz), C's run at 30 Hz.

## Check 1: Tier 1 range at first confirmation (m), published slot rule vs slots at Cb's crop rate

| Cell | C (30 Hz slots) | Cb published (30 Hz slots) | Cb at its crop rate (10 Hz slots) |
|---|---|---|---|
| S10_v_kmh50_s0 | 97.4 | 95.5 | 95.5 |
| S10_v_kmh50_s1 | 95.3 | 95.3 | 95.3 |
| S1_childTrue_v_kmh50_s0 | 11.7 | 5.7 | 9.9 |
| S1_childTrue_v_kmh50_s1 | 13.1 | 5.2 | 10.3 |
| S1_extra_m2.5_v_kmh30_vanFalse_s0 | 19.7 | 11.2 | 17.7 |
| S1_extra_m2.5_v_kmh30_vanFalse_s1 | 20.9 | 11.6 | 19.8 |
| S1_v_kmh50_s0 | 11.7 | 9.9 | 8.0 |
| S1_v_kmh50_s1 | 12.6 | 7.5 | 9.8 |
| S2_farsideTrue_v_kmh50_s0 | 27.4 | 8.0 | 31.2 |
| S2_farsideTrue_v_kmh50_s1 | 31.6 | 7.9 | 22.4 |
| S2_v_kmh50_s0 | 24.5 | 13.3 | 21.6 |
| S2_v_kmh50_s1 | 25.3 | 3.6 | 22.9 |
| SFP_v_kmh50_s0 | 61.2 | 44.0 | 48.2 |
| SFP_v_kmh50_s1 | 65.8 | 9.1 | 64.9 |

## Check 2: Tier 2 brake command time (s): real closed-loop run vs offline replay of run_aeb.py

| Cell | C real | C replay ego | C replay world | Cb real | Cb replay ego | Cb replay world |
|---|---|---|---|---|---|---|
| S10_v_kmh50_s0 | 5.93 | 5.93 | 5.93 | 6.00 | 6.70 | 5.95 |
| S10_v_kmh50_s1 | 6.07 | 6.03 | 6.03 | 7.00 | 6.90 | 6.05 |
| S1_childTrue_v_kmh50_s0 | 7.87 | 7.83 | 7.53 | 8.82 | 8.00 | 7.70 |
| S1_childTrue_v_kmh50_s1 | 7.33 | 7.33 | 7.33 | 8.82 | 8.80 | 7.40 |
| S1_extra_m2.5_v_kmh30_vanFalse_s0 | 8.73 | 8.83 | 8.83 | 9.43 | 9.70 | 8.75 |
| S1_extra_m2.5_v_kmh30_vanFalse_s1 | 8.87 | 10.53 | 8.73 | 9.22 | 10.23 | 8.78 |
| S1_v_kmh50_s0 | 7.73 | 8.13 | 7.83 | 8.23 | 8.00 | 7.90 |
| S1_v_kmh50_s1 | 7.47 | 7.63 | 7.63 | 8.93 | 8.80 | 7.40 |
| S2_farsideTrue_v_kmh50_s0 | 7.93 | 8.03 | 7.93 | 8.40 | 8.73 | 8.00 |
| S2_farsideTrue_v_kmh50_s1 | 7.87 | 7.83 | 7.73 | 8.63 | 8.57 | 7.80 |
| S2_v_kmh50_s0 | 7.67 | 7.63 | 7.63 | 8.57 | 8.73 | 7.60 |
| S2_v_kmh50_s1 | 7.67 | 7.63 | 7.63 | 8.57 | 8.63 | 7.60 |
| SFP_v_kmh50_s0 | 9.67 | 9.63 | 9.55 | 9.82 | 9.80 | 9.58 |
| SFP_v_kmh50_s1 | 9.67 | 9.63 | 9.63 | 9.82 | 10.10 | 9.63 |
