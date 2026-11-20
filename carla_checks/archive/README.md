# Archived scripts (superseded, kept for traceability)

Not used by the current queue. They import `cc` / `scenarios` from `carla_checks/`, so run them from there if ever needed
(`cd carla_checks; python archive/<script>.py`).

| Script | Was used for |
|---|---|
| `night_pilot.sh`, `night_pilot_summary.py` | night pilot 2026-11-18/19 (Tier 3 route A, Tier 2 S1, Tier 1 S0) |
| `lunch_wp0.sh` | first NOCAM / REF-real route-A comparison (2026-11-19 lunch) |
| `dev_check.py` | CARLA development self-tests (ego frame, pixel heights, instance ids) |
| `artifacts_fp.py` | false detections on an empty road, Low vs Epic quality (tree flicker) |
| `radar_check.py` | spurious radar points: root cause of the radar velocity sign and sensor_tick |
