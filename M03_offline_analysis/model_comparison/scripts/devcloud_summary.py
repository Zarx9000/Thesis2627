"""Summarise the author's ST Edge AI Developer Cloud benchmarks (STM32N6570-DK) and compare them with the ST zoo.

Purpose: turn the benchmark CSVs downloaded from the Developer Cloud on 2026-11-26 into one MEASURED table: latency,
cycles and memory per model, matched to the model file by its sha256, next to the ST model zoo README values.

How it works, step by step:
  1. Read every benchmark CSV in the input folder. The CSV exports overlap (each export repeats the earlier runs), so
     rows are de-duplicated on `benchmarkId`.
  2. Hash every .tflite file in the model folder and match it to the `sha256` column. That tells which model and
     input size each run used (the CSV itself has no model name: `model_name` is empty).
  3. Per model: mean, min and max of `duration_ms`; the clock is derived as cycles / duration.
  4. Compare with the zoo README (commit 1423c78, rows saved in `results/st_yoloxn_readme_excerpt_1423c78.md`):
     latency, and internal RAM + weights flash (the Developer Cloud `internal_ram` column equals that sum, see the
     printed check).

Inputs:  --runs   folder with `*-benchmark-results.csv` (default `results/devcloud_2026-11-26/`)
         --models folder with the benchmarked `.tflite` files (default `models/downloaded/`, git-ignored; the ST zoo
                  files `st_yoloxn_<depth>_<width>_<size>_int8.tflite` at zoo commit 1423c78)
Outputs: `results/devcloud_summary.csv` and a table on stdout.

Usage (repository root, M03_offline_analysis venv, CPU only, seconds):
  python M03_offline_analysis/model_comparison/scripts/devcloud_summary.py
"""
import argparse
import csv
import glob
import hashlib
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)  # .../model_comparison

# ST model zoo README values, zoo commit 1423c78 (SOURCED, copied from results/st_yoloxn_readme_excerpt_1423c78.md):
# (variant, input px) -> (inference time ms, internal RAM KiB, weights flash KiB)
ZOO = {
    ("d033_w025", 256): (9.42, 624.0, 884.91),
    ("d033_w025", 320): (13.29, 1125.0, 895.03),
    ("d050_w040", 256): (20.12, 833.0, 2414.64),
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=os.path.join(STUDY, "results", "devcloud_2026-11-26"))
    ap.add_argument("--models", default=os.path.join(STUDY, "models", "downloaded"))
    ap.add_argument("--out", default=os.path.join(STUDY, "results", "devcloud_summary.csv"))
    args = ap.parse_args()

    # 1. all runs, de-duplicated on benchmarkId
    runs = {}
    for path in sorted(glob.glob(os.path.join(args.runs, "*-benchmark-results.csv"))):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                runs[row["benchmarkId"]] = row
    print(f"{len(runs)} unique benchmark runs")

    # 2. sha256 -> model file
    by_hash = {}
    for path in glob.glob(os.path.join(args.models, "*.tflite")):
        by_hash[sha256_of(path)] = os.path.basename(path)

    # 3. group the runs per model
    groups = {}
    for row in runs.values():
        if row["state"] != "done":
            continue
        name = by_hash.get(row["sha256"])
        if name is None:
            print(f"warning: run {row['benchmarkId']} has sha256 {row['sha256'][:12]}..., no matching .tflite in "
                  f"{args.models}; left out")
            continue
        groups.setdefault(name, []).append(row)
    if not groups:
        raise SystemExit(f"no finished runs matched to a model (runs: {args.runs}, models: {args.models})")

    out_rows = []
    for name, rows in sorted(groups.items()):
        m = re.match(r"st_yoloxn_(d\d+_w\d+)_(\d+)_int8\.tflite", name)
        variant, size = (m.group(1), int(m.group(2))) if m else (name, 0)
        ms = [float(r["duration_ms"]) for r in rows]
        cycles = [int(r["cycles"]) for r in rows]
        ram = {int(r["internal_ram"]) for r in rows}
        ext = {(r["external_flash"], r["external_ram"]) for r in rows}
        clock_mhz = statistics.mean(c / (t * 1e3) for c, t in zip(cycles, ms))  # cycles per microsecond = MHz
        zoo_ms, zoo_ram, zoo_w = ZOO.get((variant, size), (None, None, None))
        ram_kib = sorted(ram)[0] / 1024 if len(ram) == 1 else None
        out_rows.append({
            "model": f"ST YOLOX-nano {variant}",
            "input_px": size,
            "tflite": name,
            "n_runs": len(rows),
            "benchmark_ids": " ".join(sorted(r["benchmarkId"] for r in rows)),
            "duration_ms_mean": round(statistics.mean(ms), 3),
            "duration_ms_min": round(min(ms), 3),
            "duration_ms_max": round(max(ms), 3),
            "cycles_mean": round(statistics.mean(cycles)),
            "clock_mhz_derived": round(clock_mhz, 1),
            "internal_ram_bytes": sorted(ram)[0] if len(ram) == 1 else "varies",
            "internal_ram_kib": round(ram_kib, 2) if ram_kib else "",
            "external_flash_and_ram_bytes": ";".join(f"{a}/{b}" for a, b in sorted(ext)),
            "zoo_ms": zoo_ms,
            "latency_vs_zoo_pct": round(100 * (statistics.mean(ms) / zoo_ms - 1), 1) if zoo_ms else "",
            "zoo_ram_plus_weights_kib": round(zoo_ram + zoo_w, 2) if zoo_ram else "",
        })

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print(f"{'model':28s} {'px':>4s} {'n':>2s} {'ms mean':>8s} {'zoo ms':>7s} {'diff %':>7s} "
          f"{'MHz':>6s} {'int RAM KiB':>11s} {'zoo RAM+W KiB':>13s}")
    for r in out_rows:
        print(f"{r['model']:28s} {r['input_px']:4d} {r['n_runs']:2d} {r['duration_ms_mean']:8.3f} "
              f"{r['zoo_ms']!s:>7s} {r['latency_vs_zoo_pct']!s:>7s} {r['clock_mhz_derived']:6.1f} "
              f"{r['internal_ram_kib']!s:>11s} {r['zoo_ram_plus_weights_kib']!s:>13s}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
