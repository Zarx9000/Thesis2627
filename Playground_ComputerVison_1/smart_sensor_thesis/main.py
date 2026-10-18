#!/usr/bin/env python3
"""
main.py -- Smart sensor node representations for software-defined vehicles (simulation).

The same driving scene is sent from a simulated smart sensor node to a simulated central
unit as six representations (R0 RGB, R1 events, R2 objects, R3 occupancy, R4 mask,
R5 features), and for each one the bytes, latency, fidelity and central compute are measured.

    python main.py                          live dashboard on the KITTI drive
    python main.py --no-gui --frames 50     benchmark only, writes CSV + report figure
    python main.py --pipelines              figure of all node/central cut points (no data needed)
    python main.py --source cityscapes      other source (cityscapes, bdd100k, image_folder, dsec, carla)
    python main.py --modes OBJECTS OCCUPANCY --link can-fd
    python main.py --report output/<run>/summary.csv
    python main.py --config configs/my.yaml

Run from this folder or the folder above; paths are resolved relative to this file.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from config import load_config            # noqa: E402
from representations import REPS          # noqa: E402
from metrics.links import LINKS           # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML with keys that override configs/default.yaml")
    p.add_argument("--source", help="kitti_raw | cityscapes | bdd100k | image_folder | dsec | carla")
    p.add_argument("--frames", type=int, help="process at most N frames")
    p.add_argument("--modes", nargs="+", type=str.upper, choices=list(REPS), help="node representations to run")
    p.add_argument("--link", choices=list(LINKS), help="link model")
    p.add_argument("--rgb-codec", choices=["raw", "jpeg", "png"], help="encoding of R0")
    p.add_argument("--node-scale", type=float, help="multiply node stage times (emulate slower node hardware)")
    p.add_argument("--central-scale", type=float, help="multiply central stage times")
    p.add_argument("--bus", choices=["inprocess", "ros2"])
    p.add_argument("--run-name", help="output folder name under output/")
    p.add_argument("--no-gui", action="store_true", help="run the benchmark without the dashboard")
    p.add_argument("--pipelines", action="store_true", help="save the cut-point overview figure and exit")
    p.add_argument("--report", metavar="SUMMARY_CSV", help="make the report figure of an earlier run and exit")
    return p.parse_args()


def main():
    a = parse()
    cfg = load_config(a.config)

    if a.report:
        from visualizations.report import make_report
        print("Saved", make_report(a.report))
        return
    if a.pipelines:
        from visualizations.pipeline_diagram import overview
        os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
        path = os.path.join(HERE, "output", "pipelines_overview.png")
        overview(path)
        print("Saved", path)
        return

    if a.source:
        cfg["source"]["type"] = a.source
    if a.frames:
        cfg["source"]["max_frames"] = a.frames
    if a.modes:
        cfg["node"]["modes"] = a.modes
    if a.link:
        cfg["link"]["preset"] = a.link
    if a.rgb_codec:
        cfg["node"]["rgb"]["codec"] = a.rgb_codec
    if a.node_scale:
        cfg["node"]["compute_scale"] = a.node_scale
    if a.central_scale:
        cfg["central"]["compute_scale"] = a.central_scale
    if a.bus:
        cfg["bus"] = a.bus
    if a.run_name:
        cfg["metrics"]["run_name"] = a.run_name

    import matplotlib
    if a.no_gui:
        matplotlib.use("Agg")
    from simulation import Simulation
    sim = Simulation(cfg)

    if a.no_gui:
        run_benchmark(sim)
    else:
        from visualizations.dashboard import Dashboard
        Dashboard(sim).run()
        finish(sim)


def run_benchmark(sim):
    n = len(sim.source)
    for i in range(n):
        r = sim.step(i)
        sizes = "  ".join(f"{REPS[m].code} {row['size_bytes']:>9,} B" for m, row in r.rows.items())
        print(f"frame {i + 1:>4}/{n}  {r.wall_s:5.2f} s   {sizes}")
    finish(sim)


def finish(sim):
    saved = sim.save()
    if not saved:
        return
    frames, summary, s = saved
    from visualizations.pipeline_diagram import overview
    from visualizations.report import make_report
    report = make_report(summary)
    overview(os.path.join(sim.out_dir, "pipelines.png"), s)
    print_summary(s, sim)
    print(f"\nSaved {frames}\n      {summary}\n      {report}\n      {os.path.join(sim.out_dir, 'pipelines.png')}")


def print_summary(s, sim):
    import numpy as np

    def f(v, fmt):
        return "n/a" if v != v else format(v, fmt)

    print(f"\nSummary over {int(s['frames'].max())} frames, link {sim.link.name}, "
          f"{sim.source.fps:g} Hz (times are this laptop x compute_scale)\n")
    print(f"{'':7}{'representation':<20}{'bytes/frame':>12}{'node ms':>9}{'link ms':>9}{'central ms':>11}"
          f"{'e2e ms':>8}{'obj F1':>8}{'mAP50':>7}{'occ mIoU':>9}{'seg mIoU':>9}{'saved':>7}")
    for _, r in s.iterrows():
        seg = r.get("seg_miou_run", np.nan)
        print(f"{r['code']:<7}{r['representation']:<20}{r['size_bytes']:>12,.0f}{r['node_ms']:>9.1f}"
              f"{r['link_ms']:>9.2f}{r['central_ms']:>11.1f}{r['latency_ms']:>8.0f}"
              f"{f(r['obj_f1'], '.2f'):>8}{f(r.get('map50', np.nan), '.2f'):>7}{f(r['occ_miou'], '.2f'):>9}"
              f"{f(seg, '.2f'):>9}{(f(r.get('central_saved_pct', np.nan), '.0f') + '%').replace('n/a%', 'n/a'):>7}")


if __name__ == "__main__":
    main()
