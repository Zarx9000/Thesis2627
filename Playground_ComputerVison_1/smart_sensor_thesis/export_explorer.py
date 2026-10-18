#!/usr/bin/env python3
"""
export_explorer.py -- Builds the interactive explorer page from real simulator output.

    python export_explorer.py                      # 16 sample frames of the default source
    python export_explorer.py --samples 24

Writes output/explorer/index.html (data inlined) plus output/explorer/frames/*.jpg|png.
Open index.html in a browser, or publish the folder. It uses the latest benchmark run
(summary.csv) and the latest sweep (sweep_summary.csv) found in output/.
"""

import argparse
import base64
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2              # noqa: E402
import numpy as np      # noqa: E402
import pandas as pd     # noqa: E402

from config import load_config                                   # noqa: E402
from metrics.links import LINKS                                  # noqa: E402
from representations import wire                                 # noqa: E402
from representations.events import render as render_events       # noqa: E402
from representations.segmentation import colorize                # noqa: E402

TEMPLATE = os.path.join(HERE, "visualizations", "explorer_template.html")
DISPLAY_W = 960


def latest(pattern):
    hits = sorted(glob.glob(os.path.join(HERE, "output", "*", pattern)), key=os.path.getmtime)
    return hits[-1] if hits else None


def save_jpg(path, rgb, w=DISPLAY_W, q=82):
    h = int(round(rgb.shape[0] * w / rgb.shape[1]))
    img = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])


def feature_heat(t):
    """Stage-1 encoder features (C, h, w) -> colour heat map of mean |activation|."""
    m = np.abs(t).mean(0)
    m = (m - m.min()) / (np.ptp(m) + 1e-9)
    return cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]


def grid_b64(g):
    return base64.b64encode(wire.pack_2bit(g)).decode()


def records(df):
    return json.loads(df.to_json(orient="records"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--config")
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from simulation import Simulation

    cfg = load_config(a.config)
    cfg["metrics"]["run_name"] = "_explorer_tmp"
    sim = Simulation(cfg)
    n = len(sim.source)
    picks = np.linspace(1, n - 1, a.samples).round().astype(int)

    out = os.path.join(HERE, "output", "explorer")
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    frames = []
    for k, i in enumerate(picks):
        sim.step(i - 1)                       # previous frame, so emulated events exist
        r = sim.step(i)
        f = r.frame
        tag = f"{k:02d}"
        save_jpg(os.path.join(out, "frames", f"{tag}_rgb.jpg"), f.rgb)
        ev = r.results["EVENT"].representation
        save_jpg(os.path.join(out, "frames", f"{tag}_events.jpg"), render_events(ev["events"], ev["shape"]), q=78)
        mask = r.results["MASK"].representation["mask"]
        cv2.imwrite(os.path.join(out, "frames", f"{tag}_mask.png"), colorize(mask)[:, :, ::-1])
        feat = r.outputs["FEATURES"].representation["tensors"][0]
        save_jpg(os.path.join(out, "frames", f"{tag}_feat.jpg"), feature_heat(feat), w=feat.shape[2] * 2)
        jpeg = wire.encode({"type": "rgb", "image": f.rgb}, f.idx, f.t, rgb_codec="jpeg", jpeg_quality=90)
        gt = sim.evaluator.gt_occupancy(f)
        frames.append({
            "idx": int(f.idx), "t": round(f.t, 2), "tag": tag,
            "n_events": int(len(ev["events"])),
            "feat_shapes": [list(t.shape) for t in r.outputs["FEATURES"].representation["tensors"]],
            "mask_shape": list(mask.shape),
            "objects": [{"c": o["class"], "b": [round(v, 1) for v in o["bbox"]], "p": round(o["confidence"], 2)}
                        for o in r.results["OBJECTS"].products["objects"]],
            "occ": grid_b64(r.results["OCCUPANCY"].products["occupancy"]),
            "gt": grid_b64(gt) if gt is not None else None,
            "occ_miou": r.rows["OCCUPANCY"]["occ_miou"],
            "bytes": {**{m: o.size_bytes for m, o in r.outputs.items()}, "JPEG": len(jpeg)},
            "node": {m: [[s, round(ms, 2)] for s, ms in o.stages] for m, o in r.outputs.items()},
            "central": {m: [["decode", round(c.decode_ms, 2)]] + [[s, round(ms, 2)] for s, ms in c.stages]
                        for m, c in r.results.items()},
        })
        print(f"  sample {k + 1}/{len(picks)} (frame {i})")

    spec = sim.central.spec
    H, W = sim.source.camera.shape
    data = {
        "source": sim.source.name, "fps": sim.source.fps, "n_frames": n,
        "orig": [W, H], "display_w": DISPLAY_W,
        "grid": {"nx": spec.nx, "nz": spec.nz, "res": spec.res, "x_min": spec.x_min, "x_max": spec.x_max,
                 "z_min": spec.z_min, "z_max": spec.z_max},
        "links": {k: {"rate": l.bit_rate, "eff": l.efficiency, "lat": l.latency_ms, "desc": l.description}
                  for k, l in LINKS.items()},
        "frames": frames,
        "summary": records(pd.read_csv(latest("summary.csv"))) if latest("summary.csv") else [],
        "sweep": records(pd.read_csv(latest("sweep_summary.csv"))) if latest("sweep_summary.csv") else [],
        "sweep_cfg": {"gops": cfg["sweep"]["node_effective_gops"], "budget": cfg["sweep"]["frame_budget_ms"]},
    }
    with open(TEMPLATE, encoding="utf-8") as fh:
        html = fh.read().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(html)

    import shutil
    shutil.rmtree(sim.out_dir, ignore_errors=True)
    print(f"\nSaved {os.path.join(out, 'index.html')}")


if __name__ == "__main__":
    main()
