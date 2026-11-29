"""
logger.py -- One row per (frame, representation), exported as CSV for the thesis.

frames.csv columns (the first five are the record of the thesis plan):
    representation, frame_id, latency_ms, size_bytes, accuracy,
    code, accuracy_metric, node_ms, link_ms, central_ms, decode_ms,
    has_objects, has_occupancy, obj_f1, occ_miou, occ_iou_free, occ_iou_occ, seg_miou,
    n_items, items_per_s, bytes_per_s, fits_link

latency_ms = node_ms + link_ms + central_ms (end to end, from image to central products).
accuracy   = the main score of the representation (named in accuracy_metric):
             objects -> obj_f1, everything with an occupancy grid -> occ_miou.

summary.csv: one row per representation (+ the R2+R3 bundle of the reference architecture)
with means, p95 latency, run-level mAP@0.5 and mIoU, and the central compute saved vs R0.
"""

import os

import numpy as np
import pandas as pd

from central_unit.pipelines import BUNDLES, ordered_modes
from representations import REPS


class MetricsLogger:
    def __init__(self, out_dir, link, fps):
        self.out_dir, self.link, self.fps = out_dir, link, fps
        self.rows = []

    def add(self, node_out, central_res, scores):
        mode = node_out.mode
        p = central_res.products
        rep = node_out.representation
        n_items = len(rep["events"]) if mode == "EVENT" else len(rep["objects"]) if mode == "OBJECTS" else np.nan
        if p.get("occupancy") is not None:
            acc, metric = scores["occ_miou"], "occ_miou"
        elif p.get("objects") is not None:
            acc, metric = scores["obj_f1"], "obj_f1"
        else:
            acc, metric = np.nan, ""
        row = {
            "representation": REPS[mode].label.replace(" ", "_"),
            "frame_id": node_out.frame_id,
            "latency_ms": node_out.node_ms + central_res.link_ms + central_res.central_ms,
            "size_bytes": node_out.size_bytes,
            "accuracy": acc,
            "code": REPS[mode].code,
            "mode": mode,
            "accuracy_metric": metric,
            "node_ms": node_out.node_ms,
            "link_ms": central_res.link_ms,
            "central_ms": central_res.central_ms,
            "decode_ms": central_res.decode_ms,
            "has_objects": p.get("objects") is not None,
            "has_occupancy": p.get("occupancy") is not None,
            **scores,
            "n_items": n_items,
            "items_per_s": n_items * self.fps,
            "bytes_per_s": node_out.size_bytes * self.fps,
            "fits_link": node_out.size_bytes <= self.link.bytes_per_frame(self.fps),
        }
        self.rows.append(row)
        return row

    def frame_table(self):
        return pd.DataFrame(self.rows)

    def summary(self, evaluator=None):
        df = self.frame_table()
        if df.empty:
            return df
        out = []
        for mode in ordered_modes(df["mode"].unique().tolist()):
            d = df[df["mode"] == mode]
            r = {
                "code": REPS[mode].code, "mode": mode, "representation": REPS[mode].label, "frames": len(d),
                "size_bytes": d["size_bytes"].mean(), "bytes_per_s": d["bytes_per_s"].mean(),
                "node_ms": d["node_ms"].mean(), "link_ms": d["link_ms"].mean(),
                "central_ms": d["central_ms"].mean(), "latency_ms": d["latency_ms"].mean(),
                "latency_p95_ms": d["latency_ms"].quantile(0.95),
                "has_objects": bool(d["has_objects"].any()), "has_occupancy": bool(d["has_occupancy"].any()),
                "obj_f1": d["obj_f1"].mean(), "occ_miou": d["occ_miou"].mean(), "seg_miou": d["seg_miou"].mean(),
                "items_per_s": d["items_per_s"].mean(), "fits_link_pct": 100 * d["fits_link"].mean(),
            }
            if evaluator is not None:
                r.update(evaluator.run_scores(mode))
            out.append(r)

        # Bundles: the node sends several representations of the same frame together
        for name, modes in BUNDLES.items():
            parts = [df[df["mode"] == m].set_index("frame_id") for m in modes]
            if any(p.empty for p in parts):
                continue
            ids = sorted(set.intersection(*(set(p.index) for p in parts)))
            parts = [p.loc[ids] for p in parts]
            size = sum(p["size_bytes"] for p in parts)
            # the node runs both networks one after the other; central stages are summed
            node = sum(p["node_ms"] for p in parts)
            link = self.link.transfer_ms(size)
            central = sum(p["central_ms"] for p in parts)
            r = {"code": name, "mode": "+".join(modes), "representation": "objects + occupancy",
                 "frames": len(ids), "size_bytes": size.mean(), "bytes_per_s": size.mean() * self.fps,
                 "node_ms": node.mean(), "link_ms": link.mean(), "central_ms": central.mean(),
                 "latency_ms": (node + link + central).mean(), "latency_p95_ms": (node + link + central).quantile(0.95),
                 "has_objects": True, "has_occupancy": True,
                 "obj_f1": parts[0]["obj_f1"].mean(), "occ_miou": parts[1]["occ_miou"].mean(),
                 "seg_miou": np.nan, "items_per_s": np.nan,
                 "fits_link_pct": 100 * (size <= self.link.bytes_per_frame(self.fps)).mean()}
            if evaluator is not None:
                r.update(map50=evaluator.run_scores(modes[0])["map50"], seg_miou_run=np.nan)
            out.append(r)

        s = pd.DataFrame(out)
        base = s.loc[s["mode"] == "RGB", "central_ms"]
        if len(base) and base.iloc[0] > 0:
            s["central_saved_pct"] = 100 * (1 - s["central_ms"] / base.iloc[0])
            # saving compute only counts if the central unit still gets a product out of it
            s.loc[~(s["has_objects"] | s["has_occupancy"]), "central_saved_pct"] = np.nan
        return s

    def save(self, evaluator=None):
        os.makedirs(self.out_dir, exist_ok=True)
        frames = os.path.join(self.out_dir, "frames.csv")
        summary = os.path.join(self.out_dir, "summary.csv")
        self.frame_table().to_csv(frames, index=False)
        s = self.summary(evaluator)
        s.to_csv(summary, index=False)
        return frames, summary, s
