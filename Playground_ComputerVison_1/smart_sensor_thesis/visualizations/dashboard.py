"""
dashboard.py -- Live view of one scene in every representation.

    top     R0 RGB | R1 events | R2 objects | R3 occupancy grid
    middle  bytes per frame (vs the link budget) | latency node + link + central | scores
    bottom  node / central split of the selected representation | bandwidth over time

Keys:  space play/pause   right next frame   0-5 select R0..R5 for the split view
       l next link preset   s save CSV now   q quit (CSV is saved on exit too)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from central_unit.pipelines import CUTS
from metrics.links import LINKS
from representations import REPS
from representations.events import render as render_events
from visualizations.pipeline_diagram import draw_live, fmt_bytes

OCC_CMAP = ListedColormap(["#23232f", "#d6d9e0", "#e11d48"])     # unknown, free, occupied


def _img(ax, img, title):
    ax.clear()
    ax.imshow(img)
    ax.set_title(title, fontsize=9, loc="left")
    ax.axis("off")


def _na(ax, title, text):
    ax.clear()
    ax.set_title(title, fontsize=9, loc="left")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9, color="#6b7280", transform=ax.transAxes)
    ax.axis("off")


class Dashboard:
    def __init__(self, sim):
        self.sim = sim
        self.i = 0
        self.playing = True
        self.selected = "OBJECTS" if "OBJECTS" in sim.modes else sim.modes[0]
        self.history = {m: [] for m in sim.modes}
        self.last = None
        self.link_names = list(LINKS)

        plt.rcParams["toolbar"] = "None"
        self.fig = plt.figure(figsize=(17, 9.6))
        gs = self.fig.add_gridspec(4, 5, height_ratios=[1, 1, 1.05, 1.0], width_ratios=[1, 1, 1, 1, 1.15],
                                   hspace=0.5, wspace=0.35, left=0.075, right=0.985, top=0.94, bottom=0.04)
        self.ax_rgb = self.fig.add_subplot(gs[0, :2])
        self.ax_obj = self.fig.add_subplot(gs[0, 2:4])
        self.ax_evt = self.fig.add_subplot(gs[1, :2])
        self.ax_txt = self.fig.add_subplot(gs[1, 2:4])
        self.ax_occ = self.fig.add_subplot(gs[:2, 4])
        self.ax_bw = self.fig.add_subplot(gs[2, :2])
        self.ax_lat = self.fig.add_subplot(gs[2, 2:4])
        self.ax_hist = self.fig.add_subplot(gs[2:, 4])
        self.ax_pipe = self.fig.add_subplot(gs[3, :4])
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", lambda e: setattr(self, "closed", True))
        self.closed = False

    # ── controls ────────────────────────────────────────────────────────────
    def on_key(self, e):
        k = e.key
        if k == " ":
            self.playing = not self.playing
            if self.playing and self.i >= len(self.sim.source):
                self.i = 0
        elif k == "right":
            self.playing = False
            self.step_once = True
        elif k in "012345" and len(k) == 1:
            mode = [m for m in REPS if REPS[m].code == f"R{k}"][0]
            if mode in self.sim.modes:
                self.selected = mode
                self.redraw()
        elif k == "l":
            nxt = self.link_names[(self.link_names.index(self.sim.link.name) + 1) % len(self.link_names)]
            self.sim.set_link(nxt)
            if self.last:     # recompute link times of the shown frame
                for m, cr in self.last.results.items():
                    cr.link_ms = self.sim.link.transfer_ms(cr.size_bytes)
            self.redraw()
        elif k == "s":
            self.save()
        elif k == "q":
            plt.close(self.fig)

    def save(self):
        r = self.sim.save()
        if r:
            print(f"Saved {r[0]}\n      {r[1]}")

    # ── main loop ───────────────────────────────────────────────────────────
    def run(self):
        self.step_once = False
        plt.show(block=False)
        while not self.closed:
            if (self.playing or self.step_once) and self.i < len(self.sim.source):
                self.step_once = False
                self.last = self.sim.step(self.i)
                for m in self.sim.modes:
                    row = self.last.rows.get(m)
                    self.history[m].append((self.i, row["size_bytes"] if row else np.nan))
                self.i += 1
                self.redraw()
                if self.i >= len(self.sim.source):
                    self.playing = False
                    print("End of the source: press space to replay, q to quit.")
            plt.pause(0.02)
        self.save()

    # ── drawing ─────────────────────────────────────────────────────────────
    def redraw(self):
        r = self.last
        if r is None:
            return
        f = r.frame
        sim = self.sim
        self.fig.suptitle(f"{sim.source.name}   frame {f.idx + 1}/{len(sim.source)}   t = {f.t:.2f} s   "
                          f"link: {sim.link.description}   (space play/pause, right step, 0-5 split view, "
                          f"l link, q quit)", fontsize=10)

        # R0
        if "RGB" in r.outputs:
            _img(self.ax_rgb, f.rgb, f"R0 raw RGB   {fmt_bytes(r.outputs['RGB'].size_bytes)}/frame")
        else:
            _img(self.ax_rgb, f.rgb, "camera image")

        # R1
        if "EVENT" in r.results:
            rep = r.results["EVENT"].representation
            n = len(rep["events"])
            _img(self.ax_evt, render_events(rep["events"], rep["shape"]),
                 f"R1 events   {n:,} ev   {fmt_bytes(r.outputs['EVENT'].size_bytes)}/frame"
                 f"{'' if f.events is not None else ' (emulated)'}")
        else:
            _na(self.ax_evt, "R1 events", "no events for this frame\n(first frame, or the source is not a video)"
                if "EVENT" in sim.modes else "mode not enabled")

        # R2: objects as the central unit received them
        objs, src = None, None
        for m in ("OBJECTS", "RGB"):
            if m in r.results and r.results[m].products.get("objects") is not None:
                objs, src = r.results[m].products["objects"], m
                break
        if objs is not None:
            ax = self.ax_obj
            _img(ax, (f.rgb * 0.45).astype(np.uint8),
                 f"R2 objects   {len(objs)} obj" + (f"   {fmt_bytes(r.outputs['OBJECTS'].size_bytes)}/frame"
                                                    if src == "OBJECTS" else "   (from R0 at central)"))
            for o in objs:
                x, y, w, h = o["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#facc15", lw=1.2))
                ax.text(x, y - 2, f"{o['class']} {o['confidence']:.2f}", color="#facc15", fontsize=6.5, va="bottom")
            for g in f.gt.get("boxes", []):
                x, y, w, h = g["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#22d3ee", lw=0.7, ls="--"))
        else:
            _na(self.ax_obj, "R2 objects", "mode not enabled")

        # R3: occupancy grid as received, with the ground truth outline
        grid, src = None, None
        for m in ("OCCUPANCY", "MASK", "FEATURES", "RGB"):
            if m in r.results and r.results[m].products.get("occupancy") is not None:
                grid, src = r.results[m].products["occupancy"], m
                break
        ax = self.ax_occ
        if grid is not None:
            spec = sim.central.spec
            ax.clear()
            ax.imshow(grid + 1, cmap=OCC_CMAP, vmin=0, vmax=2, extent=spec.extent, interpolation="nearest")
            gt = sim.evaluator.gt_occupancy(f)
            if gt is not None:
                over = np.zeros(gt.shape + (4,))
                over[gt == 1] = (0.13, 0.83, 0.93, 0.9)
                ax.imshow(over, extent=spec.extent, interpolation="nearest")
            ax.plot([0], [0.4], marker="^", color="#22c55e", ms=9)
            sz = f"{fmt_bytes(r.outputs['OCCUPANCY'].size_bytes)}/frame" if src == "OCCUPANCY" else f"(from {REPS[src].code})"
            score = r.rows.get(src, {}).get("occ_miou", np.nan)
            ax.set_title(f"R3 occupancy   {sz}   mIoU {score:.2f}" if score == score else f"R3 occupancy   {sz}",
                         fontsize=9, loc="left")
            ax.set_xlabel("x (m)   grey free, red occupied, dark unknown" +
                          ("\ncyan = ground-truth obstacles" if gt is not None else ""), fontsize=7.5)
            ax.tick_params(labelsize=7)
        else:
            _na(ax, "R3 occupancy", "mode not enabled")

        self._bandwidth(r)
        self._latency(r)
        self._scores(r)
        if self.selected in r.outputs and self.selected in r.results:
            draw_live(self.ax_pipe, r.outputs[self.selected], r.results[self.selected], sim.link)
        else:
            _na(self.ax_pipe, "", f"{REPS[self.selected].code} has no output for this frame")
        self._history()
        self.fig.canvas.draw_idle()

    def _bandwidth(self, r):
        ax = self.ax_bw
        ax.clear()
        names, sizes, colors = [], [], []
        for m in self.sim.modes:
            if m in r.outputs:
                names.append(f"{REPS[m].code} {REPS[m].label}")
                sizes.append(r.outputs[m].size_bytes)
                colors.append(REPS[m].color)
        if "OBJECTS" in r.outputs and "OCCUPANCY" in r.outputs:
            names.append("R2+R3 bundle")
            sizes.append(r.outputs["OBJECTS"].size_bytes + r.outputs["OCCUPANCY"].size_bytes)
            colors.append("#111827")
        y = np.arange(len(names))[::-1]
        ax.barh(y, sizes, color=colors, height=0.65)
        ax.set_xscale("log")
        ax.set_yticks(y, names, fontsize=8)
        for yy, s in zip(y, sizes):
            ax.text(s * 1.15, yy, fmt_bytes(s), va="center", fontsize=8)
        budget = self.sim.link.bytes_per_frame(self.sim.source.fps)
        ax.axvline(budget, color="#dc2626", ls="--", lw=1)
        ax.text(budget, len(names) - 0.4, f" {self.sim.link.name} budget @ {self.sim.source.fps:g} Hz",
                color="#dc2626", fontsize=7.5, va="bottom")
        ax.set_xlim(10, max(max(sizes) * 6, budget * 3) if sizes else 1e7)
        ax.set_title("Bytes per frame on the link (log scale)", fontsize=9, loc="left")
        ax.tick_params(axis="x", labelsize=7.5)

    def _latency(self, r):
        ax = self.ax_lat
        ax.clear()
        modes = [m for m in self.sim.modes if m in r.results]
        y = np.arange(len(modes))[::-1]
        node = np.array([r.outputs[m].node_ms for m in modes])
        link = np.array([r.results[m].link_ms for m in modes])
        cen = np.array([r.results[m].central_ms for m in modes])
        ax.barh(y, node, color="#60a5fa", label="node", height=0.65)
        ax.barh(y, link, left=node, color="#111827", label="link", height=0.65)
        ax.barh(y, cen, left=node + link, color="#fbbf24", label="central", height=0.65)
        ax.set_yticks(y, [REPS[m].code for m in modes], fontsize=8)
        period = 1000 / self.sim.source.fps
        ax.axvline(period, color="#dc2626", ls="--", lw=1)
        ax.text(period, len(modes) - 0.4, f" {period:.0f} ms frame period", color="#dc2626", fontsize=7.5, va="bottom")
        ax.legend(fontsize=7, loc="lower right")
        ax.set_title("Latency per frame (ms, this laptop)", fontsize=9, loc="left")
        ax.tick_params(axis="x", labelsize=7.5)

    def _scores(self, r):
        ax = self.ax_txt
        ax.clear()
        ax.axis("off")
        ax.set_title("What the central unit can do with it", fontsize=9, loc="left")
        lines = [f"{'':4}{'objects':>9}{'occup.':>8}{'score':>14}"]
        for m in self.sim.modes:
            if m not in r.results:
                lines.append(f"{REPS[m].code:4}{'-':>9}{'-':>8}{'no data':>14}")
                continue
            p = r.results[m].products
            row = r.rows.get(m, {})
            acc, metric = row.get("accuracy", np.nan), row.get("accuracy_metric", "")
            score = f"{metric} {acc:.2f}" if acc == acc else "n/a"
            lines.append(f"{REPS[m].code:4}{'yes' if p.get('objects') is not None else 'no':>9}"
                         f"{'yes' if p.get('occupancy') is not None else 'no':>8}{score:>14}")
        lines += ["", f"selected: {REPS[self.selected].code} {REPS[self.selected].label}",
                  *_wrap(CUTS[self.selected]["note"], 44)]
        ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8, va="top", transform=ax.transAxes)

    def _history(self):
        ax = self.ax_hist
        ax.clear()
        fps = self.sim.source.fps
        for m in self.sim.modes:
            h = [(i, s) for i, s in self.history[m] if s == s]
            if h:
                i, s = zip(*h)
                ax.plot(i, np.array(s) * fps * 8 / 1e6, color=REPS[m].color, lw=1.2, label=REPS[m].code)
        ax.axhline(self.sim.link.bit_rate * self.sim.link.efficiency / 1e6, color="#dc2626", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("frame", fontsize=7.5)
        ax.set_title("Bandwidth over time (Mbit/s)", fontsize=9, loc="left")
        ax.legend(fontsize=6.5, ncol=3, loc="lower left")
        ax.tick_params(labelsize=7)


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur]
