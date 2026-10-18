#!/usr/bin/env python3
"""
run_sim.py -- Simulated KITTI camera stream -> smart camera node -> BEV map.

One front camera (KITTI image_02) is replayed at its real 10 Hz timestamps.
Per frame:

    camera --> node: depth + segmentation --> encode (mode) --> link --> central: decode + lift --> BEV
    LiDAR  ----------------------------------------------------------------------------------> ground-truth BEV

DATA (one-time, needs a free KITTI account, cvlibs.net/datasets/kitti/raw_data.php):
    1. 2011_09_26_drive_0005 -> [synced+rectified data]  (2011_09_26_drive_0005_sync.zip)
    2. 2011_09_26_calib.zip
    Unzip both into data/kitti_raw/ so you get data/kitti_raw/2011_09_26/...

HOW TO RUN (from the project folder; --seq defaults to drive 0005 above):
    python bev_sim/run_sim.py                          # interactive player
    python bev_sim/run_sim.py --mode polar --speed 0.5 # start settings for the player
    python bev_sim/run_sim.py --frames 20 --no-gui --save-video bev_sim/output/demo.mp4
    python bev_sim/run_sim.py --compare                # table of all node modes
    python bev_sim/run_sim.py --check-calib            # LiDAR drawn on the image
    python bev_sim/run_sim.py --seq data/kitti_raw/2011_09_26/2011_09_26_drive_0001_sync   # other drive

PLAYER CONTROLS (buttons and sliders at the bottom of the window, or keys):
    space        play / pause (at the end: replay from the start)
    left/right   one frame back / forward (pauses)
    down/up      skip back / forward by the 'skip (s)' amount
    home         restart from frame 1
    1 2 3 4      node mode raw / full / grid64 / polar
    - / +        slower / faster
    l            LiDAR obstacle outline on the predicted BEV on / off
    frame slider jump to any frame

Pass 1 runs the models once per frame and caches the result in bev_sim/cache/
(a few seconds per frame on a CPU). The player then replays the cache in real time.
"""

import argparse
import csv
import os
import time

import matplotlib
import numpy as np

import bev
from bev import Fov, X_MAX, X_MIN, Z_MAX, Z_MIN
from kitti_raw import CameraStream
from node import CLEAR, GRID, MODES, N_SECTORS, central_bev, dequantise_uint8, node_encode
from perception import load_cached, precompute

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")
DEFAULT_SEQ = os.path.join(HERE, "..", "data", "kitti_raw", "2011_09_26", "2011_09_26_drive_0005_sync")
FRAME_PERIOD_MS = 100.0      # KITTI camera runs at 10 Hz
SPEED_MIN, SPEED_MAX = 0.1, 4.0
DISPLAY_SHRINK = 2           # camera-sized panels are drawn at 1/2 resolution (~ their size on screen)
METRIC_KEYS = ("occ_f1", "free_iou", "near_recall")

BG    = "#12121f"
BG_AX = "#0a0a18"
BG_W  = "#1e1e3a"            # widget background
BG_WH = "#34346a"            # widget hover
FG    = "white"
GREY  = "#777788"

# Cityscapes colours (same as segmentation/seg_live.py)
SEG_COLORS = np.array([
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
], dtype=np.uint8)

PAYLOAD_TITLES = {
    "raw":    "Payload: raw RGB (central unit runs the models)",
    "full":   "Payload: full-res float16 depth + class map",
    "grid64": f"Payload: {GRID}x{GRID} uint8 depth (+ 4-bit classes)",
    "polar":  f"Payload: {N_SECTORS}-sector obstacle list",
}


# ─────────────────────────────────────────────────────────────────────────────
# One simulation step
# ─────────────────────────────────────────────────────────────────────────────

def simulate(frame, cached, mode, K, fov, gt=None):
    """
    Node encode -> central decode -> BEV, scored against the LiDAR BEV.
    Returns (n_bytes, pred, gt, metrics, view); view is the small payload
    content to draw (None for raw/full, which are drawn from the frame itself).
    """
    groups = bev.CITYSCAPES_TO_GROUP[cached["classes"]]
    payload = node_encode(mode, frame.rgb, cached["depth"], groups, K, fov)
    pred = central_bev(payload, K, fov)
    if gt is None:
        gt = bev.gt_bev(frame.lidar, K, frame.rgb.shape, fov)
    if mode == "grid64":
        view = dequantise_uint8(payload.data["depth_u8"])
    elif mode == "polar":
        view = (payload.data["ranges"], payload.data["classes"])
    else:
        view = None
    return payload.n_bytes, pred, gt, bev.compare(pred, gt, fov), view


def link_ms(n_bytes, link_mbps):
    return n_bytes * 8 / (link_mbps * 1e6) * 1000


# ─────────────────────────────────────────────────────────────────────────────
# GUI: panels
# ─────────────────────────────────────────────────────────────────────────────

def style_img_ax(ax, label):
    ax.set_facecolor(BG_AX)
    ax.axis("off")
    ax.set_title(label, color=GREY, fontsize=8, pad=3, loc="left")


def style_chart_ax(ax, title):
    ax.set_facecolor(BG_AX)
    ax.set_title(title, color=FG, fontsize=8, pad=4)
    ax.tick_params(colors=GREY, labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a4a")


def style_bev_ax(ax, title, fov):
    import matplotlib.patches as mpatches
    style_chart_ax(ax, title)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(-3, Z_MAX)
    ax.set_xlabel("x  lateral (m)", color=GREY, fontsize=7)
    ax.set_ylabel("z  forward (m)", color=GREY, fontsize=7)
    for a in (fov.a_min, fov.a_max):
        ax.plot([0, 60 * np.sin(a)], [0, 60 * np.cos(a)], color=GREY, lw=0.7, ls="--")
    ax.add_patch(mpatches.Rectangle((-0.8, -3.0), 1.6, 3.0, color=FG))   # ego car, camera at z=0


def build_gui(plt, img_shape, fov, n_frames, controls):
    """All panels. With controls=True, the bottom strip is left free for the player widgets."""
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as mpatches

    bottom = 0.22 if controls else 0.08
    fig = plt.figure(figsize=(18, 11 if controls else 10), facecolor=BG)
    fig.canvas.manager.set_window_title("KITTI camera -> smart node -> BEV")
    gs = gridspec.GridSpec(
        2, 3, figure=fig, height_ratios=[1, 2.3],
        left=0.04, right=0.98, top=0.93, bottom=bottom, hspace=0.18, wspace=0.18,
    )
    H, W = img_shape
    dummy_rgb = np.zeros((H, W, 3), np.uint8)
    h = dict(fig=fig)

    ax_cam = fig.add_subplot(gs[0, 0])
    style_img_ax(ax_cam, "Camera + segmentation (node)")
    h["im_cam"] = ax_cam.imshow(dummy_rgb, aspect="auto", interpolation="nearest")

    ax_depth = fig.add_subplot(gs[0, 1])
    style_img_ax(ax_depth, "Predicted depth (node), 0-50 m")
    h["im_depth"] = ax_depth.imshow(np.zeros((H, W)), cmap="magma_r", vmin=0, vmax=50, aspect="auto",
                                    interpolation="nearest")

    # Payload panel: an image axes (raw/full/grid64) and a bar axes (polar) in
    # the same slot; the mode decides which one is visible.
    ax_pay = fig.add_subplot(gs[0, 2])
    style_img_ax(ax_pay, "")
    h["ax_pay"] = ax_pay
    h["im_pay"] = ax_pay.imshow(np.zeros((H, W)), cmap="magma_r", vmin=0, vmax=50,
                                aspect="auto", interpolation="nearest")

    ax_polar = fig.add_subplot(gs[0, 2])
    style_chart_ax(ax_polar, PAYLOAD_TITLES["polar"])
    deg = np.degrees(np.linspace(fov.a_min, fov.a_max, N_SECTORS + 1))
    h["bars"] = ax_polar.bar((deg[:-1] + deg[1:]) / 2, np.zeros(N_SECTORS), width=np.diff(deg) * 0.9)
    ax_polar.set_xlim(deg[0], deg[-1])
    ax_polar.set_ylim(0, Z_MAX)
    ax_polar.set_xlabel("bearing (deg, + = right)", color=GREY, fontsize=7)
    ax_polar.set_ylabel("range (m)", color=GREY, fontsize=7)
    h["ax_polar"] = ax_polar

    extent = (X_MIN, X_MAX, Z_MIN, Z_MAX)
    dummy_bev = np.zeros((bev.NZ, bev.NX, 3), np.uint8)

    ax_pred = fig.add_subplot(gs[1, 0])
    style_bev_ax(ax_pred, "", fov)
    h["ax_pred"] = ax_pred
    h["im_pred"] = ax_pred.imshow(dummy_bev, extent=extent, origin="upper", zorder=0, interpolation="nearest")
    # LiDAR obstacle outline drawn over the prediction (transparent except the ring)
    h["im_pred_gt"] = ax_pred.imshow(np.zeros((bev.NZ, bev.NX, 4), np.uint8), extent=extent, origin="upper",
                                     zorder=1, interpolation="nearest")

    ax_gt = fig.add_subplot(gs[1, 1])
    style_bev_ax(ax_gt, "BEV ground truth  (LiDAR, same field of view)", fov)
    h["im_gt"] = ax_gt.imshow(dummy_bev, extent=extent, origin="upper", zorder=0, interpolation="nearest")

    right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 2], hspace=0.3,
                                             height_ratios=[1, 1.3])
    ax_chart = fig.add_subplot(right[0])
    style_chart_ax(ax_chart, "")
    ax_chart.set_xlim(0, n_frames + 1)
    ax_chart.set_ylim(0, 1)
    ax_chart.set_xlabel("frame", color=GREY, fontsize=7)
    ax_chart.grid(True, alpha=0.15, color="#2a2a4a")
    h["ax_chart"] = ax_chart
    h["lines"] = {
        "occ_f1":      ax_chart.plot([], [], color="#4fc3f7", lw=1.5, marker=".", ms=3, label="obstacle F1 (1 m)")[0],
        "free_iou":    ax_chart.plot([], [], color="#81c784", lw=1.5, marker=".", ms=3, label="free-space IoU")[0],
        "near_recall": ax_chart.plot([], [], color="#ff8a65", lw=1.5, marker=".", ms=3, label="nearest-obstacle recall")[0],
    }
    h["cursor"] = ax_chart.axvline(1, color=FG, lw=0.8, alpha=0.6)
    ax_chart.legend(fontsize=7, framealpha=0, labelcolor=FG, loc="lower left")

    ax_stats = fig.add_subplot(right[1])
    ax_stats.set_facecolor(BG_AX)
    ax_stats.axis("off")
    h["stats"] = ax_stats.text(
        0.02, 0.98, "Waiting for first frame...", transform=ax_stats.transAxes,
        color=FG, fontsize=8, va="top", fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="#16163a", alpha=0.7),
    )

    patches = [mpatches.Patch(color=bev.STATE_COLORS[s] / 255, label=bev.STATE_NAMES[s])
               for s in range(1, len(bev.STATE_NAMES))]
    patches.append(mpatches.Patch(facecolor="none", edgecolor=FG, label="LiDAR obstacle outline"))
    fig.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, bottom - 0.065),
               ncol=len(patches), fontsize=8, framealpha=0, labelcolor=FG)

    h["title"] = fig.text(0.5, 0.965, "", ha="center", color=FG, fontsize=11, fontweight="bold")
    return h


def shrink(img, factor=DISPLAY_SHRINK, nearest=False):
    """Downscale an image to roughly its on-screen size, so drawing it is cheap."""
    import cv2
    ih, iw = img.shape[:2]
    return cv2.resize(img, (iw // factor, ih // factor),
                      interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def update_gui(h, mode, frame, cached, n_bytes, view, pred, gt, m, hist, n_frames, args, status, lidar_outline=True):
    """
    Update every panel for one frame. hist = per-frame metric arrays of the current mode
    (NaN = not computed yet). lidar_outline draws the LiDAR obstacles over the predicted BEV.
    """
    rgb = shrink(frame.rgb)
    seg = SEG_COLORS[shrink(cached["classes"], nearest=True)]
    depth = shrink(cached["depth"])
    h["im_cam"].set_data((0.55 * rgb + 0.45 * seg).astype(np.uint8))
    h["im_depth"].set_data(depth)

    # ── payload panel ────────────────────────────────────────────────────────
    h["ax_pay"].set_visible(mode != "polar")
    h["ax_polar"].set_visible(mode == "polar")
    if mode == "polar":
        ranges, classes = view
        for bar, code, cls in zip(h["bars"], ranges, classes):
            clear = code == CLEAR
            bar.set_height(Z_MAX if clear else code / 100)
            bar.set_color(bev.STATE_COLORS[bev.FREE if clear else cls] / 255)
            bar.set_alpha(0.25 if clear else 1.0)
    else:
        img = {"raw": rgb, "full": depth, "grid64": view}[mode]
        ih, iw = img.shape[:2]
        h["im_pay"].set_data(img)
        h["im_pay"].set_extent((-0.5, iw - 0.5, ih - 0.5, -0.5))
        h["ax_pay"].set_xlim(-0.5, iw - 0.5)
        h["ax_pay"].set_ylim(ih - 0.5, -0.5)
        h["ax_pay"].set_title(PAYLOAD_TITLES[mode], color=GREY, fontsize=8, pad=3, loc="left")

    # ── BEV maps ─────────────────────────────────────────────────────────────
    h["im_pred"].set_data(bev.colorize(pred))
    h["im_gt"].set_data(bev.colorize(gt))
    ring = np.zeros((bev.NZ, bev.NX, 4), np.uint8)
    if lidar_outline:
        ring[bev.outline(np.isin(gt, bev.OCCUPIED))] = (255, 255, 255, 255)
    h["im_pred_gt"].set_data(ring)
    title = f"BEV from node output  (mode: {mode})"
    if lidar_outline:
        title += "   white outline = LiDAR obstacles"
    h["ax_pred"].set_title(title, color=FG, fontsize=8, pad=4)

    # ── chart ────────────────────────────────────────────────────────────────
    xs = np.arange(1, n_frames + 1)
    for key, line in h["lines"].items():
        line.set_data(xs, hist[key])
    h["cursor"].set_xdata([frame.idx + 1, frame.idx + 1])
    h["ax_chart"].set_title(f"Accuracy vs LiDAR per frame  (mode: {mode})", color=FG, fontsize=8, pad=4)

    # ── stats ────────────────────────────────────────────────────────────────
    t_link = link_ms(n_bytes, args.link_mbps)
    saturated = "  <-- LINK TOO SLOW" if t_link > FRAME_PERIOD_MS else ""
    fmt = lambda v, f: "  n/a" if np.isnan(v) else format(v, f)
    h["stats"].set_text(
        f"Frame {frame.idx + 1}/{n_frames}    t = {frame.t:6.2f} s\n"
        f"\n"
        f"Node payload ({mode})  {n_bytes:>10,} B\n"
        f"  at 10 Hz            {n_bytes * 80 / 1e6:10.2f} Mbit/s\n"
        f"  link {args.link_mbps:g} Mbit/s     {t_link:10.2f} ms{saturated}\n"
        f"Model time (laptop, not GAP9)\n"
        f"  depth {cached['depth_ms']:5.0f} ms   seg {cached['seg_ms']:5.0f} ms\n"
        f"\n"
        f"vs LiDAR ground truth\n"
        f"  obstacle F1 (1 m)    {fmt(m['occ_f1'], '.2f')}\n"
        f"  free-space IoU       {fmt(m['free_iou'], '.2f')}\n"
        f"  nearest obst. error  {fmt(m['near_err_m'], '.2f')} m\n"
        f"  nearest obst. recall {fmt(m['near_recall'], '.2f')}\n"
        f"\n"
        f"{status}"
    )
    h["title"].set_text(
        f"KITTI {args.seq_name}  |  frame {frame.idx + 1}/{n_frames}  t={frame.t:.1f} s  |  "
        f"node mode '{mode}': {n_bytes:,} B/frame"
    )


def grab(fig):
    """Current figure as a BGR image for cv2.VideoWriter."""
    import cv2
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


# ─────────────────────────────────────────────────────────────────────────────
# Interactive player
# ─────────────────────────────────────────────────────────────────────────────

class Player:
    """
    Plays the cached sequence like a video player. A GUI timer checks a
    playback clock (t_sim = t_anchor + wall_elapsed * speed) and shows the
    newest frame that is due; if drawing is slower than the camera, frames are
    skipped rather than slowing the clock down. Every (mode, frame) result is
    computed once and remembered, so stepping back or switching modes is fast.

    Drawing uses blitting: a full redraw of this figure takes ~200 ms, so the
    static parts (axes, labels, buttons) are drawn once and saved as a
    background image; per frame only the changing artists are drawn on top of
    it (like keeping a static framebuffer and only updating dirty regions).
    """

    def __init__(self, plt, stream, cache_dir, n, fov, args):
        self.plt, self.stream, self.cache_dir, self.n, self.fov, self.args = \
            plt, stream, cache_dir, n, fov, args
        self.t = stream.t[:n]
        self.idx = 0
        self.mode = args.mode
        self.speed = float(np.clip(args.speed, SPEED_MIN, SPEED_MAX))
        self.skip_s = 1.0
        self.playing = True
        self.dropped = 0
        self.lidar_outline = True         # LiDAR obstacles outlined on the predicted BEV
        self.memo = {}                    # (mode, idx) -> (n_bytes, pred, metrics, view)
        self.gt = {}                      # idx -> LiDAR BEV
        self.hist = {md: {k: np.full(n, np.nan) for k in METRIC_KEYS} for md in MODES}
        self._syncing = False             # True while the code (not the user) moves the slider

        # Free the arrow / home / l keys from matplotlib's built-in shortcuts
        for key in ("keymap.back", "keymap.forward", "keymap.home", "keymap.yscale"):
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("left", "right", "home", "l")]

        self.h = build_gui(plt, stream.img_shape, fov, n, controls=True)
        self.fig = self.h["fig"]
        self._build_controls()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        # Blitting: dynamic artists are left out of full redraws (animated=True)
        # and drawn by _draw_dynamic on top of the saved background instead.
        self.bg = None
        for a in self._dynamic_artists(all_modes=True):
            a.set_animated(True)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)

        self.render(0, full=True)
        self._anchor()
        self.timer = self.fig.canvas.new_timer(interval=20)
        self.timer.add_callback(self._tick)
        self.timer.start()

    # ── widgets ──────────────────────────────────────────────────────────────
    def _button(self, rect, label, callback):
        from matplotlib.widgets import Button
        b = Button(self.fig.add_axes(rect), label, color=BG_W, hovercolor=BG_WH)
        b.label.set_color(FG)
        b.label.set_fontsize(9)
        b.on_clicked(lambda _event: callback())
        return b

    def _slider(self, rect, label, vmin, vmax, vinit, step, fmt, callback):
        from matplotlib.widgets import Slider
        ax = self.fig.add_axes(rect, facecolor=BG_W)
        s = Slider(ax, label, vmin, vmax, valinit=vinit, valstep=step, valfmt=fmt,
                   color="#4fc3f7", track_color=BG_W)
        s.label.set_color(FG)
        s.valtext.set_color(FG)
        s.on_changed(callback)
        return s

    def _build_controls(self):
        from matplotlib.widgets import RadioButtons, TextBox

        # Node mode selector (left)
        ax_mode = self.fig.add_axes([0.015, 0.012, 0.075, 0.115], facecolor=BG_W)
        ax_mode.set_title("node mode", color=FG, fontsize=8, pad=3)
        self.radio = RadioButtons(ax_mode, MODES, active=MODES.index(self.mode),
                                  label_props={"color": [FG] * len(MODES), "fontsize": [9] * len(MODES)},
                                  radio_props={"facecolor": "#4fc3f7", "edgecolor": FG})
        self.radio.on_clicked(self.set_mode)

        # Frame scrubber (drawn by blitting, so it must not trigger full redraws itself)
        self.frame_slider = self._slider([0.17, 0.112, 0.62, 0.022], "frame", 1, self.n, 1, 1, "%d",
                                         self._on_frame_slider)
        self.frame_slider.drawon = False

        # Transport buttons
        y, hb = 0.058, 0.038
        self.b_restart = self._button([0.17, y, 0.06, hb], "|<  restart", self.restart)
        self.b_back    = self._button([0.24, y, 0.07, hb], "", lambda: self.skip(-1))
        self.b_prev    = self._button([0.32, y, 0.07, hb], "<  frame", lambda: self.step(-1))
        self.b_play    = self._button([0.40, y, 0.08, hb], "", self.toggle)
        self.b_next    = self._button([0.49, y, 0.07, hb], "frame  >", lambda: self.step(+1))
        self.b_fwd     = self._button([0.57, y, 0.07, hb], "", lambda: self.skip(+1))

        ax_skip = self.fig.add_axes([0.72, y, 0.05, hb])
        self.skip_box = TextBox(ax_skip, "skip (s) ", initial=f"{self.skip_s:g}",
                                color=BG_W, hovercolor=BG_WH)
        self.skip_box.label.set_color(FG)
        self.skip_box.text_disp.set_color(FG)
        self.skip_box.on_submit(self._on_skip_submit)

        # Playback speed
        self.speed_slider = self._slider([0.17, 0.015, 0.40, 0.022], "speed", SPEED_MIN, SPEED_MAX,
                                         self.speed, 0.05, "x%.2f", self.set_speed)

        self.b_outline = self._button([0.64, 0.010, 0.13, 0.034], "", self.toggle_outline)

        self.fig.text(
            0.80, 0.012,
            "keys:\n"
            "  space       play / pause\n"
            "  left/right  frame -/+\n"
            "  down/up     skip -/+\n"
            "  home        restart\n"
            "  1-4         node mode\n"
            "  - / +       speed\n"
            "  l           LiDAR outline",
            color=GREY, fontsize=8, fontfamily="monospace", va="bottom",
        )
        self._update_labels()

    def _update_labels(self):
        """Set button labels; returns True if any changed (they are static, so that needs a full redraw)."""
        at_end = self.idx >= self.n - 1
        new = {
            self.b_play: "||  pause" if self.playing else ("replay" if at_end else ">  play"),
            self.b_back: f"<<  {self.skip_s:g} s",
            self.b_fwd:  f"{self.skip_s:g} s  >>",
            self.b_outline: f"LiDAR outline: {'on' if self.lidar_outline else 'off'}",
        }
        changed = False
        for button, text in new.items():
            if button.label.get_text() != text:
                button.label.set_text(text)
                changed = True
        return changed

    # ── blitting ─────────────────────────────────────────────────────────────
    def _dynamic_artists(self, all_modes=False):
        h, s = self.h, self.frame_slider
        arts = [h["im_cam"], h["im_depth"], h["im_pred"], h["im_pred_gt"], h["im_gt"], *h["lines"].values(),
                h["cursor"], h["stats"], h["title"]]
        if all_modes or self.mode == "polar":
            arts += list(h["bars"])
        if all_modes or self.mode != "polar":
            arts.append(h["im_pay"])
        arts += [a for a in (getattr(s, "poly", None), getattr(s, "_handle", None), s.valtext) if a is not None]
        return arts

    def _draw_dynamic(self):
        for a in self._dynamic_artists():
            self.fig.draw_artist(a)

    def _on_draw(self, _event):
        """After every full redraw: save the static background, then paint the dynamic parts."""
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_dynamic()

    def _blit(self):
        canvas = self.fig.canvas
        if self.bg is None:
            canvas.draw()                        # first time: full draw creates the background
            return
        canvas.restore_region(self.bg)
        self._draw_dynamic()
        canvas.blit(self.fig.bbox)
        canvas.flush_events()

    # ── player actions ───────────────────────────────────────────────────────
    def _anchor(self):
        """Restart the playback clock from the current frame (after any seek or speed change)."""
        self.wall0 = time.perf_counter()
        self.t_anchor = self.t[self.idx]

    def seek(self, idx):
        self.render(int(np.clip(idx, 0, self.n - 1)))
        self._anchor()

    def toggle(self):
        if not self.playing and self.idx >= self.n - 1:
            self.idx = 0                         # replay from the start
        self.playing = not self.playing
        self.dropped = 0
        self.render(self.idx)
        self._anchor()

    def restart(self):
        self.playing = True
        self.dropped = 0
        self.seek(0)

    def step(self, delta):
        self.playing = False
        self.seek(self.idx + delta)

    def skip(self, sign):
        """Jump by skip_s seconds of sequence time (to the nearest frame)."""
        target_t = self.t[self.idx] + sign * self.skip_s
        self.seek(int(np.argmin(np.abs(self.t - target_t))))

    def toggle_outline(self):
        self.lidar_outline = not self.lidar_outline
        self.render(self.idx, full=True)         # panel title changes

    def set_mode(self, mode):
        self.mode = mode
        self.render(self.idx, full=True)         # panel titles and payload axes change

    def set_speed(self, speed):
        self.speed = float(speed)
        self._anchor()
        self.render(self.idx)

    # ── callbacks ────────────────────────────────────────────────────────────
    def _on_frame_slider(self, val):
        if not self._syncing:
            self.seek(int(val) - 1)

    def _on_skip_submit(self, text):
        try:
            v = float(text)
            if v > 0:
                self.skip_s = v
        except ValueError:
            pass
        self.skip_box.set_val(f"{self.skip_s:g}")
        self._update_labels()
        self.fig.canvas.draw_idle()

    def _on_key(self, event):
        if self.skip_box.capturekeystrokes:      # typing in the skip box
            return
        k = event.key
        if k == " ":
            self.toggle()
        elif k == "right":
            self.step(+1)
        elif k == "left":
            self.step(-1)
        elif k == "up":
            self.skip(+1)
        elif k == "down":
            self.skip(-1)
        elif k == "home":
            self.restart()
        elif k in ("1", "2", "3", "4"):
            self.radio.set_active(int(k) - 1)    # triggers set_mode
        elif k == "l":
            self.toggle_outline()
        elif k in ("+", "="):
            self.speed_slider.set_val(min(SPEED_MAX, self.speed * 2))
        elif k == "-":
            self.speed_slider.set_val(max(SPEED_MIN, self.speed / 2))

    def _tick(self):
        if not self.playing:
            return
        if self.idx >= self.n - 1:               # e.g. jumped to the last frame while playing
            self.playing = False
            self.render(self.idx)
            return
        t_sim = self.t_anchor + (time.perf_counter() - self.wall0) * self.speed
        due = int(np.searchsorted(self.t, t_sim, side="right")) - 1
        if due <= self.idx:
            return
        if due >= self.n - 1:
            self.playing = False                 # reached the end
            due = self.n - 1
        self.dropped += due - self.idx - 1
        self.render(due)

    # ── drawing ──────────────────────────────────────────────────────────────
    def render(self, idx, full=False):
        """Show frame idx. full=True forces a complete redraw (needed when static parts change)."""
        self.idx = idx
        frame = self.stream.get(idx, lidar=idx not in self.gt)   # LiDAR only until its BEV is cached
        cached = load_cached(self.cache_dir, idx)

        key = (self.mode, idx)
        if key not in self.memo:
            n_bytes, pred, gt, m, view = simulate(frame, cached, self.mode, self.stream.K,
                                                  self.fov, self.gt.get(idx))
            self.gt[idx] = gt
            self.memo[key] = (n_bytes, pred, m, view)
            for k in METRIC_KEYS:
                self.hist[self.mode][k][idx] = m[k]
        n_bytes, pred, m, view = self.memo[key]

        state = "PLAYING" if self.playing else ("END" if idx >= self.n - 1 else "PAUSED")
        status = f"{state}   speed x{self.speed:.2f}"
        if self.playing and self.dropped:
            status += f"\nframes skipped to keep up: {self.dropped}"

        update_gui(self.h, self.mode, frame, cached, n_bytes, view, pred, self.gt[idx], m,
                   self.hist[self.mode], self.n, self.args, status, self.lidar_outline)

        self._syncing = True
        self.frame_slider.set_val(idx + 1)
        self._syncing = False
        if self._update_labels() or full:
            self.fig.canvas.draw_idle()          # _on_draw re-saves the background
        else:
            self._blit()


# ─────────────────────────────────────────────────────────────────────────────
# Modes of operation
# ─────────────────────────────────────────────────────────────────────────────

def play(stream, cache_dir, n, fov, args):
    import matplotlib.pyplot as plt
    print(f"Opening the player ({n} frames, start mode '{args.mode}'). Close the window to exit.")
    player = Player(plt, stream, cache_dir, n, fov, args)   # noqa: F841 (keeps widgets alive)
    plt.show()


def export(stream, cache_dir, n, fov, args):
    """--no-gui: run through all frames once, print metrics, optionally write a video."""
    import matplotlib.pyplot as plt

    h = build_gui(plt, stream.img_shape, fov, n, controls=False) if args.save_video else None
    writer = None
    if args.save_video:
        import cv2
        os.makedirs(os.path.dirname(os.path.abspath(args.save_video)), exist_ok=True)
        size = grab(h["fig"]).shape[1::-1]
        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                 1000 / FRAME_PERIOD_MS * args.speed, size)

    hist = {k: np.full(n, np.nan) for k in METRIC_KEYS}
    print(f"Running {n} frames, node mode '{args.mode}'")
    for i in range(n):
        frame = stream[i]
        cached = load_cached(cache_dir, i)
        n_bytes, pred, gt, m, view = simulate(frame, cached, args.mode, stream.K, fov)
        for k in METRIC_KEYS:
            hist[k][i] = m[k]
        if writer is not None:
            update_gui(h, args.mode, frame, cached, n_bytes, view, pred, gt, m, hist, n, args,
                       f"video export   speed x{args.speed:g}")
            writer.write(grab(h["fig"]))

        fmt = lambda v: "n/a " if np.isnan(v) else f"{v:.2f}"
        print(f"  frame {i + 1:>4}/{n}  t={frame.t:6.2f} s  {n_bytes:>9,} B  "
              f"occF1 {fmt(m['occ_f1'])}  freeIoU {fmt(m['free_iou'])}  nearErr {fmt(m['near_err_m'])} m")

    if writer is not None:
        writer.release()
        print(f"\nVideo saved: {args.save_video}")


def run_compare(stream, cache_dir, n, fov, args):
    print(f"Comparing all node modes on {n} frames...")
    acc = {mode: [] for mode in MODES}
    for i in range(n):
        frame = stream[i]
        cached = load_cached(cache_dir, i)
        gt = None
        for mode in MODES:
            n_bytes, _, gt, m, _ = simulate(frame, cached, mode, stream.K, fov, gt)
            m["bytes"] = n_bytes
            acc[mode].append(m)
        print(f"  frame {i + 1:>4}/{n}", end="\r")
    print()

    rows = []
    for mode in MODES:
        col = lambda k: np.array([m[k] for m in acc[mode]], dtype=np.float64)
        b = float(np.mean(col("bytes")))
        rows.append({
            "mode": mode,
            "bytes_per_frame": int(round(b)),
            "mbit_s_at_10hz": round(b * 80 / 1e6, 3),
            "link_ms": round(link_ms(b, args.link_mbps), 3),
            "occ_f1": round(float(np.nanmean(col("occ_f1"))), 3),
            "free_iou": round(float(np.nanmean(col("free_iou"))), 3),
            "near_err_m": round(float(np.nanmedian(col("near_err_m"))), 2),
            "near_recall": round(float(np.nanmean(col("near_recall"))), 3),
        })

    head = f"{'mode':<8}{'B/frame':>11}{'Mbit/s@10Hz':>13}{'link ms':>10}" \
           f"{'occF1':>8}{'freeIoU':>9}{'nearErr m':>11}{'nearRec':>9}"
    print("\n" + head + "\n" + "-" * len(head))
    for r in rows:
        print(f"{r['mode']:<8}{r['bytes_per_frame']:>11,}{r['mbit_s_at_10hz']:>13.3f}{r['link_ms']:>10.2f}"
              f"{r['occ_f1']:>8.3f}{r['free_iou']:>9.3f}{r['near_err_m']:>11.2f}{r['near_recall']:>9.3f}")
    print(f"(link = {args.link_mbps:g} Mbit/s; 'raw' and 'full' give the same BEV, only bytes differ)")

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"compare_{stream.name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def check_calib(stream, fov):
    """Draw the LiDAR points on the first image; they must line up with cars and kerbs."""
    import matplotlib.pyplot as plt
    frame = stream[0]
    u, v, inside = bev.project(frame.lidar, stream.K, frame.rgb.shape)
    gt = bev.gt_bev(frame.lidar, stream.K, frame.rgb.shape, fov)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={"width_ratios": [3, 1]})
    ax0.imshow(frame.rgb)
    ax0.scatter(u[inside], v[inside], c=frame.lidar[inside, 2], s=1, cmap="jet_r", vmin=0, vmax=40)
    ax0.set_title("LiDAR projected on camera 2 (colour = depth, 0-40 m)")
    ax0.axis("off")
    ax1.imshow(bev.colorize(gt), extent=(X_MIN, X_MAX, Z_MIN, Z_MAX), origin="upper")
    ax1.set_title("LiDAR BEV")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"calib_check_{stream.name}.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"Saved {path}  ({inside.sum():,} LiDAR points inside the image)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default=DEFAULT_SEQ, help="KITTI raw sequence folder (..._sync), default: drive 0005")
    p.add_argument("--mode", default="grid64", choices=MODES, help="(start) node mode: what the camera node sends")
    p.add_argument("--frames", type=int, default=None, help="limit the number of frames")
    p.add_argument("--speed", type=float, default=1.0, help="(start) replay speed, 1.0 = real time")
    p.add_argument("--link-mbps", type=float, default=100.0, help="node-to-central link rate")
    p.add_argument("--seg", default="segformer", choices=["segformer", "mask2former"])
    p.add_argument("--no-gui", action="store_true", help="no window: print metrics per frame")
    p.add_argument("--save-video", default=None, help="with --no-gui: write the frames to this .mp4")
    p.add_argument("--compare", action="store_true", help="evaluate all node modes, print a table")
    p.add_argument("--check-calib", action="store_true", help="save LiDAR-on-image check figure")
    args = p.parse_args()

    if args.save_video:
        args.no_gui = True
    if args.no_gui or args.compare or args.check_calib:
        matplotlib.use("Agg")

    stream = CameraStream(args.seq)
    args.seq_name = stream.name
    fov = Fov(stream.K, stream.img_shape)
    n = len(stream) if args.frames is None else min(args.frames, len(stream))
    print(f"Sequence {stream.name}: {len(stream)} frames, image {stream.img_shape[1]}x{stream.img_shape[0]}, "
          f"FoV {np.degrees(fov.a_max - fov.a_min):.0f} deg, road visible from {fov.z_near:.1f} m\n")

    if args.check_calib:
        check_calib(stream, fov)
        return

    cache_dir = os.path.join(HERE, "cache", f"{stream.name}_{args.seg}")
    precompute(stream, cache_dir, n, args.seg)

    if args.compare:
        run_compare(stream, cache_dir, n, fov, args)
    elif args.no_gui:
        export(stream, cache_dir, n, fov, args)
    else:
        play(stream, cache_dir, n, fov, args)


if __name__ == "__main__":
    main()
