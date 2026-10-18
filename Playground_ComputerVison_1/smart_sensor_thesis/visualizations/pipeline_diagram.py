"""
pipeline_diagram.py -- Draws where the node / central split sits for each representation.

    [node stage] -> [node stage] ==link: N bytes, t ms==> [central stage] -> products: objects / occupancy

Used live in the dashboard (with measured times) and as a static overview figure
(python main.py --pipelines) that needs no data or models.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from central_unit.pipelines import CUTS, ordered_modes
from representations import REPS

NODE_C, CENTRAL_C, LINK_C = "#dbeafe", "#fde68a", "#e5e7eb"
OK_C, NO_C = "#bbf7d0", "#fecaca"


def fmt_bytes(n):
    if n != n:          # NaN
        return "-"
    for unit, div in (("MB", 1e6), ("KB", 1e3)):
        if n >= div:
            return f"{n / div:.2f} {unit}" if n < 10 * div else f"{n / div:.0f} {unit}"
    return f"{n:.0f} B"


def _box(ax, x, y, w, h, text, fc, fontsize=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec="#374151", lw=0.8))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", wrap=True)


def _arrow(ax, x0, x1, y, lw=1.0, color="#374151"):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="->", lw=lw, color=color))


def draw_row(ax, y, mode, node_stages, link_text, central_stages, products, h=0.6, label=True):
    """
    One pipeline on axes with x in [0, 10]. node_stages / central_stages: list of str
    (already formatted, e.g. "SegFormer encoder\n180 ms"). products: {"objects": bool, "occupancy": bool}.
    """
    info = REPS[mode]
    x = 0.0
    if label:
        ax.text(0.0, y, f"{info.code}\n{info.label}", ha="left", va="center", fontsize=8.5,
                fontweight="bold", color=info.color)
    x = 1.05
    n_slots = max(1, len(node_stages)) + max(1, len(central_stages))
    slot = min(1.25, (10 - 1.05 - 1.6 - 1.25 - 0.2) / n_slots)
    w = slot * 0.86
    for i, s in enumerate(node_stages):
        _box(ax, x, y, w, h, s, NODE_C)
        if i < len(node_stages) - 1:
            _arrow(ax, x + w, x + slot, y)
        x += slot
    # the link
    lx0, lw = x + 0.02, 1.6
    ax.plot([lx0, lx0 + lw], [y, y], color="#111827", lw=3, solid_capstyle="butt")
    ax.plot([lx0 + lw / 2] * 2, [y - h * 0.85, y + h * 0.85], color="#9ca3af", lw=1, ls="--")
    ax.text(lx0 + lw / 2, y + h * 0.42, link_text, ha="center", va="bottom", fontsize=7.5)
    x = lx0 + lw + 0.1
    if not central_stages:
        central_stages = ["(nothing to do)"]
    for i, s in enumerate(central_stages):
        _box(ax, x, y, w, h, s, CENTRAL_C)
        if i < len(central_stages) - 1:
            _arrow(ax, x + w, x + slot, y)
        x += slot
    # products
    x = 10 - 1.25
    for j, (k, ok) in enumerate(products.items()):
        _box(ax, x, y + (0.17 if j == 0 else -0.17) * h * 1.6, 1.2, h * 0.42,
             f"{k} {'yes' if ok else 'no'}", OK_C if ok else NO_C, fontsize=7)


def setup_axes(ax, n_rows):
    ax.set_xlim(-0.05, 10.05)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.axis("off")


def draw_live(ax, node_out, central_res, link):
    """Measured split for one frame of one representation."""
    ax.clear()
    setup_axes(ax, 1)
    node = [f"{n}\n{ms:.0f} ms" if ms >= 1 else f"{n}\n{ms:.1f} ms" for n, ms in node_out.stages]
    central = [f"decode\n{central_res.decode_ms:.1f} ms"] + \
              [f"{n}\n{ms:.0f} ms" if ms >= 1 else f"{n}\n{ms:.1f} ms" for n, ms in central_res.stages]
    link_text = f"{fmt_bytes(node_out.size_bytes)}  |  {central_res.link_ms:.1f} ms on {link.name}"
    products = {k: central_res.products.get(k) is not None for k in ("objects", "occupancy")}
    draw_row(ax, 0, node_out.mode, node, link_text, central, products, h=0.75)
    ax.text(0, 0.62, f"SMART SENSOR NODE  ({node_out.node_ms:.0f} ms)", fontsize=8, color="#1d4ed8",
            fontweight="bold", va="bottom")
    ax.text(10, 0.62, f"CENTRAL UNIT  ({central_res.central_ms:.0f} ms)    "
            f"end to end {node_out.node_ms + central_res.link_ms + central_res.central_ms:.0f} ms",
            fontsize=8, color="#92400e", fontweight="bold", ha="right", va="bottom")
    ax.text(5, -0.62, CUTS[node_out.mode]["note"], ha="center", fontsize=8, style="italic", color="#4b5563")


def overview(path=None, summary=None):
    """All cut points in one figure. summary: optional summary DataFrame to show measured numbers."""
    modes = ordered_modes()[::-1]
    fig, ax = plt.subplots(figsize=(15, 1.15 * len(modes) + 1.2))
    setup_axes(ax, len(modes))
    for y, mode in enumerate(modes):
        c = CUTS[mode]
        link_text = c["link"]
        if summary is not None and (summary["mode"] == mode).any():
            r = summary[summary["mode"] == mode].iloc[0]
            link_text += f"\n{fmt_bytes(r['size_bytes'])}/frame, node {r['node_ms']:.0f} ms, central {r['central_ms']:.0f} ms"
        draw_row(ax, y, mode, c["node"], link_text, c["central"], c["products"], h=0.55)
    ax.text(1.05, len(modes) - 0.45, "on the smart sensor node", color="#1d4ed8", fontsize=10, fontweight="bold")
    ax.text(10 - 1.25, len(modes) - 0.45, "central products", fontsize=10, fontweight="bold")
    ax.set_title("Where does the node stop? Cut points of the perception chain\n"
                 "(blue = node, black bar = link, yellow = central unit)", fontsize=12)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
