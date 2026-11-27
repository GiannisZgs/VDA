"""Schematic drawings used by the notebooks."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(ax, x, y, text, w=1.5, h=0.62, color="#eef2f7", edge="#4a5a70", fs=8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=edge, lw=0.9))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, a, b, text=None, fs=7, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.8, color="#4a5a70",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.16, text, ha="center", va="bottom", fontsize=fs,
                color="#4a5a70")


def draw_pipeline(ax, original, decomposition, components, encoder, title=None, C=3):
    """original -> decomposition -> C components; all C+1 signals -> shared encoder -> softmax -> loss terms."""
    ax.set_xlim(0, 12.4)
    ax.set_ylim(-0.75, 3.45)
    ax.axis("off")
    _box(ax, 0.9, 3.0, original, w=1.8, h=0.8, color="#fff4e0", edge="#b07a1a", fs=7)
    _box(ax, 0.9, 1.3, decomposition, w=1.7, color="#f2f2f2")
    _arrow(ax, (0.9, 2.68), (0.9, 1.62))
    ys = [2.15 - 1.9 * k / (C - 1) for k in range(C)]
    _box(ax, 3.2, 3.0, "$x$", w=0.9, color="#fff4e0", edge="#b07a1a")
    _arrow(ax, (1.75, 3.0), (2.75, 3.0))
    for k, y in enumerate(ys):
        _box(ax, 3.2, y, f"$x^{{({k + 1})}}$", w=0.9, color="#e8f1fb", edge="#2f6db0")
        _arrow(ax, (1.75, 1.3), (2.75, y))
    ax.text(3.2, -0.25, components, ha="center", va="top", fontsize=7, color="#2f6db0")
    _box(ax, 5.6, 1.65, encoder, w=2.0, h=3.2, color="#eef7ee", edge="#3c8c3c")
    for y in [3.0] + ys:
        _arrow(ax, (3.65, y), (4.6, y))
    _box(ax, 8.0, 3.0, "$p=\\mathrm{softmax}(h)$", w=1.9, color="#fff4e0", edge="#b07a1a")
    for k, y in enumerate(ys):
        _box(ax, 8.0, y, f"$r_{k + 1}=\\mathrm{{softmax}}(h_{k + 1})$", w=1.9, color="#e8f1fb", edge="#2f6db0")
    for y in [3.0] + ys:
        _arrow(ax, (6.6, y), (7.05, y))
    _box(ax, 10.9, 2.3, "$L_{recon}$: $-\\log(1-D_{JS}(r_i\\|p))$\npulls each $r_i$ towards $p$",
         w=2.7, h=0.85, color="#fdeeee", edge="#b03a3a", fs=7)
    _box(ax, 10.9, 0.9, "$L_{ortho}$: $-\\log D_{JS}(r_i\\|r_j)$\npushes the $r_i$ apart",
         w=2.7, h=0.85, color="#fdeeee", edge="#b03a3a", fs=7)
    _arrow(ax, (8.95, 2.8), (9.55, 2.4))
    _arrow(ax, (8.95, 1.3), (9.55, 0.95))
    ax.text(10.9, -0.1, "optimum (Prop. 2): $D_{JS}(r_i\\|r_j)=\\ln 2$,\n"
            "$D_{JS}(r_i\\|p)=j_C$, $p=\\frac{1}{C}\\sum_i r_i$", ha="center", va="top", fontsize=7)
    if title:
        ax.set_title(title, fontsize=9, loc="left")


def pipeline_figure(rows, figsize=(10.5, 2.7)):
    """rows: list of dicts with the keyword arguments of draw_pipeline (one panel per row)."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(figsize[0], figsize[1] * len(rows)))
    axes = [axes] if len(rows) == 1 else axes
    for ax, kw in zip(axes, rows):
        draw_pipeline(ax, **kw)
    plt.tight_layout()
    return fig
