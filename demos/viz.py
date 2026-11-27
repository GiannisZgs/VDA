"""Figures and videos for the demos: t-SNE of the latents per component, evolving with training.

t-SNE as in DecVAE (latent_analysis_utils/visualization_utils.py): to show where the latents lie
relative to the prior N(0, I), samples of N(0, I) are embedded together with the latents, and the
gray sphere has the spread (standard deviation) and centre of those samples after embedding.

To make consecutive training snapshots comparable, each snapshot's t-SNE starts from the previous
snapshot's embedding (and skips the early-exaggeration phase), so points move smoothly between frames.
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

import vda

LN2 = math.log(2)
COMP_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
ORIG_COLOR = "#222222"


def factor_colors(n):
    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    return [cmap(i) for i in range(n)]


class TSNESequence:
    """t-SNE embeddings of a sequence of snapshots, each initialized from the previous one."""

    def __init__(self, n_components=3, perplexity=30, seed=0):
        self.n_components, self.perplexity, self.seed = n_components, perplexity, seed
        self.prev = None

    def __call__(self, X):
        X = np.asarray(X, dtype=np.float64)
        X = X + 1e-9 * np.random.default_rng(self.seed).standard_normal(X.shape)   # break exact ties
        if self.prev is None:
            ts = TSNE(self.n_components, perplexity=self.perplexity, init="pca", random_state=self.seed)
        else:
            ts = TSNE(self.n_components, perplexity=self.perplexity, init=self.prev, early_exaggeration=1.0,
                      max_iter=350, random_state=self.seed)
        Y = ts.fit_transform(X)
        self.prev = Y
        return Y


def standardize(Z):
    """Each dimension to zero mean and unit variance, so that subspaces of different scale count equally
    in t-SNE, as they do for the linear read-outs."""
    Z = np.asarray(Z, dtype=np.float64)
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-12)


def gaussian_samples(k, n=300, seed=0):
    return np.random.default_rng(seed).standard_normal((n, k))


def draw_sphere(ax, center, radius, color="0.6"):
    u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    ax.plot_wireframe(center[0] + radius[0] * np.cos(u) * np.sin(v), center[1] + radius[1] * np.sin(u) * np.sin(v),
                      center[2] + radius[2] * np.cos(v), color=color, lw=0.3, alpha=0.5)


def sphere_from(Yg):
    """Centre and spread of the embedded N(0, I) samples."""
    return Yg.mean(0), Yg.std(0)


def scatter3d_components(ax, Y, n_per, C, with_original=False, sphere=None, s=5):
    """Y stacked as [original (optional), component 1, ..., component C]; ``sphere`` = (centre, radius)."""
    k = 0
    if with_original:
        ax.scatter(*Y[:n_per].T, s=s, color=ORIG_COLOR, alpha=0.8, label="original $x$", depthshade=False)
        k = n_per
    for i in range(C):
        ax.scatter(*Y[k + i * n_per:k + (i + 1) * n_per].T, s=s, color=COMP_COLORS[i], alpha=0.8,
                   label=f"component {i + 1}", depthshade=False)
    if sphere is not None:
        draw_sphere(ax, *sphere)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def curves(ax, hist, C, upto=None, logx=True):
    """Batch means of D_JS(r_i||p) (one line per component) and D_JS(r_i||r_j) (dashed, per pair)."""
    st = hist["step"] + 1
    m = slice(None) if upto is None else (hist["step"] <= upto)
    jp, jn = np.asarray(hist["js_pos"]), np.asarray(hist["js_neg"])
    for i in range(C):
        ax.plot(st[m], jp[m, i], color=COMP_COLORS[i], lw=1.2)
    for q in range(jn.shape[1]):
        ax.plot(st[m], jn[m, q], color="0.4", lw=1, ls="--")
    ax.axhline(LN2, color="k", lw=0.7, ls=":")
    ax.axhline(vda.j_C(C), color="k", lw=0.7, ls=":")
    ax.text(st[-1], LN2 + 0.015, "prediction ln 2", ha="right", fontsize=7)
    ax.text(st[-1], vda.j_C(C) + 0.015, f"prediction $j_{C}$", ha="right", fontsize=7)
    ax.set(xscale="log" if logx else "linear", xlim=(1, st[-1]), ylim=(0, 0.75), xlabel="training step + 1",
           ylabel="divergence (nats)")
    ax.plot([], [], color=COMP_COLORS[0], label="$D_{JS}$(component, original)")
    ax.plot([], [], color="0.4", ls="--", label="$D_{JS}$(component, component)")
    ax.legend(fontsize=7, frameon=False, loc="center left")


def distributions(ax, p, r, C):
    """Learned distributions of one input: stacked r_i / C (colours) next to p (black)."""
    d = p.shape[0]
    bottom = np.zeros(d)
    for i in range(C):
        ax.bar(np.arange(d) - 0.2, r[i] / C, 0.4, bottom=bottom, color=COMP_COLORS[i])
        bottom += r[i] / C
    ax.bar(np.arange(d) + 0.2, p, 0.4, color=ORIG_COLOR)
    ax.set(ylim=(0, 1.1 * max(1.0 / C, float(p.max()), float(bottom.max()))), xlabel="embedding dimension",
           ylabel="probability", xticks=range(0, d, 4))


def softmax(a):
    a = a - a.max(-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(-1, keepdims=True)


def scatter2d_labels(ax, Y, labels, names, s=6, legend=True, colors=None):
    cols = factor_colors(len(names)) if colors is None else colors
    for v in range(len(names)):
        m = labels == v
        if m.any():
            ax.scatter(*Y[m].T, s=s, color=cols[v], label=names[v])
    ax.set(xticks=[], yticks=[])
    if legend:
        ax.legend(fontsize=6, frameon=False, markerscale=1.5, loc="best", ncol=2 if len(names) > 6 else 1)


def make_video(run, labels, label_names, factor_name, path, title, fps=4, hold=6, dpi=90, component_labels=None,
               n_gauss=300):
    """One frame per training snapshot.

    Top row: the component head means z_i as a 3D t-SNE embedded together with samples of N(0, I) (the
    gray sphere, as in DecVAE); the embeddings h of the original and the components (3D t-SNE); the
    aggregated representation [h_X; h_1; ...; h_C] (2D t-SNE, standardized) coloured by a factor of the
    input; divergence curves up to the current step.
    Bottom row: each component's embedding h_i (2D t-SNE) coloured by the same factor, or by a factor of
    the components (component_labels = (labels (C, n), level names, factor name)); the distributions of
    one input.
    """
    from matplotlib.animation import FFMpegWriter
    C = run.C
    snaps = run.snapshots
    n, k = snaps[0].mu.shape[1], snaps[0].mu.shape[2]
    G = gaussian_samples(k, n_gauss)
    ts_mu, ts_h, ts_agg = TSNESequence(3), TSNESequence(3), TSNESequence(2)
    ts_c = [TSNESequence(2) for _ in range(C)]
    fig = plt.figure(figsize=(17, 7.4))
    gs = fig.add_gridspec(2, 1)
    top = gs[0].subgridspec(1, 5)
    bottom = gs[1].subgridspec(1, C + 1)
    writer = FFMpegWriter(fps=fps)
    with writer.saving(fig, path, dpi=dpi):
        for f, sn in enumerate(snaps):
            fig.clf()
            azim = -60 + 120 * f / max(1, len(snaps) - 1)
            Ym = ts_mu(np.concatenate([sn.mu.reshape(C * n, k), G]))
            ax = fig.add_subplot(top[0, 0], projection="3d")
            scatter3d_components(ax, Ym[:C * n], n, C, sphere=sphere_from(Ym[C * n:]))
            ax.view_init(20, azim)
            ax.set_title("component head means $z_i$, 3D t-SNE\nwith N(0, I) samples (sphere)", fontsize=8)
            ax.legend(fontsize=6, frameon=False, loc="upper left")
            Yh = ts_h(sn.h.reshape((C + 1) * n, -1))
            ax = fig.add_subplot(top[0, 1], projection="3d")
            scatter3d_components(ax, Yh, n, C, with_original=True)
            ax.view_init(20, azim)
            ax.set_title("embeddings $h$, 3D t-SNE\n(black: original)", fontsize=8)
            ax.legend(fontsize=6, frameon=False, loc="upper left")
            ax = fig.add_subplot(top[0, 2])
            scatter2d_labels(ax, ts_agg(standardize(np.concatenate(list(sn.h), -1))), labels, label_names)
            ax.set_title(f"aggregated representation $[h_X; h_1; ...; h_{C}]$\nby {factor_name}", fontsize=8)
            ax = fig.add_subplot(top[0, 3:])
            curves(ax, run.history, C, upto=sn.step)
            ax.set_title(f"step {sn.step}: divergences and the predictions of Proposition 2", fontsize=8)
            for i in range(C):
                ax = fig.add_subplot(bottom[0, i])
                if component_labels is None:
                    scatter2d_labels(ax, ts_c[i](sn.h[1 + i]), labels, label_names)
                    what = factor_name
                else:
                    cl, cn, what = component_labels
                    scatter2d_labels(ax, ts_c[i](sn.h[1 + i]), cl[i], cn)
                ax.set_title(f"component {i + 1}, $h_{i + 1}$, by {what}", fontsize=8, color=COMP_COLORS[i])
            ax = fig.add_subplot(bottom[0, C])
            distributions(ax, softmax(sn.h[0, 0]), softmax(sn.h[1:, 0]), C)
            ax.set_title("one input: components $r_i/C$ stacked\n(colours) and original $p$ (black)", fontsize=8)
            fig.suptitle(title, fontsize=10, x=0.01, ha="left")
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            for _ in range(hold if f == len(snaps) - 1 else 1):
                writer.grab_frame()
    plt.close(fig)
    return path
