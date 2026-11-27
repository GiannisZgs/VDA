"""Builds vda_demo.ipynb (run from notebooks/: python build_notebook.py)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Variational decomposition autoencoding (VDA), step by step

This notebook shows what the VDA objective does to a neural network's latent space, on the two
simulated datasets of the paper, **SimVowels** and **SimCoupled**, at a scale that runs on a laptop CPU
in about three minutes.

What you will see:

1. **The idea** in one picture, and what the theory (Proposition 2) predicts the training will converge to.
2. **SimVowels**: the data, its decomposition into three frequency bands, the training (the predicted
   values are reached to four decimals), and what the latent space represents: the **aggregated
   representation** of the original and its components, $[h_X; h_1; h_2; h_3]$, on which the paper measures
   everything, next to each of its parts, with the subspace analysis of the paper.
3. **The prior weight β**: how it changes the training curves and the equilibrium.
4. **A failed training**: what it looks like when the equilibrium is not reached.
5. **SimCoupled**: the same steps on a dataset whose factors are not tied to one frequency band.
6. **Appendices**: Proposition 2 checked on the loss alone, and the frame-level version of the loss.

The videos of the latent space evolving during training are in `media/` (made with
`python -m demos.make_videos`); they are shown in sections 5 to 8 when present.

This is a small-scale illustration (400 segments, a small MLP, 1000 training steps, fixed frequency
bands), not a reproduction of the paper's DecVAE experiments.
""")

code(r"""
import math, os, sys, time
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import Video, display

ROOT = os.path.abspath('..')
sys.path.insert(0, ROOT)
import vda
from demos import simdata, training, viz, schematic

torch.set_num_threads(max(1, os.cpu_count() or 1))
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.size': 9, 'axes.titlesize': 9})
LN2 = math.log(2)
MEDIA = os.path.join(ROOT, 'media')

def show_video(name):
    path = os.path.join(MEDIA, name)
    if os.path.exists(path):
        display(Video(path, embed=True, width=900))
    else:
        print(f'{name} not found: run  python -m demos.make_videos  from the repository root')
""")

# ------------------------------------------------------------------ 1. idea
md(r"""
## 1. The idea

A **decomposition** (here: splitting a sound into three frequency bands) turns each input $x$ into
$C$ **components** $x^{(1)},\dots,x^{(C)}$ that add up to $x$. The **same** encoder $f$ (a small neural
network) reads the original and each component. Its 16 outputs are turned into a probability
distribution with a softmax: $p$ for the original, $r_i$ for component $i$. Think of the 16 outputs as
16 slots, and of a distribution as how a signal spreads its weight over the slots.

Two terms of the VDA loss then pull in opposite directions:

* **separation** ($L_{ortho}$): different components of the same input should use **different slots**;
* **reconstruction** ($L_{recon}$): each component should stay **close to the original**, so the
  original must keep a share of every component's slots.

Distances between distributions are measured with the **Jensen-Shannon divergence** $D_{JS}$:
0 for identical distributions, and its maximum $\ln 2\approx0.693$ for distributions with no slot in
common. A third term, the **prior** ($\beta L_{prior}$), keeps per-component Gaussian heads
$q(z_i\,|\,x^{(i)})$ close to $\mathcal N(0,I)$; section 6 is about it.
""")

code(r"""
schematic.pipeline_figure([dict(
    original='SimVowels segment\n(0.1 s of a vowel)', decomposition='3 frequency bands\n(Fourier filters)',
    components='low, mid, high band\n(orthogonal, sum to $x$)', encoder='shared encoder $f$\n(MLP on the\nlog spectrum)',
    title='VDA on one input')])
plt.show()
""")

md(r"""
## 2. What the training should converge to (Proposition 2)

The two forces settle in a specific arrangement: each component takes **its own slots** (no overlap
with the other components), and the original spreads its weight **evenly over all the components'
slots** (its distribution is their average). In that arrangement the divergences take known values:
$\ln 2\approx0.6931$ between any two components, and $j_C$ between each component and the original,
with $j_3\approx0.3183$ for three components. These are the plateaus of the training curves in the paper.

Below, the divergences of a hand-made example: at the start of training (everything overlaps) and at
the predicted optimum.
""")

code(r"""
def show_case(ax, r, p, title):
    viz.distributions(ax, p, r, 3)
    jp = [vda.js_divergence(torch.tensor(r[i]), torch.tensor(p)).item() for i in range(3)]
    jn = [vda.js_divergence(torch.tensor(r[i]), torch.tensor(r[j])).item() for i in range(3) for j in range(i + 1, 3)]
    ax.set_title(f"{title}\nD(component, original) = {np.mean(jp):.4f},  D(component, component) = {np.mean(jn):.4f}")

rng = np.random.default_rng(1)
start = viz.softmax(0.3 * rng.standard_normal((4, 16)))           # an untrained network: all similar
optimum = np.zeros((3, 16)); optimum[0, [1, 6]] = [.6, .4]; optimum[1, [3, 9, 12]] = [.5, .3, .2]; optimum[2, [5, 14]] = [.7, .3]
fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
show_case(ax[0], start[1:], start[0], 'start of training: all distributions overlap')
show_case(ax[1], optimum, optimum.mean(0), 'optimum: disjoint components, original = their average')
plt.tight_layout(); plt.show()
print(f"predicted:  D(component, original) = j_3 = {vda.j_C(3):.4f},  D(component, component) = ln 2 = {LN2:.4f}")
""")

# ------------------------------------------------------------------ 3. SimVowels
md(r"""
## 3. SimVowels and its decomposition

SimVowels (made with the generator of the paper) contains sequences of 4 s, each made of 40 vowels of
0.1 s. A vowel is noise shaped by three resonances, the **formants** F1, F2, F3, whose frequencies
identify the vowel; the speaker's **vocal tract length** scales all formants (shorter tract, higher
formants). So there are two generative factors: **vowel** (5 values) and **speaker** (10 values).

To keep the demo small we generate 10 sequences, one per speaker: **400 segments**. Each 0.1 s segment
is one input $x$.
""")

code(r"""
data = simdata.sim_vowels(n_sequences=10)
print('segments:', data.segments.shape, '| vowels:', data.factor_levels['vowel'],
      '| segments per vowel:', np.bincount(data.factors['vowel']).tolist())

f = np.fft.rfftfreq(simdata.SEGMENT_LEN, 1 / simdata.F_S)
fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
for ax, spk in zip(axes, (0, 9)):
    for v, col in zip((0, 4), ('tab:red', 'tab:blue')):
        i = np.where((data.factors['vowel'] == v) & (data.factors['speaker'] == spk))[0][0]
        P = np.abs(np.fft.rfft(data.segments[i])) ** 2
        ax.plot(f, 10 * np.log10(np.convolve(P, np.ones(9) / 9, 'same') + 1e-9), color=col, lw=0.8,
                label=f"vowel '{data.factor_levels['vowel'][v]}'")
    for e in simdata.BAND_EDGES[1:-1]:
        ax.axvline(e, color='k', ls=':', lw=0.8)
    ax.set(xlim=(0, 4500), xlabel='frequency (Hz)', title=f"speaker {data.factor_levels['speaker'][spk]}")
    ax.legend(frameon=False, fontsize=7)
axes[0].set_ylabel('power (dB)')
plt.tight_layout(); plt.show()
""")

md(r"""
The peaks are the formants: they differ between the two vowels and shift with the speaker. The dotted
lines at 1 kHz and 2.2 kHz are the band edges of the decomposition: roughly, F1 falls in the **low**
band, F2 in the **mid** band and F3 in the **high** band.

**Decomposition.** The paper's Filter Decomposition (FD) finds the spectral peaks of each frame and
band-pass filters around them. Here we use its simplest version: three **fixed** bands, cut with ideal
filters in the Fourier domain. The three components are then exactly orthogonal and add up exactly to
the segment, the situation that the propositions of the paper describe.
""")

code(r"""
x, xc, comps = simdata.features(data)
i = 0
fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
t = np.arange(simdata.SEGMENT_LEN) / simdata.F_S * 1000
axes[0].plot(t, data.segments[i], color=viz.ORIG_COLOR, lw=0.8)
for c in range(3):
    axes[0].plot(t, comps[c, i] - 1.5 * (c + 1), color=viz.COMP_COLORS[c], lw=0.8)
names = ['original', 'component 1\n(low band)', 'component 2\n(mid band)', 'component 3\n(high band)']
axes[0].set(xlim=(0, 40), xlabel='time (ms)', yticks=[0, -1.5, -3, -4.5], yticklabels=names,
            title='one segment and its three components (shifted)')
for lab, col in zip(axes[0].get_yticklabels(), [viz.ORIG_COLOR] + viz.COMP_COLORS[:3]):
    lab.set_color(col); lab.set_fontsize(7)
for c in range(3):
    P = np.abs(np.fft.rfft(comps[c, i])) ** 2
    axes[1].plot(f, 10 * np.log10(np.convolve(P, np.ones(9) / 9, 'same') + 1e-9), color=viz.COMP_COLORS[c], lw=0.8)
axes[1].set(xlim=(0, 6000), ylim=(-40, None), xlabel='frequency (Hz)', ylabel='power (dB)', title='their spectra: one band each')
plt.tight_layout(); plt.show()
print('largest |sum of components - segment| :', float(np.abs(comps.sum(0) - data.segments).max()))
print('largest |<component i, component j>|  :', float(max(np.abs((comps[a] * comps[b]).sum(1)).max() for a in range(3) for b in range(a + 1, 3))))
print('encoder input: log power spectrum in 100 bins of 80 Hz ->', tuple(x.shape), 'for the originals,', tuple(xc.shape), 'for the components')
""")

# ------------------------------------------------------------------ 4. training
md(r"""
## 4. Training

The encoder is a small MLP ($100\to256\to256\to16$). On top of its output sit Gaussian heads
($16\to8$): one per component, and one for the original. As in the paper, the prior term covers the
component heads, not the original's. Training uses the full VDA objective at the paper's prior weight
$\beta=0.1$: Adam, all 400 segments in every step, 1000 steps (about 10 seconds). The log shows the
average divergences over the 400 segments.
""")

code(r"""
run = training.train(x, xc, beta=0.1, steps=1000, log_every=200)
h = training.latents(run.model, x, xc)[0]
jp, jn = training.per_input_divergences(h)
print(f"\nafter training (medians over the 400 segments):")
print(f"  D(component, original)  = {np.median(jp):.4f}   predicted j_3 = {vda.j_C(3):.4f}")
print(f"  D(component, component) = {np.median(jn):.4f}   predicted ln 2 = {LN2:.4f}")
print(f"  segments with every divergence within 1e-3 of the prediction: {training.at_optimum(h):.0%}")
""")

code(r"""
fig = plt.figure(figsize=(12, 3))
ax = fig.add_subplot(1, 3, (1, 2))
viz.curves(ax, run.history, 3)
ax.set_title('training curves (averages over the 400 segments)')
ax = fig.add_subplot(1, 3, 3)
viz.distributions(ax, viz.softmax(h[0, 0]), viz.softmax(h[1:, 0]), 3)
ax.set_title('one segment after training')
plt.tight_layout(); plt.show()
""")

md(r"""
The separation (dashed) rises first; the reconstruction terms overshoot and then settle; after about
100 steps the averages sit at the predicted values (individual segments scatter slightly around them:
the medians match the predictions to $10^{-4}$, and a minority of segments is within $10^{-3}$ on every
divergence). On the right, the trained network's distributions for
one segment look like the hand-made optimum of section 2: each component (colour) owns its slots, and
the original (black) is their average.
""")

# ------------------------------------------------------------------ 5. latent space
md(r"""
## 5. What the latent space represents

The trained model gives an **embedding** $h$ (the 16 encoder outputs) for every signal: $h_X$ for the
original and $h_1, h_2, h_3$ for its components. The paper measures disentanglement and read-out
performance on the **aggregated representation**, the latents of the original and of all its
components side by side: $[h_X; h_1; h_2; h_3]$, here $4\times 16 = 64$ numbers per segment. Each of its
four parts is a **subspace**: X (the original) and OC1, OC2, OC3 (the three components).

### 5.1 The aggregated representation and its parts

t-SNE maps of the 400 segments, coloured by vowel and by speaker. First the aggregated representation,
before training (the untrained network) and after. Each dimension is standardized first, so that the
four subspaces count equally, as they do for the read-outs below.
""")

code(r"""
from demos import analysis
h0 = run.initial[0]
agg0, agg = np.concatenate(list(h0), -1), np.concatenate(list(h), -1)
SUBSPACES = ['X (original)', 'OC1 (low band)', 'OC2 (mid band)', 'OC3 (high band)']

def aggregate_tsne(agg0, agg, factors, levels):
    fig, axes = plt.subplots(1, 2 * len(factors), figsize=(3.5 * 2 * len(factors), 3.3))
    for k, f in enumerate(factors):
        for j, (when, Z) in enumerate((('before', agg0), ('after', agg))):
            ax = axes[2 * k + j]
            viz.scatter2d_labels(ax, viz.TSNESequence(2)(viz.standardize(Z)), factors[f], levels[f], s=5)
            ax.set_title(f'by {f}, {when} training', fontsize=8)
    fig.suptitle('aggregated representation $[h_X; h_1; h_2; h_3]$', x=0.01, ha='left')
    plt.tight_layout(); plt.show()

def subspace_tsne(h, factors, levels, names):
    fig, axes = plt.subplots(len(factors), len(h), figsize=(3.2 * len(h), 3 * len(factors)))
    for r, f in enumerate(factors):
        for c in range(len(h)):
            ax = axes[r, c]
            viz.scatter2d_labels(ax, viz.TSNESequence(2)(h[c]), factors[f], levels[f], s=5)
            ax.set_title(f'{names[c]}, by {f}', fontsize=8, color=viz.ORIG_COLOR if c == 0 else viz.COMP_COLORS[c - 1])
    fig.suptitle('each subspace on its own, after training', x=0.01, ha='left')
    plt.tight_layout(); plt.show()

aggregate_tsne(agg0, agg, data.factors, data.factor_levels)
""")

md(r"""
Then each part of the aggregate on its own, after training: the original's embedding $h_X$ and the
components' embeddings $h_1, h_2, h_3$.
""")

code(r"""
subspace_tsne(h, data.factors, data.factor_levels, SUBSPACES)
""")

md(r"""
**Read-outs.** How well can a factor be recovered from a latent? A linear classifier (logistic
regression) is trained on 70% of the segments and tested on the other 30%. Its score is the
chance-normalised balanced accuracy used in the paper: **0 = chance, 1 = perfect** (a score below chance
counts as 0). The first row is a reference: the encoder's own inputs (the log spectra of the segment and of its three components).
""")

code(r"""
feat = np.concatenate([x.numpy()] + [c.numpy() for c in xc], 1)
lat = {'input features (reference)': feat,
       '[h_X; h_1; h_2; h_3] before training': agg0, '[h_X; h_1; h_2; h_3] after training': agg}
lat.update({f'{name} alone': h[c] for c, name in enumerate(SUBSPACES)})
tab = analysis.readout_table(lat, data.factors)
print(f"{'read-out score (0 = chance, 1 = perfect)':<42}{'vowel':>8}{'speaker':>9}")
for name, r in tab.items():
    print(f"{name:<42}{r['vowel']:>8.2f}{r['speaker']:>9.2f}")
""")

md(r"""
* Both factors are read best from the **aggregated representation**, better than from any of its parts
  (by far for the vowel). The parts carry complementary information: the vowel is clearest in X and OC1
  (the low band, where F1 lies), the speaker in OC3 (the high band) and X.
* At this small scale (400 segments, 1000 steps), training does **not add** to what the aggregate
  encodes: the untrained network on these inputs is already informative, and after training the scores
  are similar or somewhat lower. In the t-SNE maps, the tight clusters of the untrained network (one per
  vowel and recording) loosen into broader vowel groups. In the paper, at full scale, the aggregated
  representation is where VDA improves interpretability and downstream performance; a demo of this size
  is not expected to show that. What training adds here is the structure of Proposition 2 (section 4)
  and the division of labour between the subspaces below.

### 5.2 Subspace analysis

As in the paper (Figs. 7 and 9), we ask which subspace of the aggregate carries which factor:

* **prediction** $P$: the score of a classifier that sees **only** that subspace;
* **ablation** $A$: how much the score of the full aggregate **drops** when that subspace is removed;
* **selectivity**: 1 when every subspace relates to a single factor, 0 when every subspace relates to all
  factors equally (computed from $P$, as in the paper);
* **null**: the same selectivity when the 64 dimensions are split into four blocks **at random**. If the
  real subspaces are more selective than random blocks, the structure follows the decomposition.
""")

code(r"""
def subspace_figure(Z, factors, groups, title):
    sa = analysis.subspace_analysis(Z, factors, groups)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    rows = ['X', 'OC1', 'OC2', 'OC3'][:len(groups)]
    for ax, M, name in zip(axes, (sa['P'], sa['A']), ('prediction P (subspace alone)', 'ablation A (drop without it)')):
        im = ax.imshow(M, cmap='Greys', vmin=0, vmax=max(0.05, float(np.nanmax(M))), aspect='auto')
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color='w' if v > 0.6 * np.nanmax(M) else 'k')
        ax.set(xticks=range(len(factors)), xticklabels=list(factors), yticks=range(len(rows)), yticklabels=rows, title=name)
    fig.suptitle(title, x=0.01, ha='left', fontsize=9); plt.tight_layout(); plt.show()
    print(f"full aggregate: " + ', '.join(f'{f} {v:.2f}' for f, v in zip(factors, sa['full']))
          + f"  |  selectivity {sa['selectivity_P']:.2f}  (random blocks: {sa['null_selectivity_P']:.2f} +- {sa['null_selectivity_P_std']:.2f})")
    return sa

sa = subspace_figure(agg, data.factors, training.blocks(3, 16), 'SimVowels, $[h_X; h_1; h_2; h_3]$ after training')
sa_0 = analysis.subspace_analysis(agg0, data.factors, training.blocks(3, 16), n_null=5)
print(f"before training: selectivity {sa_0['selectivity_P']:.2f}")
""")

md(r"""
* The vowel is read from X and OC1 (the low band) far better than from OC3, and the speaker best from
  OC3 (the high band) and X; the subspaces are clearly more selective than random blocks of the same
  dimensions.
* Removing one subspace barely changes the score of the full aggregate (small $A$), except for the
  speaker without OC3 or without X: most of the information is shared between subspaces, which is also
  why the aggregate reads best, while what OC3 holds about the speaker is not found elsewhere.
* The selectivity is about the same **before training**: at this scale it comes from the decomposition
  (each band only contains its own part of the spectrum), and training keeps it.

**Video.** The training from step 0 to step 1000, one frame per snapshot (150 segments drawn). Top row:
the head means $z_i$ of the components as a 3D t-SNE, embedded together with samples of $\mathcal N(0, I)$
(the gray sphere, as in DecVAE); the embeddings of the original (black) and of the components as a 3D
t-SNE; the aggregated representation coloured by vowel; the divergence curves with the predictions
dotted. Bottom row: each
component's embedding coloured by vowel, and the distributions of one segment (as in the figure of
section 4).
""")

code(r"""
show_video('simvowels_beta0.1.mp4')
""")

# ------------------------------------------------------------------ 6. beta
md(r"""
## 6. The prior weight β

The third term of the loss, $\beta\,\mathrm{KL}(q(z_i|x^{(i)})\,\|\,\mathcal N(0,I))$, keeps the Gaussian
heads on top of the component embeddings close to $\mathcal N(0,I)$; its gradient reaches the encoder
through the heads. We train the same model with $\beta = 0$ (no prior), $0.1$ (the paper's value), $10$
and $100$ and compare the divergence curves.
""")

code(r"""
runs = {0.1: run}
for beta in (0.0, 10.0, 100.0):
    runs[beta] = training.train(x, xc, beta=beta, steps=1000)
BETAS = (0.0, 0.1, 10.0, 100.0)
bcol = dict(zip(BETAS, plt.cm.viridis(np.linspace(0, 0.85, len(BETAS)))))
fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for beta in BETAS:
    hst = runs[beta].history; st = hst['step'] + 1
    jp, jn = hst['js_pos'].mean(1), hst['js_neg'].mean(1)
    axes[0].plot(st, jn, color=bcol[beta], label=f'beta = {beta:g}')
    axes[1].plot(st, jp, color=bcol[beta])
    axes[2].plot(st, np.abs(jn - LN2), color=bcol[beta], ls='--')
    axes[2].plot(st, np.abs(jp - vda.j_C(3)), color=bcol[beta])
axes[0].axhline(LN2, color='k', ls=':', lw=0.7); axes[1].axhline(vda.j_C(3), color='k', ls=':', lw=0.7)
axes[0].set(xscale='log', ylim=(0, 0.75), xlabel='training step + 1', ylabel='nats', title='D(component, component), prediction ln 2')
axes[1].set(xscale='log', ylim=(0, 0.75), xlabel='training step + 1', title='D(component, original), prediction $j_3$')
axes[2].set(xscale='log', yscale='log', ylim=(1e-5, 1), xlabel='training step + 1',
            title='distance from the prediction\n(solid: component-original, dashed: component-component)')
axes[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.show()

print(f"{'beta':>6}{'D(comp,orig)':>14}{'D(comp,comp)':>14}{'at optimum':>12}{'aggregate: vowel':>18}{'speaker':>9}")
for beta in BETAS:
    hh = training.latents(runs[beta].model, x, xc)[0]
    a, b = training.per_input_divergences(hh)
    t = analysis.readout_table({'h': np.concatenate(list(hh), -1)}, data.factors)['h']
    print(f"{beta:>6}{np.median(a):>14.4f}{np.median(b):>14.4f}{training.at_optimum(hh):>12.0%}{t['vowel']:>18.2f}{t['speaker']:>9.2f}")
""")

md(r"""
*Table*: medians of the divergences over the 400 segments, the share of segments within $10^{-3}$ of the
predictions on every divergence, and the read-out scores of the aggregated representation.

* With $\beta = 0$ and $0.1$ the curves are almost the same: the components separate within about 10
  steps, and the divergences then settle on the predictions.
* A strong prior **slows the separation down**: with $\beta = 10$ and $100$ the component-component
  divergence rises later and more slowly, and the component-original divergence stays below $j_3$ for
  hundreds of steps.
* It also **moves the end point**: after 1000 steps the curves of $\beta = 100$ are about ten times
  farther from the predictions than those of $\beta \le 0.1$ (right), the separation stays a little
  below $\ln 2$, and no segment is within $10^{-3}$ of the predictions. This is the effect the paper
  reports for $\beta > 1$ (weaker separation of the components).
* These shifts are thousandths of a nat, and the read-out scores of the aggregate do not follow $\beta$.
""")

code(r"""
show_video('simvowels_beta100.mp4')
""")

md(r"""
## 7. When the equilibrium is not reached

Proposition 2 describes the best value of the loss; the training does not always get there. Here the
same model is trained with a learning rate ten times larger (0.03 instead of 0.003) and no prior.
""")

code(r"""
bad = training.train(x, xc, beta=0.0, lr=3e-2, steps=1000)
hb, _, _ = training.latents(bad.model, x, xc)
a, b = training.per_input_divergences(hb)
print('median D(component i, original), i = 1, 2, 3 :', np.round(np.median(a, 1), 4))
print('median D(component i, component j), (1,2) (1,3) (2,3):', np.round(np.median(b, 1), 4))
print(f'final loss {bad.history["loss"][-1]:.2f}, predicted minimum {training.optimum_loss(3):.2f}; '
      f'segments at the optimum: {training.at_optimum(hb):.0%}')
fig = plt.figure(figsize=(12, 3))
ax = fig.add_subplot(1, 3, (1, 2)); viz.curves(ax, bad.history, 3); ax.set_title('training curves, learning rate 0.03')
ax = fig.add_subplot(1, 3, 3); viz.distributions(ax, viz.softmax(hb[0, 0]), viz.softmax(hb[1:, 0]), 3)
ax.set_title('one segment after training')
plt.tight_layout(); plt.show()
""")

md(r"""
The large first steps push the softmax outputs to the extremes (each distribution puts nearly all its
weight on one or two slots) before the two forces have balanced. In that state the gradients almost
vanish, and the network stays in a degenerate arrangement: here some components **share** their slots
($D_{JS}=0$ between them, where the separation term wants $\ln 2$), and the original **copies one
component** instead of averaging all of them ($D_{JS}=0$ to one component, $\ln 2$ to the others). The loss
stays far above the predicted minimum. Comparing the training curves with the predictions is therefore a
direct check of whether a VDA training has converged.
""")

code(r"""
show_video('simvowels_collapse_lr0.03.mp4')
""")

# ------------------------------------------------------------------ 8. SimCoupled
md(r"""
## 8. SimCoupled: factors that are not tied to one band

SimCoupled (also from the paper) is a coupled stochastic system: a resonant signal $x$ plus a delayed
copy of itself, $y(t)=c\,x(t-k)+\text{noise}$, observed with a gain. The two factors, the coupling
**lag** $k$ and the **gain**, change every 0.1 s and are correlated by design. Neither lives in one
frequency band: a delay shapes the whole spectrum (comb filtering) and the gain scales all of it.
Same decomposition, same encoder, same training.
""")

code(r"""
cdata = simdata.sim_coupled(n_sequences=10)
cx, cxc, _ = simdata.features(cdata)
crun = training.train(cx, cxc, beta=0.1, steps=1000)
ch = training.latents(crun.model, cx, cxc)[0]
a, b = training.per_input_divergences(ch)
print(f"SimCoupled, {len(cx)} segments: D(comp,orig) {np.median(a):.4f} (pred. {vda.j_C(3):.4f}), "
      f"D(comp,comp) {np.median(b):.4f} (pred. {LN2:.4f}), at optimum {training.at_optimum(ch):.0%}\n")
cagg0, cagg = np.concatenate(list(crun.initial[0]), -1), np.concatenate(list(ch), -1)
aggregate_tsne(cagg0, cagg, cdata.factors, cdata.factor_levels)
subspace_tsne(ch, cdata.factors, cdata.factor_levels, SUBSPACES)
ctab = analysis.readout_table({'[h_X; h_1; h_2; h_3]': cagg, **{f'{name} alone': ch[c] for c, name in enumerate(SUBSPACES)}},
                              cdata.factors)
print(f"{'read-out score (after training)':<34}{'lag':>7}{'gain':>7}")
for name, r in ctab.items():
    print(f"{name:<34}{r['lag']:>7.2f}{r['gain']:>7.2f}")
csa = subspace_figure(cagg, cdata.factors, training.blocks(3, 16), 'SimCoupled, $[h_X; h_1; h_2; h_3]$ after training')
show_video('simcoupled_beta0.1.mp4')
""")

md(r"""
The equilibrium is reached exactly as on SimVowels, and the factors are again read best from the
aggregate. But the lag is now present in **every** subspace (it shapes the whole spectrum), and only the
gain leans on one component (the mid band, OC2). The selectivity is lower than on SimVowels, though still
above that of random blocks: when the factors are not localized in frequency, the components specialize
less, and the aggregate, which combines them, is what reads both factors well. This is the case the
paper describes for SimCoupled.
""")

# ------------------------------------------------------------------ appendices
md(r"""
---
## Appendix A. Proposition 2, checked on the loss alone

Section 4 showed a network reaching the predicted values. Here the loss is minimized **without any
network**: the logits of $p$ and $r_1,\dots,r_C$ are the parameters. The minimum found matches the
predicted divergences and the predicted minimal loss for every number of components.
""")

code(r"""
print(f"{'C':>2}{'j_C':>9}{'D(comp,orig)':>14}{'D(comp,comp)':>14}{'loss':>9}{'predicted':>11}")
for C in (2, 3, 4, 5):
    torch.manual_seed(0)
    a = torch.randn(1, 8, requires_grad=True); b = torch.randn(C, 1, 8, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=0.05)
    for _ in range(10000):
        out = vda.decomposition_loss(a, b); opt.zero_grad(); out.loss.backward(); opt.step()
    print(f"{C:>2}{vda.j_C(C):>9.4f}{out.js_pos.mean():>14.4f}{out.js_neg.mean():>14.4f}{out.loss.item():>9.4f}{training.optimum_loss(C):>11.4f}")
""")

md(r"""
The two forces cannot both win completely: for any distributions,
$D_{JS}(r_i\|r_j)\le 2\,[D_{JS}(r_i\|p)+D_{JS}(r_j\|p)]$ (Proposition 2(c)), so separating two components
always moves them away from the original. Checked on 20,000 random triples:
""")

code(r"""
g = torch.Generator().manual_seed(0)
lp = torch.log_softmax(3 * torch.randn(20000, 3, 16, generator=g), -1)
lhs = vda.js_divergence_from_logprobs(lp[:, 0], lp[:, 1])
rhs = 2 * (vda.js_divergence_from_logprobs(lp[:, 0], lp[:, 2]) + vda.js_divergence_from_logprobs(lp[:, 1], lp[:, 2]))
print(f"violations: {(lhs > rhs + 1e-12).sum().item()} of {len(lhs)}")
""")

md(r"""
## Appendix B. Frame level: one input per sequence, 40 frames each

So far each 0.1 s segment was one input. The loss can also treat a 4 s sequence as one input made of
40 frames. As in the paper (Eq. 7), the divergences of the frames are then **summed** and the sum is
clipped at 1. With 40 frames, the separation term reaches the clip long before the components are
disjoint, and beyond the clip it stops pushing; so the per-frame values settle below the predictions.
Averaging over frames instead (`frame_reduction="mean"`) keeps every frame's divergence below 1, and each
frame reaches the predicted values.
""")

code(r"""
xs, xcs = x.view(10, 40, -1), xc.view(3, 10, 40, -1)
mask = torch.ones(10, 40, dtype=torch.bool)
res = {}
for red in ('sum', 'mean'):
    torch.manual_seed(0)
    m = vda.VDA(training.mlp(100), 3, frame_reduction=red)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(1000):
        out = m(xs, xcs, mask=mask); opt.zero_grad(); out.loss.backward(); opt.step()
    with torch.no_grad():
        hh, hc = m.embed(xs, xcs)
    res[red] = training.per_input_divergences(torch.cat([hh[None], hc]).reshape(4, 400, -1))
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
for ax, red in zip(axes, ('sum', 'mean')):
    a, b = res[red]
    bins = np.linspace(0, 0.72, 73)
    ax.hist(a.ravel(), bins=bins, color='tab:blue', alpha=0.8, label='D(component, original) per frame')
    ax.hist(b.ravel(), bins=bins, color='0.45', alpha=0.8, label='D(component, component) per frame')
    ax.axvline(vda.j_C(3), color='k', ls=':', lw=0.8); ax.axvline(LN2, color='k', ls=':', lw=0.8)
    ax.set(title=f'frame_reduction="{red}"', xlabel='nats')
axes[0].set_ylabel('frames'); axes[1].legend(fontsize=7, frameon=False, loc='upper left')
plt.tight_layout(); plt.show()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "vda_demo.ipynb")
print("wrote vda_demo.ipynb with", len(cells), "cells")
