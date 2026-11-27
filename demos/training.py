"""Train an MLP with the VDA objective and keep snapshots of its latent space during training."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

import vda

LN2 = math.log(2)


def mlp(d_in: int, d_out: int = 16, width: int = 256) -> nn.Module:
    """The encoder used in all demos: two hidden layers of 256 units."""
    return nn.Sequential(nn.Linear(d_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                         nn.Linear(width, d_out))


def optimum_loss(C: int) -> float:
    """Minimum of L_recon + L_ortho at the equilibrium of Proposition 2."""
    return -C * math.log(1 - vda.j_C(C)) - C * (C - 1) / 2 * math.log(LN2)


def snapshot_steps(steps: int, n: int = 40) -> list:
    """Roughly log-spaced steps (dense at the start, where most of the change happens)."""
    s = np.unique(np.round(np.geomspace(1, steps, n)).astype(int))
    return [0] + s.tolist()


@dataclass
class Snapshot:
    step: int
    h: np.ndarray            # (C + 1, n_viz, d) embeddings: index 0 is the original, 1..C the components
    mu: np.ndarray           # (C, n_viz, k) means of the component heads
    js_pos: np.ndarray       # (C,) batch means of D_JS(r_i || p)
    js_neg: np.ndarray       # (P,) batch means of D_JS(r_i || r_j)
    mu_x: np.ndarray = None  # (n_viz, k) mean of the original's head


@dataclass
class Run:
    beta: float
    C: int
    history: dict = field(default_factory=dict)
    snapshots: list = field(default_factory=list)
    initial: tuple = None        # (h, mu, mu_x) of all inputs before training
    model: nn.Module = None
    seconds: float = 0.0


def train(x, xc, beta=0.0, steps=1500, latent_dim=8, embed_dim=16, lr=3e-3, seed=0,
          viz_idx=None, n_snapshots=40, log_every=0) -> Run:
    """Full-batch Adam on (x, xc) with the VDA objective; snapshots of the viz subset at log-spaced steps.

    x: (N, F) features of the originals; xc: (C, N, F) features of the components. The prior term is
    averaged over inputs (prior_scale = 1 / N), so beta is a per-input weight.
    """
    torch.manual_seed(seed)
    C, N = xc.shape[0], xc.shape[1]
    model = vda.VDA(mlp(x.shape[-1], embed_dim), C, embed_dim=embed_dim, latent_dim=latent_dim,
                    beta=beta, prior_scale=1.0 / N, original_head=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    viz_idx = np.arange(min(N, 300)) if viz_idx is None else viz_idx
    snap_at = set(snapshot_steps(steps, n_snapshots))
    run = Run(beta, C)
    run.initial = latents(model, x, xc)
    hist = {k: [] for k in ("step", "loss", "l_recon", "l_ortho", "kl_per_input", "js_pos", "js_neg")}
    t0 = time.time()
    for step in range(steps + 1):
        out = model(x, xc)
        d = out.details.decomposition
        if step in snap_at:
            hv, muv, muxv = latents(model, x[viz_idx], xc[:, viz_idx])
            run.snapshots.append(Snapshot(step, hv, muv, d.js_pos.numpy().copy(), d.js_neg.numpy().copy(), muxv))
        hist["step"].append(step)
        hist["loss"].append(out.loss.item())
        hist["l_recon"].append(out.l_recon.item())
        hist["l_ortho"].append(out.l_ortho.item())
        hist["kl_per_input"].append(out.l_prior.item() / N)
        hist["js_pos"].append(d.js_pos.tolist())
        hist["js_neg"].append(d.js_neg.tolist())
        if log_every and step % log_every == 0:
            print(f"  step {step:>5}  loss {out.loss.item():.4f}  D(r_i,p) {d.js_pos.mean():.4f}  "
                  f"D(r_i,r_j) {d.js_neg.mean():.4f}  KL/input {out.l_prior.item() / N:.3f}")
        if step == steps:
            break
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        sched.step()
    run.history = {k: np.array(v) for k, v in hist.items()}
    run.model, run.seconds = model, time.time() - t0
    return run


@torch.no_grad()
def latents(model, x, xc):
    """Embeddings h (C + 1, N, d), component head means mu (C, N, k) and original head mean mu_x (N, k)."""
    h, hc = model.embed(x, xc)
    mu, _ = model.heads(hc)
    mu_x = model.original_head(h.unsqueeze(0))[0][0]
    return torch.cat([h[None], hc]).numpy(), mu.numpy(), mu_x.numpy()


def blocks(C, k):
    """Column indices of the subspaces X, OC1, ..., OCC of an aggregated representation."""
    return [np.arange(g * k, (g + 1) * k) for g in range(C + 1)]


def probe_accuracy(z_train, y_train, z_test, y_test) -> float:
    """Accuracy of a linear (logistic-regression) read-out of a factor from a latent."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(z_train)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(z_train), y_train)
    return float(clf.score(sc.transform(z_test), y_test))


def per_input_divergences(h):
    """From embeddings h (C + 1, N, d): D_JS(r_i || p) (C, N) and D_JS(r_i || r_j) (P, N) per input."""
    h = torch.as_tensor(h)
    lp, lr = h[0].log_softmax(-1), h[1:].log_softmax(-1)
    C = lr.shape[0]
    jp = vda.js_divergence_from_logprobs(lr, lp[None])
    jn = torch.stack([vda.js_divergence_from_logprobs(lr[i], lr[j]) for i in range(C) for j in range(i + 1, C)])
    return jp.numpy(), jn.numpy()


def at_optimum(h, tol=1e-3):
    """Share of inputs whose divergences are all within tol of the predictions of Proposition 2."""
    jp, jn = per_input_divergences(h)
    C = jp.shape[0]
    ok = (np.abs(jp - vda.j_C(C)) < tol).all(0) & (np.abs(jn - LN2) < tol).all(0)
    return float(ok.mean())
