"""Read-outs and the subspace analysis of the aggregated representation [z_X; z_1; ...; z_C].

Follows the subspace analysis of the paper (DecVAE, latent_analysis_utils/subspace_utils.py), at demo
scale: linear probes (standardized logistic regression) scored with the chance-normalised balanced
accuracy (0 = chance, 1 = perfect), the prediction matrix P (each subspace alone), the ablation matrix
A (drop when a subspace is removed), the selectivity of the subspaces, and the same quantities for random
partitions of the dimensions into blocks of the same size (the null for block structure).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler


def cn_bacc(y_true, y_pred, n_classes):
    """Chance-normalised balanced accuracy, from 0 (chance; below chance counts as chance) to 1 (perfect)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = balanced_accuracy_score(y_true, y_pred)
    return max(0.0, (b - 1.0 / n_classes) / (1.0 - 1.0 / n_classes))


def probe_score(Z, y, tr, te, cols=None, n_classes=None):
    """Score of a linear probe trained on the training rows (and the given columns) of Z."""
    cols = np.arange(Z.shape[1]) if cols is None else cols
    n_classes = n_classes or len(np.unique(y))
    sc = StandardScaler().fit(Z[tr][:, cols])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(Z[tr][:, cols]), y[tr])
    return cn_bacc(y[te], clf.predict(sc.transform(Z[te][:, cols])), n_classes)


def prediction_matrix(Z, factors, tr, te, groups):
    """P[g, f]: score of a probe trained on subspace g alone."""
    return np.array([[probe_score(Z, y, tr, te, cols) for y in factors.values()] for cols in groups])


def ablation_matrix(Z, factors, tr, te, groups, full):
    """A[g, f]: drop in score when subspace g is removed (probe retrained on the other subspaces)."""
    D = Z.shape[1]
    return np.array([[full[f] - probe_score(Z, y, tr, te, np.setdiff1d(np.arange(D), cols))
                      for f, y in enumerate(factors.values())] for cols in groups])


def _entropy_norm(p, base):
    p = p / p.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), -1)
    return h / np.log(base)


def selectivity(M):
    """Mass-weighted 1 - normalised entropy over factors, per subspace (1: every subspace relates to
    a single factor), as in the paper. Negative entries count as 0."""
    M = np.clip(np.nan_to_num(np.asarray(M, float)), 0, None)
    mass = M.sum(1)
    live = mass > 0
    if M.shape[1] < 2 or not live.any():
        return float("nan")
    s = 1.0 - _entropy_norm(M[live], M.shape[1])
    return float((s * mass[live]).sum() / mass[live].sum())


def subspace_analysis(Z, factors, groups, seed=0, train_share=0.7, n_null=20):
    """Full-latent scores, P, A and selectivities for the given subspaces and for random partitions."""
    rng = np.random.default_rng(seed)
    tr = rng.random(len(Z)) < train_share
    te = ~tr
    full = np.array([probe_score(Z, y, tr, te) for y in factors.values()])
    P = prediction_matrix(Z, factors, tr, te, groups)
    A = ablation_matrix(Z, factors, tr, te, groups, full)
    sizes = [len(g) for g in groups]
    null_P, null_sel = [], []
    for _ in range(n_null):
        perm = rng.permutation(Z.shape[1])
        rnd = np.split(perm, np.cumsum(sizes)[:-1])
        Pn = prediction_matrix(Z, factors, tr, te, rnd)
        null_P.append(Pn)
        null_sel.append(selectivity(Pn))
    return {"full": full, "P": P, "A": A, "selectivity_P": selectivity(P), "selectivity_A": selectivity(A),
            "null_P": np.mean(null_P, 0), "null_selectivity_P": float(np.mean(null_sel)),
            "null_selectivity_P_std": float(np.std(null_sel, ddof=1))}


def readout_table(latents, factors, seed=0, train_share=0.7):
    """Probe scores of several latents (name -> (N, D)) for several factors (name -> (N,) labels)."""
    rng = np.random.default_rng(seed)
    tr = rng.random(len(next(iter(factors.values())))) < train_share
    return {name: {f: probe_score(Z, y, tr, ~tr) for f, y in factors.items()} for name, Z in latents.items()}
