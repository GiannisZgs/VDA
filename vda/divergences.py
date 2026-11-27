"""Divergences used by the VDA objective.

All divergences are in nats. The Jensen-Shannon divergence is computed from
log-probabilities, which keeps it finite and differentiable even when a
softmax output underflows to zero.
"""
from __future__ import annotations

import math

import torch


def js_divergence_from_logprobs(logp: torch.Tensor, logq: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Jensen-Shannon divergence D_JS(p || q) between distributions given as log-probabilities.

    D_JS(p || q) = 1/2 KL(p || m) + 1/2 KL(q || m), with m = (p + q) / 2.
    The result lies in [0, ln 2]. Broadcasting follows torch rules; ``dim`` is reduced.
    """
    logm = torch.logaddexp(logp, logq) - math.log(2.0)
    p = logp.exp()
    q = logq.exp()
    # 0 * log 0 = 0 for entries with zero probability
    kl_pm = torch.where(p > 0, p * (logp - logm), torch.zeros_like(p)).sum(dim)
    kl_qm = torch.where(q > 0, q * (logq - logm), torch.zeros_like(q)).sum(dim)
    return 0.5 * (kl_pm + kl_qm)


def js_divergence_from_logits(a: torch.Tensor, b: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """D_JS(softmax(a) || softmax(b)), the divergence between two normalized embeddings."""
    return js_divergence_from_logprobs(torch.log_softmax(a, dim), torch.log_softmax(b, dim), dim)


def js_divergence(p: torch.Tensor, q: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """D_JS(p || q) for distributions given as probabilities (zeros allowed).

    Zeros are floored at the smallest positive float, which changes the value by less
    than 1e-35 and keeps the gradient finite.
    """
    tiny = torch.finfo(p.dtype).tiny
    return js_divergence_from_logprobs(p.clamp_min(tiny).log(), q.clamp_min(tiny).log(), dim)


def j_C(C: int) -> float:
    """Predicted D_JS(r_i || p) at the optimum of Proposition 2(b).

    For C components with disjoint supports and p = (1/C) sum_i r_i:
        j_C = 1/2 [ ln(2C/(C+1)) + (1/C) ln(2/(C+1)) + (1 - 1/C) ln 2 ],
    e.g. j_2 ~ 0.216, j_3 ~ 0.318, j_4 ~ 0.380.
    """
    if C < 2:
        raise ValueError("Proposition 2 needs C >= 2 components")
    return 0.5 * (math.log(2 * C / (C + 1)) + math.log(2 / (C + 1)) / C + (1 - 1 / C) * math.log(2))


def gaussian_kl_to_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Closed-form KL( N(mu, diag exp(logvar)) || N(0, I) ), summed over the last dimension."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1)
