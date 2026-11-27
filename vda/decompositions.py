"""Simple decompositions with exact orthogonality and reconstruction.

VDA needs, for each input x, C components x^(1..C) that are (at least approximately)
mutually orthogonal and sum to x. The two decompositions here satisfy both exactly,
which makes them convenient for tests and toy experiments. Any other decomposition
(EMD, VMD, EWT, filter banks, a learned one) can be used with VDA by producing a
(C, B, ...) tensor of components.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch


def random_orthogonal_subspaces(
    dim: int,
    sizes: Sequence[int],
    generator: Optional[torch.Generator] = None,
    dtype=None,
) -> list[torch.Tensor]:
    """Bases U_i (dim x sizes[i]) of mutually orthogonal subspaces V_i of R^dim."""
    total = sum(sizes)
    if total > dim:
        raise ValueError("the subspaces do not fit in R^dim")
    a = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)
    bases, start = [], 0
    for k in sizes:
        bases.append(q[:, start:start + k].to(dtype or torch.get_default_dtype()))
        start += k
    return bases


def project(x: torch.Tensor, bases: Sequence[torch.Tensor]) -> torch.Tensor:
    """Orthogonal projections P_i x = U_i U_i^T x of x (..., dim) -> (C, ..., dim).

    If the bases span R^dim, the components sum to x exactly.
    """
    return torch.stack([(x @ u) @ u.T for u in bases])


def fourier_bands(x: torch.Tensor, n_bands: int, dim: int = -1, edges: Optional[Sequence[int]] = None) -> torch.Tensor:
    """Split x into n_bands zero-phase, ideal band-pass components along ``dim``.

    The rFFT bins are split into contiguous bands (equal widths unless ``edges``, the
    bin indices where bands start, is given). The components are exactly orthogonal
    and sum to x, an idealized version of the FD decomposition. Returns (C, *x.shape).
    """
    n = x.shape[dim]
    X = torch.fft.rfft(x, dim=dim)
    nb = X.shape[dim]
    if edges is None:
        edges = [round(b * nb / n_bands) for b in range(n_bands)]
    bounds = list(edges) + [nb]
    comps = []
    for b in range(n_bands):
        keep = torch.zeros(nb, dtype=torch.bool, device=x.device)
        keep[bounds[b]:bounds[b + 1]] = True
        shape = [1] * X.dim()
        shape[dim] = nb
        comps.append(torch.fft.irfft(X * keep.view(shape), n=n, dim=dim))
    return torch.stack(comps)
