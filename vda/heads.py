"""Gaussian heads: one (mean, log-variance) projection per component subspace."""
from __future__ import annotations

import torch
from torch import nn


class GaussianHeads(nn.Module):
    """C independent Gaussian heads, q(z_i | x_i) = N(mu_i(h_i), diag exp(logvar_i(h_i))).

    Head i reads only the embedding of component i, so the inference model has the
    factorized structure of Proposition 1 (no conditioning between components). The
    heads share the encoder and differ only in these final linear projections.
    """

    def __init__(self, embed_dim: int, latent_dim: int, n_components: int):
        super().__init__()
        self.mean = nn.ModuleList(nn.Linear(embed_dim, latent_dim) for _ in range(n_components))
        self.logvar = nn.ModuleList(nn.Linear(embed_dim, latent_dim) for _ in range(n_components))

    def forward(self, h_components: torch.Tensor):
        """h_components: (C, B, d) or (C, B, T, d) -> mu, logvar of shape (C, B, [T,] k)."""
        mu = torch.stack([m(h) for m, h in zip(self.mean, h_components)])
        logvar = torch.stack([v(h) for v, h in zip(self.logvar, h_components)])
        return mu, logvar
