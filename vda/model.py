"""Wrap any encoder with the VDA objective."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .frames import FrameCount
from .heads import GaussianHeads
from .loss import VDALossOutput, vda_loss


@dataclass
class VDAOutput:
    loss: torch.Tensor
    l_recon: torch.Tensor
    l_ortho: torch.Tensor
    l_prior: torch.Tensor
    h: torch.Tensor                    # (B, [T,] d) embedding of the original
    h_components: torch.Tensor         # (C, B, [T,] d) embeddings of the components
    mu: Optional[torch.Tensor]         # (C, B, [T,] k) means of the component heads
    logvar: Optional[torch.Tensor]
    details: VDALossOutput
    mu_original: Optional[torch.Tensor] = None       # (B, [T,] k) mean of the original's head
    logvar_original: Optional[torch.Tensor] = None

    @property
    def js_pos(self) -> torch.Tensor:
        """(C,) mean D_JS(r_i || p) per component; at the optimum every entry equals ``vda.j_C(C)``."""
        return self.details.decomposition.js_pos

    @property
    def js_neg(self) -> torch.Tensor:
        """(C(C-1)/2,) mean D_JS(r_i || r_j) per pair of components; at the optimum every entry is ln 2."""
        return self.details.decomposition.js_neg


class VDA(nn.Module):
    """Train any encoder with variational decomposition autoencoding.

    The same ``encoder`` embeds the original x and each of its C components; the
    decomposition terms act on these embeddings, and optional Gaussian heads (one per
    component) add the prior term. The decomposition itself is done outside (see
    ``vda.decompositions``), so any decomposition model can be used.

    Args:
        encoder: maps (N, *input_shape) to (N, d) [one embedding per input] or
            (N, T, d) [one per frame]. It is applied to the C + 1 signals in one batch.
        n_components: C.
        embed_dim, latent_dim: if latent_dim is given, Gaussian heads d -> k are added, one per
            component; with ``original_head`` also one for the original. The aggregated
            representation [z_X; z_1; ...; z_C] (``representation``) concatenates their means.
        original_head: add a Gaussian head for the original. As in DecVAE, it is not part of the
            prior term unless ``regularize_original`` is True.
        beta, prior_scale: weight of the prior term (beta * prior_scale * L_prior).
        n_frames, w_pos, w_neg, clip, frame_reduction: see ``vda.loss.decomposition_loss``.
    """

    def __init__(
        self,
        encoder: nn.Module,
        n_components: int,
        embed_dim: Optional[int] = None,
        latent_dim: Optional[int] = None,
        beta: float = 0.0,
        prior_scale: float = 1.0,
        n_frames: FrameCount = "all",
        w_pos=1.0,
        w_neg=1.0,
        clip: Optional[float] = 1.0,
        frame_reduction: str = "sum",
        original_head: bool = False,
        regularize_original: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.n_components = n_components
        self.heads = None
        if latent_dim is not None:
            if embed_dim is None:
                raise ValueError("embed_dim is needed to build the Gaussian heads")
            self.heads = GaussianHeads(embed_dim, latent_dim, n_components)
        self.original_head = None
        if original_head:
            if self.heads is None:
                raise ValueError("original_head needs latent_dim and embed_dim")
            self.original_head = GaussianHeads(embed_dim, latent_dim, 1)
        self.regularize_original = regularize_original
        self.beta = beta
        self.prior_scale = prior_scale
        self.loss_kwargs = dict(n_frames=n_frames, w_pos=w_pos, w_neg=w_neg, clip=clip, frame_reduction=frame_reduction)

    def embed(self, x: torch.Tensor, x_components: torch.Tensor):
        """Embed x (B, ...) and its components (C, B, ...) with the shared encoder."""
        C, B = x_components.shape[:2]
        if C != self.n_components:
            raise ValueError(f"expected {self.n_components} components, got {C}")
        allx = torch.cat([x.unsqueeze(0), x_components], 0)            # (C+1, B, ...)
        out = self.encoder(allx.reshape((C + 1) * B, *x.shape[1:]))
        out = out.reshape(C + 1, B, *out.shape[1:])
        return out[0], out[1:]

    def forward(
        self,
        x: torch.Tensor,
        x_components: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> VDAOutput:
        h, hc = self.embed(x, x_components)
        mu = logvar = mu_x = logvar_x = None
        if self.heads is not None:
            mu, logvar = self.heads(hc)
        if self.original_head is not None:
            mu_x, logvar_x = (a[0] for a in self.original_head(h.unsqueeze(0)))
        mu_p, logvar_p = mu, logvar
        if mu_x is not None and self.regularize_original:
            mu_p, logvar_p = torch.cat([mu_x[None], mu]), torch.cat([logvar_x[None], logvar])
        out = vda_loss(h, hc, mu_p, logvar_p, beta=self.beta, prior_scale=self.prior_scale,
                       mask=mask, generator=generator, **self.loss_kwargs)
        return VDAOutput(out.loss, out.l_recon, out.l_ortho, out.l_prior, h, hc, mu, logvar, out, mu_x, logvar_x)

    @torch.no_grad()
    def representation(self, x: torch.Tensor, x_components: torch.Tensor) -> torch.Tensor:
        """The aggregated representation [z_X; z_1; ...; z_C]: the head means of the original (with
        ``original_head``) and of the components, concatenated; the embeddings [h; h_1; ...; h_C]
        without heads."""
        h, hc = self.embed(x, x_components)
        if self.heads is None:
            return torch.cat([h] + list(hc), dim=-1)
        z = list(self.heads(hc)[0])
        if self.original_head is not None:
            z = [self.original_head(h.unsqueeze(0))[0][0]] + z
        return torch.cat(z, dim=-1)
