"""Variational decomposition autoencoding (VDA) as a standalone, network-agnostic objective.

    model = vda.VDA(encoder, n_components=C)        # any encoder: (N, ...) -> (N, d)
    out = model(x, x_components)                    # x (N, ...), x_components (C, N, ...), e.g. vda.fourier_bands(x, C)
    out.loss.backward()
    out.js_neg, out.js_pos                          # at the optimum: ln 2 and vda.j_C(C)
    features = model.representation(x, x_components)   # [h_X; h_1; ...; h_C]

See README.md and examples/quickstart.py.
"""
from .decompositions import fourier_bands, project, random_orthogonal_subspaces
from .divergences import (
    gaussian_kl_to_standard_normal,
    j_C,
    js_divergence,
    js_divergence_from_logits,
    js_divergence_from_logprobs,
)
from .frames import select_frames
from .heads import GaussianHeads
from .loss import DecompositionLossOutput, VDALossOutput, decomposition_loss, prior_loss, vda_loss
from .model import VDA, VDAOutput

__version__ = "0.1.0"

__all__ = [
    "VDA", "VDAOutput", "GaussianHeads",
    "decomposition_loss", "prior_loss", "vda_loss", "DecompositionLossOutput", "VDALossOutput",
    "select_frames",
    "js_divergence", "js_divergence_from_logits", "js_divergence_from_logprobs",
    "gaussian_kl_to_standard_normal", "j_C",
    "fourier_bands", "project", "random_orthogonal_subspaces",
]
