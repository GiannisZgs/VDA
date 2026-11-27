"""The VDA objective, independent of any network.

    L_VDA = L_recon + L_ortho + beta * L_prior

* L_recon and L_ortho form the self-supervised decomposition loss (L_SSLDec,
  Eq. 7 of the paper): for every utterance n, component i and pair i < j,

      s_pos[n, i]  = min{1, sum_{f in F_n} D_JS(r_{n,i,f} || p_{n,f})}
      s_neg[n, ij] = min{1, sum_{f in F_n} D_JS(r_{n,i,f} || r_{n,j,f})}
      L_recon = 1/B sum_n sum_i  w_pos[i]   * -log(1 - s_pos[n, i])
      L_ortho = 1/B sum_n sum_ij w_neg[ij]  * -log(s_neg[n, ij])

  with p = softmax(h) and r_i = softmax(h_i) over the embedding dimension.
* L_prior = 1/|I| sum_n sum_{f in F_n} sum_{i in I} KL(q(z_i | x_i) || N(0, I)),
  on the same frames F_n as the decomposition terms.

Shapes: sequence level, one embedding per utterance: h (B, d), h_components (C, B, d).
Frame level: h (B, T, d), h_components (C, B, T, d) and an optional valid-frame mask (B, T).
The sequence level is the frame level with T = 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F

from .divergences import gaussian_kl_to_standard_normal, js_divergence_from_logprobs
from .frames import FrameCount, select_frames

Weights = Union[float, Sequence[float], torch.Tensor]


@dataclass
class DecompositionLossOutput:
    loss: torch.Tensor            # L_recon + L_ortho (weighted)
    l_recon: torch.Tensor         # weighted reconstruction (alignment) term
    l_ortho: torch.Tensor         # weighted separation (orthogonality) term
    ce_pos: torch.Tensor          # (C,)  unweighted -log(1 - s_pos), averaged over utterances
    ce_neg: torch.Tensor          # (P,)  unweighted -log(s_neg), averaged over utterances
    s_pos: torch.Tensor           # (C, B) aggregated divergences after clipping
    s_neg: torch.Tensor           # (P, B)
    js_pos: torch.Tensor          # (C,)  mean D_JS(r_i || p) per selected frame
    js_neg: torch.Tensor          # (P,)  mean D_JS(r_i || r_j) per selected frame
    pairs: list = field(default_factory=list)   # [(i, j)] for the rows of s_neg / ce_neg / js_neg
    selected: Optional[torch.Tensor] = None     # (B, T) bool, frames used (None at sequence level)
    n_utterances: int = 0                       # utterances with at least one selected frame


def _expand_weights(w: Weights, n: int, name: str, device, dtype) -> torch.Tensor:
    w = torch.as_tensor(w, device=device, dtype=dtype)
    if w.dim() == 0:
        return w.expand(n)
    if w.numel() != n:
        raise ValueError(f"{name} must be a scalar or have {n} entries, got {w.numel()}")
    return w.reshape(n)


def decomposition_loss(
    h: torch.Tensor,
    h_components: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    n_frames: FrameCount = "all",
    w_pos: Weights = 1.0,
    w_neg: Weights = 1.0,
    clip: Optional[float] = 1.0,
    frame_reduction: str = "sum",
    generator: Optional[torch.Generator] = None,
    selected: Optional[torch.Tensor] = None,
) -> DecompositionLossOutput:
    """Self-supervised decomposition loss L_SSLDec = L_recon + L_ortho.

    Args:
        h: embeddings of the original signal, (B, d) or (B, T, d). Unnormalized: the
            softmax over d is applied here.
        h_components: embeddings of the C components, (C, B, d) or (C, B, T, d).
            Row [i, n, f] must be component i of frame f of utterance n.
        mask: (B, T) bool, valid frames (frame level only). Defaults to all frames.
        n_frames: frames sampled per utterance, "all" or an int (frame level only).
        w_pos: weight of each (component, original) term; scalar or C values.
        w_neg: weight of each (component, component) term; scalar or one value per
            pair, in the order of ``itertools.combinations(range(C), 2)``.
        clip: upper clip of the aggregated divergences (1.0 in the paper). None
            disables it, which is allowed only when the aggregate cannot exceed 1.
        frame_reduction: "sum" (paper, Eq. 7) or "mean" over the selected frames.
        generator: torch.Generator for the frame sampling.
        selected: optional precomputed (B, T) selection, overriding mask/n_frames.
    """
    if frame_reduction not in ("sum", "mean"):
        raise ValueError("frame_reduction must be 'sum' or 'mean'")
    sequence_level = h.dim() == 2
    if sequence_level:
        if h_components.dim() != 3:
            raise ValueError("sequence level: h is (B, d), so h_components must be (C, B, d)")
        h = h.unsqueeze(1)
        h_components = h_components.unsqueeze(2)
    elif h.dim() != 3 or h_components.dim() != 4:
        raise ValueError("frame level: h must be (B, T, d) and h_components (C, B, T, d)")
    C, B, T, d = h_components.shape
    if h.shape != (B, T, d):
        raise ValueError(f"h has shape {tuple(h.shape)}, expected {(B, T, d)}")
    if C < 2:
        raise ValueError("the decomposition loss needs at least 2 components")

    if selected is None:
        if mask is None:
            mask = torch.ones(B, T, dtype=torch.bool, device=h.device)
        selected = select_frames(mask, "all" if sequence_level else n_frames, generator)
    selected = selected.to(h.device).bool()
    sel = selected.to(h.dtype)                      # (B, T)
    counts = sel.sum(1)                              # frames per utterance
    valid = counts > 0
    n_utt = int(valid.sum())
    if n_utt == 0:
        raise ValueError("no frame selected in the batch")

    logp = torch.log_softmax(h, dim=-1)              # (B, T, d)
    logr = torch.log_softmax(h_components, dim=-1)  # (C, B, T, d)
    pairs = list(combinations(range(C), 2))
    ii = torch.tensor([p[0] for p in pairs], device=h.device)
    jj = torch.tensor([p[1] for p in pairs], device=h.device)

    js_pos_f = js_divergence_from_logprobs(logr, logp.unsqueeze(0))   # (C, B, T)
    js_neg_f = js_divergence_from_logprobs(logr[ii], logr[jj])        # (P, B, T)

    def aggregate(js_f):
        s = (js_f * sel).sum(-1)
        if frame_reduction == "mean":
            s = s / counts.clamp_min(1)
        return s

    s_pos = aggregate(js_pos_f)
    s_neg = aggregate(js_neg_f)
    if clip is not None:
        s_pos = s_pos.clamp(0.0, clip)
        s_neg = s_neg.clamp(0.0, clip)
    elif frame_reduction == "sum" and not sequence_level and (counts > 1).any():
        raise ValueError("clip=None with summed frames can exceed 1; use clip=1.0 or frame_reduction='mean'")

    # Binary cross-entropy: target 0 for (component, original), 1 for (component, component).
    vf = valid.to(h.dtype)
    ce_pos = (F.binary_cross_entropy(s_pos, torch.zeros_like(s_pos), reduction="none") * vf).sum(1) / n_utt
    ce_neg = (F.binary_cross_entropy(s_neg, torch.ones_like(s_neg), reduction="none") * vf).sum(1) / n_utt

    wp = _expand_weights(w_pos, C, "w_pos", h.device, h.dtype)
    wn = _expand_weights(w_neg, len(pairs), "w_neg", h.device, h.dtype)
    l_recon = (wp * ce_pos).sum()
    l_ortho = (wn * ce_neg).sum()

    n_sel = sel.sum()
    with torch.no_grad():
        js_pos = (js_pos_f * sel).sum((1, 2)) / n_sel
        js_neg = (js_neg_f * sel).sum((1, 2)) / n_sel

    return DecompositionLossOutput(
        loss=l_recon + l_ortho,
        l_recon=l_recon,
        l_ortho=l_ortho,
        ce_pos=ce_pos,
        ce_neg=ce_neg,
        s_pos=s_pos,
        s_neg=s_neg,
        js_pos=js_pos,
        js_neg=js_neg,
        pairs=pairs,
        selected=None if sequence_level else selected,
        n_utterances=n_utt,
    )


def prior_loss(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    selected: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """L_prior = 1/H sum_heads sum_selected KL(N(mu, exp(logvar)) || N(0, I)).

    Args:
        mu, logvar: (H, B, k) at sequence level or (H, B, T, k) at frame level, for the
            H regularized Gaussian heads (one per component, plus a projection head if used).
        selected: (B, T) bool, the frames used by the decomposition loss (frame level).
            The KL terms are summed over utterances and selected frames, as in the paper,
            so their scale grows with batch size and frame count.
    """
    kl = gaussian_kl_to_standard_normal(mu, logvar)   # (H, B) or (H, B, T)
    if kl.dim() == 3:
        if selected is None:
            raise ValueError("frame-level prior needs the selected frames")
        kl = kl * selected.to(kl.dtype).unsqueeze(0)
    return kl.sum() / mu.shape[0]


@dataclass
class VDALossOutput:
    loss: torch.Tensor
    l_recon: torch.Tensor
    l_ortho: torch.Tensor
    l_prior: torch.Tensor
    decomposition: DecompositionLossOutput


def vda_loss(
    h: torch.Tensor,
    h_components: torch.Tensor,
    mu: Optional[torch.Tensor] = None,
    logvar: Optional[torch.Tensor] = None,
    beta: float = 0.0,
    prior_scale: float = 1.0,
    **decomposition_kwargs,
) -> VDALossOutput:
    """Full VDA objective L_recon + L_ortho + beta * prior_scale * L_prior.

    ``prior_scale`` is a fixed scaling constant applied with beta. With beta = 0, or without Gaussian heads, the prior term
    vanishes (the DecAE setting).
    """
    dec = decomposition_loss(h, h_components, **decomposition_kwargs)
    if mu is not None and beta != 0.0:
        lp = prior_loss(mu, logvar, dec.selected)
    else:
        lp = torch.zeros((), device=h.device, dtype=h.dtype)
    loss = dec.loss + beta * prior_scale * lp
    return VDALossOutput(loss=loss, l_recon=dec.l_recon, l_ortho=dec.l_ortho, l_prior=lp, decomposition=dec)
