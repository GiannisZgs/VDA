"""Unit tests of the vda package.

* frame pairing and selection: component i of frame f is compared with frame f of the original;
  every valid frame of each utterance (of any length) can be sampled, each at most once;
* the loss equals an explicit loop over utterances, frames, components and pairs (Eq. 7);
* the prior term sums the closed-form KL over the selected frames and averages over heads;
* divergences: bounds, numerical stability, j_C, the trade-off bound of Proposition 2(c);
* Proposition 2: minimizing the loss over free logits reaches D_JS(r_i||r_j) = ln 2, D_JS(r_i||p) = j_C;
* decompositions are orthogonal and complete; the VDA module runs and backpropagates.

The same results are shown with figures in notebooks/vda_demo.ipynb (toy data) and
notebooks/vda_pythia.ipynb (a pretrained language model, also tested in test_pythia_vda.py).
"""
import math
import os
import sys
from itertools import combinations

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import vda  # noqa: E402



@pytest.fixture(autouse=True)
def float64():
    """These tests compare against exact values, so they run in double precision."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


# ---------------------------------------------------------------- helpers
def random_batch(lengths, C=3, d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    B, T = len(lengths), max(lengths)
    h = torch.randn(B, T, d, generator=g)
    hc = torch.randn(C, B, T, d, generator=g)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b, n in enumerate(lengths):
        mask[b, :n] = True
    return h, hc, mask


def naive_loss(h, hc, mask, w_pos=1.0, w_neg=1.0):
    """Explicit loops over utterances, frames, components: the definition of Eq. 7."""
    C, B = hc.shape[:2]
    pairs = list(combinations(range(C), 2))
    ce_pos, ce_neg = torch.zeros(C), torch.zeros(len(pairs))
    n_utt = 0
    for b in range(B):
        frames = [t for t in range(h.shape[1]) if mask[b, t]]
        if not frames:
            continue
        n_utt += 1
        for i in range(C):
            s = sum(vda.js_divergence_from_logits(hc[i, b, t], h[b, t]) for t in frames)
            ce_pos[i] += -torch.log(1 - s.clamp(0, 1)).clamp_min(-100)  # BCE clamps log at -100
        for q, (i, j) in enumerate(pairs):
            s = sum(vda.js_divergence_from_logits(hc[i, b, t], hc[j, b, t]) for t in frames)
            ce_neg[q] += -torch.log(s.clamp(0, 1)).clamp_min(-100)
    ce_pos, ce_neg = ce_pos / n_utt, ce_neg / n_utt
    return (w_pos * ce_pos).sum() + (w_neg * ce_neg).sum(), ce_pos, ce_neg


# ---------------------------------------------------------------- frame pairing and selection
def test_components_are_compared_frame_by_frame():
    """Component i of frame f is compared with the original of frame f (and of no other frame)."""
    g = torch.Generator().manual_seed(0)
    B, T, d, C = 2, 6, 5, 3
    h = torch.randn(B, T, d, generator=g)
    hc = h.unsqueeze(0).repeat(C, 1, 1, 1)                 # every component equals its own frame
    out = vda.decomposition_loss(h, hc)
    assert torch.allclose(out.s_pos, torch.zeros_like(out.s_pos), atol=1e-12)
    hc_shift = hc.roll(1, dims=2)                          # the same rows paired with other frames
    assert (vda.decomposition_loss(h, hc_shift).s_pos > 1e-3).all()


@pytest.mark.parametrize("n_frames", ["all", 1, 2, 4, 100])
def test_select_frames_unequal_lengths(n_frames):
    lengths = [3, 8, 5, 0, 1]
    _, _, mask = random_batch(lengths)
    g = torch.Generator().manual_seed(1)
    sel = vda.select_frames(mask, n_frames, g)
    assert not (sel & ~mask).any()                             # only valid frames of each utterance
    for b, n in enumerate(lengths):
        k = n if n_frames == "all" else min(n, n_frames)
        assert int(sel[b].sum()) == k                          # each valid frame at most once


def test_select_frames_covers_tail_of_long_utterances():
    """Over many draws, every valid frame (including the tail) is sampled about equally often."""
    lengths = [3, 8, 5]
    _, _, mask = random_batch(lengths)
    g = torch.Generator().manual_seed(0)
    counts = torch.zeros(mask.shape)
    n_draws = 4000
    for _ in range(n_draws):
        counts += vda.select_frames(mask, 2, g).double()
    for b, n in enumerate(lengths):
        freq = counts[b, :n] / n_draws
        assert torch.allclose(freq, torch.full((n,), min(2, n) / n), atol=0.04)
        assert counts[b, n:].sum() == 0


# ---------------------------------------------------------------- equivalence
@pytest.mark.parametrize("lengths", [[4, 4, 4], [3, 8, 5], [1, 6]])
def test_vda_matches_naive_definition(lengths):
    h, hc, mask = random_batch(lengths, C=4)
    out = vda.decomposition_loss(h, hc, mask, n_frames="all", w_pos=[1.0, 0.5, 2.0, 2.0], w_neg=0.7)
    ref, ce_pos, ce_neg = naive_loss(h, hc, mask, torch.tensor([1.0, 0.5, 2.0, 2.0]), 0.7)
    assert torch.allclose(out.loss, ref, atol=1e-10)
    assert torch.allclose(out.ce_pos, ce_pos, atol=1e-10)
    assert torch.allclose(out.ce_neg, ce_neg, atol=1e-10)


def test_prior_sums_selected_frames_and_averages_heads():
    g = torch.Generator().manual_seed(0)
    C, B, T, k = 3, 2, 5, 4
    mu, logvar = torch.randn(C, B, T, k, generator=g), torch.randn(C, B, T, k, generator=g)
    sel = torch.rand(B, T, generator=g) > 0.4
    ours = vda.prior_loss(mu, logvar, sel)
    # per head: closed-form KL summed over the selected frames; then averaged over heads
    ref = 0
    for i in range(C):
        m, lv = mu[i][sel], logvar[i][sel]
        ref = ref + (-0.5 * (1 + lv - m.pow(2) - lv.exp()).sum(dim=-1)).sum()
    assert torch.allclose(ours, ref / C)


# ---------------------------------------------------------------- divergences and Proposition 2
def test_js_bounds_and_stability():
    a = torch.tensor([[50.0, -50.0, 0.0], [0.0, 0.0, 0.0]], requires_grad=True)
    b = torch.tensor([[-50.0, 50.0, 0.0], [0.0, 0.0, 0.0]])
    js = vda.js_divergence_from_logits(a, b)
    assert torch.allclose(js[0], torch.tensor(math.log(2)), atol=1e-12)
    assert abs(float(js[1].detach())) < 1e-15
    js.sum().backward()
    assert torch.isfinite(a.grad).all()


def test_j_C_values():
    assert abs(vda.j_C(2) - 0.21576) < 1e-5
    assert abs(vda.j_C(3) - 0.31826) < 1e-5
    # j_C equals D_JS(r_i || mixture) for disjoint one-hot components
    for C in range(2, 8):
        r = torch.eye(C)
        p = r.mean(0)
        assert torch.allclose(vda.js_divergence(r, p.expand(C, C)), torch.full((C,), vda.j_C(C)), atol=1e-12)


def test_proposition_2c_tradeoff_bound():
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        lp = torch.log_softmax(3 * torch.randn(3, 10, generator=g), -1)
        ri, rj, p = lp
        lhs = vda.js_divergence_from_logprobs(ri, rj)
        rhs = 2 * (vda.js_divergence_from_logprobs(ri, p) + vda.js_divergence_from_logprobs(rj, p))
        assert lhs <= rhs + 1e-12


@pytest.mark.parametrize("C", [2, 3, 4])
def test_proposition_2_optimum_with_free_logits(C):
    """Minimizing L_SSLDec over free logits reaches D_JS(r_i||r_j) = ln 2 and D_JS(r_i||p) = j_C."""
    torch.manual_seed(0)
    a = torch.randn(1, 8, requires_grad=True)
    b = torch.randn(C, 1, 8, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=0.05)
    for _ in range(12000):
        out = vda.decomposition_loss(a, b)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
    optimum = -C * math.log(1 - vda.j_C(C)) - C * (C - 1) / 2 * math.log(math.log(2))
    print(f"\nC={C}: loss {out.loss.item():.5f} (predicted {optimum:.5f}), "
          f"D_JS(r_i||p) {out.js_pos.tolist()} (predicted {vda.j_C(C):.4f}), "
          f"D_JS(r_i||r_j) {out.js_neg.tolist()} (predicted {math.log(2):.4f})")
    assert abs(out.loss.item() - optimum) < 1e-4
    assert torch.allclose(out.js_neg, torch.full_like(out.js_neg, math.log(2)), atol=1e-3)
    assert torch.allclose(out.js_pos, torch.full_like(out.js_pos, vda.j_C(C)), atol=1e-3)


# ---------------------------------------------------------------- decompositions and module
def test_decompositions_orthogonal_and_complete():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 64, generator=g)
    comps = vda.fourier_bands(x, 4)
    assert torch.allclose(comps.sum(0), x, atol=1e-10)
    gram = torch.einsum("ibt,jbt->bij", comps, comps)
    off = gram - torch.diag_embed(torch.diagonal(gram, dim1=1, dim2=2))
    assert off.abs().max() < 1e-9
    bases = vda.random_orthogonal_subspaces(12, [4, 4, 4], g)
    pc = vda.project(x[:, :12], bases)
    assert torch.allclose(pc.sum(0), x[:, :12], atol=1e-10)
    assert torch.einsum("bk,bk->b", pc[0], pc[1]).abs().max() < 1e-10


@pytest.mark.parametrize("frame_level", [False, True])
def test_vda_module_runs_and_backpropagates(frame_level):
    torch.manual_seed(0)
    C, B, K, d, T = 3, 4, 10, 6, 7
    if frame_level:
        enc = torch.nn.Sequential(torch.nn.Linear(K, 16), torch.nn.GELU(), torch.nn.Linear(16, d))
        x = torch.randn(B, T, K)
        mask = torch.ones(B, T, dtype=torch.bool)
        mask[0, 5:] = False
    else:
        enc = torch.nn.Sequential(torch.nn.Linear(K, 16), torch.nn.GELU(), torch.nn.Linear(16, d))
        x = torch.randn(B, K)
        mask = None
    bases = vda.random_orthogonal_subspaces(K, [3, 3, 4])
    xc = vda.project(x, bases)
    model = vda.VDA(enc, C, embed_dim=d, latent_dim=2, beta=0.5, n_frames=3)
    out = model(x, xc, mask=mask)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert out.l_prior > 0
    assert all(p.grad is not None for p in model.parameters())
    rep = model.representation(x, xc)
    assert rep.shape[-1] == C * 2
    model = vda.VDA(enc, C, embed_dim=d, latent_dim=2, beta=0.5, n_frames=3, original_head=True)
    out = model(x, xc, mask=mask)
    assert out.mu_original.shape == out.mu.shape[1:]
    assert model.representation(x, xc).shape[-1] == (C + 1) * 2
