"""The SimVowels / SimCoupled demo pipeline (notebooks/vda_demo.ipynb), at test scale.

* the Fourier-band decomposition is exactly orthogonal and complete on both datasets;
* training the MLP with VDA on SimVowels reaches the equilibrium of Proposition 2 for beta = 0.1;
* the aggregated representation [z_X; z_1; z_2; z_3] reads both factors better than any single subspace;
* subspace analysis: the vowel is read better from the low band (F1) than from the high band, the
  speaker better from the high band than from the low band, and the subspaces are more selective than
  random blocks of the same dimensions.
"""
import math
import os
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("scipy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import vda  # noqa: E402
from demos import simdata, training  # noqa: E402


@pytest.mark.parametrize("make", [simdata.sim_vowels, simdata.sim_coupled])
def test_decomposition_is_orthogonal_and_complete(make):
    data = make(n_sequences=2)
    comps = simdata.fourier_decompose(data.segments, simdata.BAND_EDGES)
    scale = float(np.abs(data.segments).max())
    assert np.abs(comps.sum(0) - data.segments).max() < 1e-5 * scale
    energy = (data.segments ** 2).sum(1).max()
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.abs((comps[i] * comps[j]).sum(1)).max() < 1e-5 * energy


def test_simvowels_equilibrium_aggregate_and_subspaces():
    from demos import analysis
    data = simdata.sim_vowels(n_sequences=10)
    x, xc, _ = simdata.features(data)
    run = training.train(x, xc, beta=0.1, steps=1000)
    h = training.latents(run.model, x, xc)[0]
    jp, jn = training.per_input_divergences(h)
    print(f"\nSimVowels: D(comp, orig) {np.median(jp):.4f} (pred. {vda.j_C(3):.4f}), "
          f"D(comp, comp) {np.median(jn):.4f} (pred. {math.log(2):.4f}), at optimum {training.at_optimum(h):.0%}")
    assert abs(np.median(jp) - vda.j_C(3)) < 1e-3 and abs(np.median(jn) - math.log(2)) < 1e-3
    Z = np.concatenate(list(h), -1)                                # [h_X; h_1; h_2; h_3]
    sa = analysis.subspace_analysis(Z, data.factors, training.blocks(3, h.shape[-1]))
    print("aggregate:", dict(zip(data.factors, sa["full"].round(2))), "\nP (rows X, OC1, OC2, OC3):\n", sa["P"].round(2),
          f"\nselectivity {sa['selectivity_P']:.2f}, random blocks {sa['null_selectivity_P']:.2f}")
    assert (sa["full"][None] >= sa["P"] - 1e-9).all()             # the aggregate reads best
    vowel, speaker = 0, 1
    assert sa["P"][1, vowel] > sa["P"][3, vowel] and sa["P"][3, speaker] > sa["P"][1, speaker]
    assert sa["selectivity_P"] > sa["null_selectivity_P"] + 3 * sa["null_selectivity_P_std"]
