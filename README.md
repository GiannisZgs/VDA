# VDA: variational decomposition autoencoding

A standalone, network-agnostic implementation of the **variational decomposition autoencoding (VDA)
objective**. Given an input and a decomposition of it into C components, VDA trains an encoder so that
the embeddings of the components are separated from each other while, together, they still account for
the embedding of the original input. Any PyTorch encoder that maps an input to one embedding (or to one
embedding per frame) can be trained with it; the repository does not contain the DecVAE architecture.

The objective was introduced, with the DecVAE models that use it, in Ziogas et al., *Variational
decomposition autoencoding improves disentanglement of latent representations*
([arXiv:2601.06844](https://arxiv.org/abs/2601.06844)); see [Citation](#citation). The code of the
paper (DecVAE architectures, datasets, experiments and figures) is at
[GiannisZgs/DecVAE](https://github.com/GiannisZgs/DecVAE); this repository holds the objective alone, to simplify its
usage in other models.

## The objective

The same encoder embeds the original x and its components x^(1), ..., x^(C). With p = softmax(h) and
r_i = softmax(h_i) taken over the d embedding dimensions,

    L_VDA = L_recon + L_ortho + β L_prior

* L_recon = sum_i -log(1 - D_JS(r_i || p)), averaged over the batch, keeps every component close to
  the original;
* L_ortho = sum_{i<j} -log D_JS(r_i || r_j) pushes the components apart;
* L_prior is the KL divergence of optional Gaussian heads on the component embeddings to N(0, I).

D_JS is the Jensen-Shannon divergence. At the optimum (Proposition 2 of the paper) the components put
their mass on disjoint sets of dimensions: D_JS(r_i || r_j) = ln 2 for every pair, and
D_JS(r_i || p) = j_C (`vda.j_C(C)`: 0.216, 0.318, 0.380 for C = 2, 3, 4). These two values are a direct
check that a training has converged. The embedding size d must therefore be at least C.

## Installation

```bash
git clone https://github.com/GiannisZgs/VDA.git && cd VDA
pip install -e .                    # the package (PyTorch, NumPy)
pip install -e ".[demo,test,llm]"   # notebooks, tests and the language-model example
```

## Usage

```python
import vda

model = vda.VDA(encoder, n_components=C)           # encoder: (N, ...) -> (N, d)
x_components = vda.fourier_bands(x, C)             # (C, N, ...), components that sum to x
out = model(x, x_components)
out.loss.backward()

out.js_neg, out.js_pos                             # compare with ln 2 and vda.j_C(C)
features = model.representation(x, x_components)   # [h_X; h_1; ...; h_C], (N, (C + 1) d)
```

* **Decomposition.** Done outside the model, so any method can be used (filter banks, wavelets, EMD,
  EWT, a learned one), as long as it returns a `(C, N, ...)` tensor of components with the shape of x
  that (approximately) sum to it. `vda.fourier_bands` and `vda.project` give exact orthogonal splits.
* **Representation.** `representation` returns the aggregated representation of the original and its
  components, on which the paper measures disentanglement and read-out performance. `out.h` and
  `out.h_components` hold the parts.
* **Gaussian heads.** `vda.VDA(..., embed_dim=d, latent_dim=k, beta=0.1)` adds one head d -> k per
  component and the prior term (`original_head=True` adds one for the original). `representation` then
  returns the head means. These heads receive gradient from the prior term only, so for β > 0 their
  means approach N(0, I).
* **Frame level.** If the encoder returns `(N, T, d)`, frame t of each component is compared with frame
  t of the original; pass `mask=(B, T)` for sequences of different lengths and `n_frames` to sample
  frames. `frame_reduction="sum"` follows Eq. 7 of the paper (divergences summed over frames and
  clipped at 1); `"mean"` averages over frames and keeps the optimum above for every frame.
* **Loss only.** Inside a larger model, `vda.vda_loss(h, h_components, mu=None, logvar=None, beta=0.0)`
  takes embeddings directly: `h (B, [T,] d)`, `h_components (C, B, [T,] d)`, heads `(C, B, [T,] k)`.

The other arguments of `vda.VDA` (`prior_scale`, `w_pos`, `w_neg`, `clip`) are documented in
`vda/model.py` and `vda/loss.py`.

## Repository

| Path | Content |
| --- | --- |
| `vda/` | the package: `VDA` wrapper, loss, Gaussian heads, frame sampling, divergences, decompositions |
| `examples/quickstart.py` | a complete training on toy signals, checked against the optimum (seconds on a CPU) |
| `examples/pythia_vda.py` | VDA on the latents of a frozen language model (Pythia-160m) |
| `notebooks/vda_demo.ipynb` | the method step by step on small versions of the paper's SimVowels and SimCoupled datasets: convergence to Proposition 2, the aggregated representation and subspace analysis, the effect of β, a failed training, the frame-level loss |
| `notebooks/vda_pythia.ipynb` | what VDA identifies in a language model's latents, with sentences, words and IMDB reviews as components |
| `media/` | training videos of the notebooks (`python -m demos.make_videos [--pythia]`) |
| `demos/` | helpers of the notebooks (simulated datasets, training with snapshots, figures) |
| `tests/` | `pytest tests/` |

## License

Apache License 2.0 (`LICENSE`), the same license as [DecVAE](https://github.com/GiannisZgs/DecVAE).

## Citation

If you use VDA or this code, please cite the paper:

> I. N. Ziogas, A. Al Shehhi, A. H. Khandoker and L. J. Hadjileontiadis, "Variational decomposition
> autoencoding improves disentanglement of latent representations," arXiv:2601.06844 [cs.LG], 2026.
> doi:10.48550/arXiv.2601.06844

```bibtex
@article{ziogas2026vda,
  title         = {Variational decomposition autoencoding improves disentanglement of latent representations},
  author        = {Ziogas, Ioannis N. and Al Shehhi, Aamna and Khandoker, Ahsan H. and Hadjileontiadis, Leontios J.},
  journal       = {arXiv preprint arXiv:2601.06844},
  year          = {2026},
  eprint        = {2601.06844},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2601.06844},
  url           = {https://arxiv.org/abs/2601.06844}
}
```

The same reference is in `CITATION.cff`, which GitHub shows as "Cite this repository". For the DecVAE
models and the experiments of the paper, see [GiannisZgs/DecVAE](https://github.com/GiannisZgs/DecVAE).
