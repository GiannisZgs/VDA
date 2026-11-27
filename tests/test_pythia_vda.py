"""VDA on the latents of a pretrained language model (EleutherAI/pythia-160m).

The three set-ups of notebooks/vda_pythia.ipynb (see that notebook for the method, step by step):

1. sentences as components: original = a paragraph of 3 sentences on 3 different topics;
2. words as components: original = a phrase "the <adjective> <noun> <verb>";
3. IMDB: original = a sentence of a review; components = a noun, a verb and another word of it, in context
   (needs spaCy with en_core_web_sm, and IMDB from the Hub or a local folder in VDA_IMDB).

Each test (i) trains the MLP on the frozen Pythia latents with the VDA objective and checks that the
divergences reach the predictions of Proposition 2 (D_JS(r_i||r_j) = ln 2, D_JS(r_i||p) = j_3), and
(ii) checks what VDA identifies on held-out texts: the factor that differs between the components of
an input (topic; part of speech; word class) can be read directly from the slots of the embedding.

Each test prints its results (shown with ``pytest -s``) and saves a figure to tests/figures/ (training
curves, the distributions of one input, and the slot usage of each factor level); set VDA_FIGURES to
save them elsewhere. Skipped when ``transformers`` is not installed or the model cannot be loaded; the
model is taken from the Hugging Face Hub, or from a local path in the VDA_PYTHIA environment variable.
"""
import math
import os
import sys

import numpy as np
import pytest

pytest.importorskip("transformers")
pytest.importorskip("sklearn")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "examples")]

import pythia_vda as example  # noqa: E402
import vda  # noqa: E402
from demos import training, viz  # noqa: E402

LN2 = math.log(2)
FIGURES = os.environ.get("VDA_FIGURES", os.path.join(HERE, "figures"))


@pytest.fixture(scope="module")
def pythia():
    try:
        return example.load_pythia(example.DEFAULT_MODEL)
    except Exception as err:  # offline, or the model is not cached
        pytest.skip(f"cannot load {example.DEFAULT_MODEL}: {err}")


def run_design(pythia, design, factor):
    tr, te = example.make_design(*pythia, design)
    run = training.train(tr.x, tr.xc, beta=0.1, steps=1000)
    h_tr, h_te = example.embed(run, tr), example.embed(run, te)
    jp, jn = training.per_input_divergences(h_tr)
    L = len(tr.texts.levels[factor])
    usage = example.slot_usage(h_tr, tr.texts.factors[factor], L)
    acc_comp, acc_orig = example.slot_readout(h_te, te.texts.factors[factor], example.slot_owner(usage), L)
    print(f"\n{design}: D(component, original) {np.median(jp):.4f} (predicted {vda.j_C(3):.4f}), "
          f"D(component, component) {np.median(jn):.4f} (predicted {LN2:.4f}), at optimum {training.at_optimum(h_tr):.0%}")
    y_te = te.texts.factors[factor]
    trivial = all((y_te == v).any(0).all() for v in range(L))       # every original contains every level
    print(f"  {factor} read from the slots of held-out components: {acc_comp:.2f}"
          + ("" if trivial else f"; which ones each held-out original contains: {acc_orig:.2f}"))
    if FIGURES:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(FIGURES, exist_ok=True)
        fig = plt.figure(figsize=(13, 5.2))
        ax = fig.add_subplot(2, 3, (1, 2)); viz.curves(ax, run.history, 3); ax.set_title("1. training curves vs predictions")
        ax = fig.add_subplot(2, 3, 3)
        viz.distributions(ax, viz.softmax(h_tr[0, 0]), viz.softmax(h_tr[1:, 0]), 3)
        ax.set_title("2. one training input: components (colours), original (black)")
        ax = fig.add_subplot(2, 1, 2)
        ax.imshow(usage, aspect="auto", cmap="Greys")
        ax.set(yticks=range(L), yticklabels=tr.texts.levels[factor], xticks=range(16), xlabel="slot",
               title=f"3. average distribution of the training components of each {factor}: each level owns its slots "
                     f"(held-out read-out from the slots: {acc_comp:.2f})")
        fig.suptitle(f"Pythia-160m latents, {design} as components", x=0.01, ha="left")
        plt.tight_layout()
        path = os.path.join(FIGURES, f"pythia_{design}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print("  figure:", path)
    return jp, jn, h_tr, acc_comp, acc_orig


def test_sentences_as_components(pythia):
    jp, jn, h, acc_comp, acc_orig = run_design(pythia, "sentences", "topic")
    assert abs(np.median(jp) - vda.j_C(3)) < 1e-3 and abs(np.median(jn) - LN2) < 1e-3
    assert training.at_optimum(h) > 0.9
    assert acc_comp > 0.9 and acc_orig > 0.9          # topics of held-out sentences and paragraphs


def test_words_as_components(pythia):
    jp, jn, h, acc_comp, _ = run_design(pythia, "words", "part of speech")
    assert abs(np.median(jp) - vda.j_C(3)) < 1e-3 and abs(np.median(jn) - LN2) < 1e-3
    assert acc_comp > 0.7                              # part of speech of held-out words (chance 1/3)


def test_imdb_words_in_context(pythia):
    pytest.importorskip("spacy")
    try:
        result = run_design(pythia, "imdb", "part of speech")
    except (OSError, ImportError, ValueError) as err:   # IMDB or the spaCy model not available
        pytest.skip(f"IMDB set-up not available: {err}")
    jp, jn, h, acc_comp, _ = result
    assert abs(np.median(jp) - vda.j_C(3)) < 1e-3 and abs(np.median(jn) - LN2) < 1e-3
    assert acc_comp > 0.7                              # word class of words from held-out reviews (chance 1/3)
