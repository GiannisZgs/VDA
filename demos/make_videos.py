"""Render the training videos of the demo notebook into media/ (about 1.5 minutes per video on a CPU).

Run from the repository root:  python -m demos.make_videos            (SimVowels and SimCoupled)
                              python -m demos.make_videos --pythia   (the three Pythia set-ups; needs transformers, spaCy)
"""
import os

import numpy as np

from demos import simdata, training, viz

MEDIA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media")
STEPS = 1000

# (dataset, colouring factor, file name, training settings, title)
VIDEOS = [
    ("vowels", "vowel", "simvowels_beta0.1.mp4", dict(beta=0.1), "SimVowels, beta = 0.1 (the paper's value)"),
    ("vowels", "vowel", "simvowels_beta100.mp4", dict(beta=100.0), "SimVowels, beta = 100 (very strong prior)"),
    ("vowels", "vowel", "simvowels_collapse_lr0.03.mp4", dict(beta=0.0, lr=3e-2),
     "SimVowels, learning rate 0.03 (10x the default): training gets stuck before the equilibrium"),
    ("coupled", "lag", "simcoupled_beta0.1.mp4", dict(beta=0.1), "SimCoupled, beta = 0.1"),
]


def main(n_viz=150):
    os.makedirs(MEDIA, exist_ok=True)
    datasets = {"vowels": simdata.sim_vowels(10), "coupled": simdata.sim_coupled(10)}
    feats = {k: simdata.features(d) for k, d in datasets.items()}
    for key, factor, name, kw, title in VIDEOS:
        data, (x, xc, _) = datasets[key], feats[key]
        idx = np.random.default_rng(0).choice(len(x), n_viz, replace=False)
        run = training.train(x, xc, steps=STEPS, viz_idx=idx, n_snapshots=30, **kw)
        path = os.path.join(MEDIA, name)
        viz.make_video(run, data.factors[factor][idx], data.factor_levels[factor], factor, path, title)
        print("wrote", path, flush=True)


def pythia(n_viz=150, designs=("sentences", "words", "imdb")):
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(MEDIA), "examples"))
    import pythia_vda as ex
    tok, model = ex.load_pythia(ex.DEFAULT_MODEL)
    for design in ("sentences", "words", "imdb"):
        if design not in designs:
            continue
        tr, _ = ex.make_design(tok, model, design)
        run = training.train(tr.x, tr.xc, beta=0.1, steps=STEPS, viz_idx=np.arange(n_viz), n_snapshots=30)
        labels, names, fname = ex.input_factor(tr, design)
        path = os.path.join(MEDIA, f"pythia_{design}.mp4")
        cf = {"sentences": "topic", "words": "category", "imdb": "part of speech"}[design]
        comp = (tr.texts.factors[cf][:, :n_viz], tr.texts.levels[cf], f"its {cf}")
        title = {"sentences": "Pythia-160m latents, sentences as the components of a paragraph",
                 "words": "Pythia-160m latents, words as the components of a phrase",
                 "imdb": "Pythia-160m latents, IMDB sentences: a noun, a verb and another word as components"}[design]
        viz.make_video(run, labels[:n_viz], names, fname, path, title, component_labels=comp)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    import sys
    pythia() if "--pythia" in sys.argv else main()
