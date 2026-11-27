"""VDA on the latents of a pretrained language model (EleutherAI/pythia-160m).

The language model is frozen. Each text is represented by the mean, over its tokens, of the model's
last hidden state (768 numbers). A small MLP (the same encoder as in the SimVowels demo) is trained on
these latents with the VDA objective, in two set-ups with known generative factors:

* ``sentences``: the original is a paragraph of three sentences on three different topics; the
  components are its sentences, each passed through the model on its own. Factors of a sentence:
  its topic (weather, sports, food, music, travel) and its sentiment (positive, negative).
* ``words``: the original is a phrase "the <adjective> <noun> <verb>"; the components are its three
  words, each passed through the model on its own. Factors of a word: its part of speech and its
  meaning category (colour or size; animal, vehicle or food; motion or sound).

Training uses part of the sentences (or words); the identifiability tests use paragraphs (or phrases)
built from sentences (or words) never seen in training.

Run:  python examples/pythia_vda.py [--model PATH_OR_NAME] [--design sentences|words|both]
Videos: python -m demos.make_videos --pythia
Needs: transformers, scikit-learn, matplotlib, and the model (from the Hugging Face Hub, or a local
path given with --model or the VDA_PYTHIA environment variable).
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import vda  # noqa: E402
from demos import training  # noqa: E402

DEFAULT_MODEL = os.environ.get("VDA_PYTHIA", "EleutherAI/pythia-160m")

# ------------------------------------------------------------------ texts with known factors
TOPICS = {
    "weather": ["The weather", "The rain", "The storm", "The sunshine", "The wind", "The snow"],
    "sports": ["The match", "The final game", "The tennis tournament", "The football season", "The marathon", "The race"],
    "food": ["The dinner", "The pasta", "The soup", "The bread", "The new restaurant", "The dessert"],
    "music": ["The concert", "The new album", "The orchestra", "The jazz band", "The song", "The festival"],
    "travel": ["The flight", "The train journey", "The hotel", "The road trip", "The holiday", "The cruise"],
}
SENTIMENT = {
    "positive": ["was wonderful today.", "made everyone happy.", "felt great this week.", "was a real pleasure.",
                 "exceeded all expectations."],
    "negative": ["was terrible today.", "made everyone upset.", "felt awful this week.", "was a real disappointment.",
                 "fell far below expectations."],
}
WORDS = {   # part of speech -> meaning category -> words (24 per category)
    "adjective": {
        "colour": ["red", "blue", "green", "yellow", "black", "white", "purple", "brown", "orange", "pink", "grey",
                   "silver", "golden", "violet", "crimson", "beige", "maroon", "teal", "navy", "amber", "scarlet",
                   "ivory", "turquoise", "olive"],
        "size": ["big", "small", "tiny", "huge", "tall", "short", "large", "little", "giant", "massive", "enormous",
                 "miniature", "petite", "vast", "immense", "slim", "wide", "narrow", "thick", "thin", "long", "broad",
                 "compact", "colossal"]},
    "noun": {
        "animal": ["dog", "cat", "horse", "bird", "rabbit", "tiger", "mouse", "goat", "lion", "wolf", "bear", "fox",
                   "sheep", "cow", "pig", "duck", "eagle", "snake", "frog", "monkey", "deer", "owl", "whale", "shark"],
        "vehicle": ["car", "bus", "truck", "bike", "train", "boat", "plane", "van", "ship", "taxi", "tram", "scooter",
                    "tractor", "jeep", "yacht", "canoe", "helicopter", "motorcycle", "ferry", "wagon", "sled", "rocket",
                    "subway", "ambulance"],
        "food": ["apple", "bread", "cake", "soup", "cheese", "pizza", "egg", "pie", "rice", "pasta", "banana", "cookie",
                 "salad", "butter", "honey", "grape", "carrot", "potato", "sandwich", "burger", "steak", "yogurt",
                 "lemon", "tomato"]},
    "verb": {
        "motion": ["runs", "jumps", "walks", "swims", "flies", "rolls", "climbs", "falls", "crawls", "slides", "dances",
                   "hops", "races", "drifts", "glides", "spins", "skips", "wanders", "dashes", "marches", "rushes",
                   "sprints", "floats", "leaps"],
        "sound": ["barks", "sings", "rings", "buzzes", "roars", "whistles", "hums", "beeps", "howls", "chirps",
                  "growls", "squeaks", "meows", "honks", "hisses", "clangs", "rattles", "purrs", "screams", "moans",
                  "croaks", "chimes", "crackles", "whispers"]},
}
POS_CLASSES = ["noun", "verb", "other"]   # as in the pilot script: NOUN/PROPN, VERB/AUX, everything else


@dataclass
class TextSet:
    """Originals and their C components as texts, with the factors of every component."""
    originals: list           # N texts
    components: list          # C lists of N texts
    factors: dict             # factor -> (C, N) integer labels of the components
    levels: dict              # factor -> level names


def topic_paragraphs(n, sentences, rng) -> TextSet:
    """Paragraphs of 3 sentences on 3 different topics, drawn from ``sentences`` [(text, topic, sentiment)]."""
    by_topic = {t: [s for s in sentences if s[1] == t] for t in range(len(TOPICS))}
    comps, topic, sent = [[], [], []], np.zeros((3, n), int), np.zeros((3, n), int)
    for k in range(n):
        for i, t in enumerate(rng.choice(len(TOPICS), 3, replace=False)):
            s = by_topic[t][rng.integers(len(by_topic[t]))]
            comps[i].append(s[0]); topic[i, k] = s[1]; sent[i, k] = s[2]
    return TextSet([" ".join(c[k] for c in comps) for k in range(n)], comps,
                   {"topic": topic, "sentiment": sent}, {"topic": list(TOPICS), "sentiment": list(SENTIMENT)})


def sentence_split(rng, train_share=0.6):
    """All template sentences, split into training and held-out sentences (within every topic)."""
    train, test = [], []
    for t, subjects in enumerate(TOPICS.values()):
        sents = [(f"{subj} {pred}", t, s) for subj in subjects for s, preds in enumerate(SENTIMENT.values()) for pred in preds]
        order = rng.permutation(len(sents))
        cut = int(train_share * len(sents))
        train += [sents[i] for i in order[:cut]]
        test += [sents[i] for i in order[cut:]]
    return train, test


def word_phrases(n, words, rng) -> TextSet:
    """Phrases 'the <adjective> <noun> <verb>' drawn from ``words`` {pos: [(word, category)]}."""
    cats = [c for pos in WORDS.values() for c in pos]
    comps, cat = [[], [], []], np.zeros((3, n), int)
    for k in range(n):
        for i, pos in enumerate(WORDS):
            w, c = words[pos][rng.integers(len(words[pos]))]
            comps[i].append(w); cat[i, k] = cats.index(c)
    pos_lab = np.repeat(np.arange(3)[:, None], n, 1)
    return TextSet([f"the {a} {b} {c}" for a, b, c in zip(*comps)], comps,
                   {"category": cat, "part of speech": pos_lab}, {"category": cats, "part of speech": list(WORDS)})


def word_split(rng, train_share=2 / 3):
    train, test = {}, {}
    for pos, groups in WORDS.items():
        train[pos], test[pos] = [], []
        for c, ws in groups.items():
            order = rng.permutation(len(ws))
            cut = int(train_share * len(ws))
            train[pos] += [(ws[i], c) for i in order[:cut]]
            test[pos] += [(ws[i], c) for i in order[cut:]]
    return train, test


# ------------------------------------------------------------------ IMDB
IMDB_PATH = os.environ.get("VDA_IMDB")     # folder with the IMDB parquet files; default: the Hugging Face Hub


def load_imdb(split):
    """IMDB reviews (text, label) of one split, from VDA_IMDB or with the datasets library."""
    if IMDB_PATH:
        import glob
        import pandas as pd
        f = glob.glob(os.path.join(IMDB_PATH, f"{split}-*.parquet"))[0]
        d = pd.read_parquet(f)
        return list(d["text"]), list(d["label"])
    from datasets import load_dataset
    d = load_dataset("stanfordnlp/imdb", split=split)
    return list(d["text"]), list(d["label"])


def _pos_class(pos):
    return 0 if pos in ("NOUN", "PROPN") else 1 if pos in ("VERB", "AUX") else 2


def imdb_sentences(split, n, seed, per_review=2, min_tokens=8, max_tokens=30) -> TextSet:
    """Sentences of IMDB reviews, each with three of its words as components: one noun, one verb and
    one other word (classes as in the pilot script, tagged with spaCy), in random order.

    Components are encoded in context: a word's latent is Pythia's last hidden state averaged over the
    word's tokens, taken from the forward pass over its sentence (see prepare_in_context). Factors of a
    component: its part-of-speech class (noun, verb, other) and the sentiment of its review.
    """
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    nlp.add_pipe("sentencizer")
    texts, labels = load_imdb(split)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(texts))
    sents, comps, spans, pos, sent = [], [[], [], []], [[], [], []], np.zeros((3, n), int), np.zeros((3, n), int)
    k = 0
    for r in order:
        if k >= n:
            break
        doc = nlp(texts[r].replace("<br />", " "))
        cands = [s for s in doc.sents if min_tokens <= len(s) <= max_tokens]
        for s in rng.permutation(len(cands))[:per_review]:
            sp = cands[s]
            words = [[t for t in sp if t.is_alpha and _pos_class(t.pos_) == c] for c in range(3)]
            if k >= n or not all(words):
                continue
            chosen = [w[rng.integers(len(w))] for w in words]
            for i, c in enumerate(rng.permutation(3)):           # random order: position says nothing
                t = chosen[c]
                comps[i].append(t.text)
                spans[i].append((t.idx - sp.start_char, t.idx - sp.start_char + len(t.text)))
                pos[i, k] = c
                sent[i, k] = int(labels[r])
            sents.append(sp.text)
            k += 1
    ts = TextSet(sents, comps, {"part of speech": pos[:, :k], "review sentiment": sent[:, :k]},
                 {"part of speech": POS_CLASSES, "review sentiment": ["negative", "positive"]})
    ts.spans = spans
    return ts


@torch.no_grad()
def in_context_latents(tok, model, texts, spans, batch=32):
    """Mean last hidden state over each text's tokens, and over the tokens of given character spans."""
    orig, parts = [], [[] for _ in spans]
    for k in range(0, len(texts), batch):
        enc = tok(texts[k:k + batch], return_tensors="pt", padding=True, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        hs = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        orig.append((hs * m).sum(1) / m.sum(1))
        for i, sp in enumerate(spans):
            for b in range(hs.shape[0]):
                a, e = sp[k + b]
                o = offs[b]
                sel = (o[:, 1] > a) & (o[:, 0] < e) & enc["attention_mask"][b].bool()
                parts[i].append(hs[b, sel].mean(0))
    return torch.cat(orig), torch.stack([torch.stack(p) for p in parts])


def prepare_in_context(tok, model, sets: list) -> list:
    raw = [in_context_latents(tok, model, s.originals, s.spans) for s in sets]
    allf = torch.cat([raw[0][0], raw[0][1].reshape(-1, raw[0][0].shape[-1])])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    return [Prepared((x - mu) / sd, (xc - mu) / sd, s) for (x, xc), s in zip(raw, sets)]


# ------------------------------------------------------------------ language model latents
def load_pythia(name_or_path: str = DEFAULT_MODEL):
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(name_or_path, dtype=torch.float32).eval()
    return tok, model


@torch.no_grad()
def pythia_latents(tok, model, texts, batch=64):
    """Mean over tokens of the last hidden state: (N, 768)."""
    out = []
    for k in range(0, len(texts), batch):
        enc = tok(texts[k:k + batch], return_tensors="pt", padding=True)
        hs = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append((hs * m).sum(1) / m.sum(1))
    return torch.cat(out)


@dataclass
class Prepared:
    x: torch.Tensor           # (N, 768) standardized latents of the originals
    xc: torch.Tensor          # (C, N, 768) of the components
    texts: TextSet


def prepare(tok, model, sets: list) -> list:
    """Latents of several TextSets, standardized with statistics of the first (the training set)."""
    raw = []
    for s in sets:
        x = pythia_latents(tok, model, s.originals)
        xc = torch.stack([pythia_latents(tok, model, c) for c in s.components])
        raw.append((x, xc))
    allf = torch.cat([raw[0][0], raw[0][1].reshape(-1, raw[0][0].shape[-1])])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    return [Prepared((x - mu) / sd, (xc - mu) / sd, s) for (x, xc), s in zip(raw, sets)]


def make_design(tok, model, design: str, seed: int = 0, n_train: int = None, n_test: int = None):
    """Training and held-out sets of one design ('sentences' or 'words')."""
    rng = np.random.default_rng(seed)
    if design == "sentences":
        tr, te = sentence_split(rng)
        sets = [topic_paragraphs(n_train or 300, tr, rng), topic_paragraphs(n_test or 200, te, rng)]
    elif design == "words":
        tr, te = word_split(rng)
        sets = [word_phrases(n_train or 600, tr, rng), word_phrases(n_test or 300, te, rng)]
    elif design == "imdb":
        sets = [imdb_sentences("train", n_train or 600, seed), imdb_sentences("test", n_test or 300, seed + 1)]
        return prepare_in_context(tok, model, sets)
    else:
        raise ValueError(design)
    return prepare(tok, model, sets)


# ------------------------------------------------------------------ analysis
@torch.no_grad()
def embed(run, prep):
    """VDA embeddings (C + 1, N, 16) of a prepared set with a trained run."""
    h, hc = run.model.embed(prep.x, prep.xc)
    return torch.cat([h[None], hc]).numpy()


def raw_aggregate(prep):
    """Pythia's latents of the original and the components, concatenated: (N, (C + 1) 768)."""
    return torch.cat([prep.x] + list(prep.xc), -1).numpy()


def factor_readout(Z_tr, Z_te, y_tr, y_te, per_component=None):
    """Chance-normalised balanced accuracy of reading the factor of each component (y: (C, N)).

    per_component=None: one probe per component position on the same latent Z (e.g. the aggregate);
    per_component=(Zc_tr, Zc_te) lists: component i is read from its own latent Zc[i].
    Returns the mean over components.
    """
    from demos import analysis
    C = y_tr.shape[0]
    scores = []
    for i in range(C):
        a, b = (Z_tr, Z_te) if per_component is None else (per_component[0][i], per_component[1][i])
        Z = np.concatenate([a, b]); y = np.concatenate([y_tr[i], y_te[i]])
        tr = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
        L = len(np.unique(y))
        if len(np.unique(y_tr[i])) < 2:
            continue
        scores.append(analysis.probe_score(Z, y, tr, ~tr, n_classes=L))
    return float(np.mean(scores)) if scores else float("nan")


def _pooled(Zc_tr, Zc_te, y_tr, y_te):
    """One probe for all components pooled (component latents Zc: (C, N, D), labels y: (C, N))."""
    from demos import analysis
    a, b = Zc_tr.reshape(-1, Zc_tr.shape[-1]), Zc_te.reshape(-1, Zc_te.shape[-1])
    Z, y = np.concatenate([a, b]), np.concatenate([y_tr.ravel(), y_te.ravel()])
    tr = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
    return analysis.probe_score(Z, y, tr, ~tr, n_classes=len(np.unique(y)))


def readout_rows(tr, te, run):
    """Read-out scores (chance-normalised balanced accuracy, 0 = chance or below, 1 = perfect) of every component
    factor on held-out texts.

    From an aggregated representation: one probe per component position reads that component's factor
    (skipped when the factor is fixed by the position, e.g. the part of speech of the template phrases).
    From a component alone: one probe per position on that component's own latent, or one probe for all
    components pooled when the factor is fixed by the position. From the slots: no classifier, the
    choice restricted to the levels that occur at the position. Per position, a factor whose levels
    differ between positions (the meaning category of an adjective, a noun or a verb) is scored only on
    what the position leaves open, not on the position itself.
    """
    from demos import analysis
    h_tr, h_te = embed(run, tr), embed(run, te)
    H_tr, H_te = np.concatenate(list(h_tr), -1), np.concatenate(list(h_te), -1)
    r_tr, r_te = raw(tr), raw(te)
    rows = {}
    for f, y in tr.texts.factors.items():
        yt = te.texts.factors[f]
        L = len(tr.texts.levels[f])
        fixed = all(len(np.unique(np.concatenate([y[i], yt[i]]))) == 1 for i in range(y.shape[0]))
        nan = float("nan")
        owner = slot_owner(slot_usage(h_tr, y, L))
        mass = slot_mass(_softmax(h_te[1:]), owner, L)                                   # (C, N, L)

        def alone(z_tr, z_te):
            return _pooled(z_tr, z_te, y, yt) if fixed else factor_readout(None, None, y, yt, (z_tr, z_te))

        def slots():
            if fixed:
                return analysis.cn_bacc(yt.ravel(), mass.argmax(-1).ravel(), len(np.unique(np.concatenate([y.ravel(), yt.ravel()]))))
            scores = []
            for i in range(y.shape[0]):
                lv = np.unique(y[i])
                if len(lv) > 1:
                    scores.append(analysis.cn_bacc(yt[i], lv[mass[i][:, lv].argmax(-1)], len(lv)))
            return float(np.mean(scores))

        rows[f] = {
            "Pythia, aggregate [x_X; x_1; x_2; x_3]": nan if fixed else factor_readout(raw_aggregate(tr), raw_aggregate(te), y, yt),
            "VDA, aggregate [h_X; h_1; h_2; h_3]": nan if fixed else factor_readout(H_tr, H_te, y, yt),
            "Pythia, each component alone x_i": alone(r_tr[1:], r_te[1:]),
            "VDA, each component alone h_i": alone(h_tr[1:], h_te[1:]),
            "VDA, slots of h_i (no classifier)": slots(),
        }
    return rows


def input_factor(prep, design):
    """A factor of the whole input, to colour the aggregated representation:
    sentences: which three topics the paragraph contains (10 combinations); words: the category of the
    noun; imdb: the sentiment of the review."""
    f = prep.texts.factors
    if design == "sentences":
        combos = list(itertools.combinations(range(len(TOPICS)), 3))
        names = ["+".join(list(TOPICS)[t] for t in c) for c in combos]
        labels = np.array([combos.index(tuple(sorted(f["topic"][:, k]))) for k in range(f["topic"].shape[1])])
        return labels, names, "topics of the paragraph"
    if design == "words":
        return f["category"][1], prep.texts.levels["category"], "category of the noun"
    return f["review sentiment"][0], prep.texts.levels["review sentiment"], "sentiment of the review"


def raw(prep):
    """Pythia latents (C + 1, N, 768) of a prepared set, for the 'before VDA' comparisons."""
    return torch.cat([prep.x[None], prep.xc]).numpy()


def component_probe(z_tr, y_tr, z_te, y_te):
    """Read a component factor from component latents: all components pooled, held-out texts."""
    return training.probe_accuracy(z_tr.reshape(-1, z_tr.shape[-1]), y_tr.ravel(), z_te.reshape(-1, z_te.shape[-1]), y_te.ravel())


def original_probe(z_tr, y_tr, z_te, y_te, n_levels):
    """Read, from the original's latent alone, which levels of a factor its components contain
    (one yes/no read-out per level); returns the mean accuracy over levels."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(z_tr)
    accs = []
    for v in range(n_levels):
        a, b = (y_tr == v).any(0).astype(int), (y_te == v).any(0).astype(int)
        if a.min() == a.max():
            continue
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(z_tr), a)
        accs.append(clf.score(sc.transform(z_te), b))
    return float(np.mean(accs)) if accs else None


def _softmax(a):
    a = a - a.max(-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(-1, keepdims=True)


def slot_usage(h, labels, n_levels):
    """Average distribution r over the 16 slots for each level of a factor: (n_levels, 16).
    ``labels`` are the component labels (C, N); ``h`` the VDA embeddings (C + 1, N, 16)."""
    r, labels = _softmax(h[1:]).reshape(-1, h.shape[-1]), labels.ravel()
    return np.stack([r[labels == v].mean(0) for v in range(n_levels)])


def slot_owner(usage):
    """The level that uses each slot most: (16,)."""
    return usage.argmax(0)


def slot_mass(probs, owner, n_levels):
    """Probability mass that distributions (..., 16) put on the slots of each level: (..., n_levels)."""
    return np.stack([probs[..., owner == v].sum(-1) for v in range(n_levels)], -1)


def slot_readout(h, labels, owner, n_levels):
    """Read factors directly from the slots, with no trained classifier.

    component: its level is the one whose slots hold most of its mass; returns the accuracy.
    original: the C levels whose slots hold most of p's mass are taken as the levels of its C
    components; returns the share of those that are correct.
    """
    C = h.shape[0] - 1
    comp = slot_mass(_softmax(h[1:]), owner, n_levels).argmax(-1)
    acc_comp = float((comp == labels).mean())
    top = np.argsort(-slot_mass(_softmax(h[0]), owner, n_levels), -1)[:, :C]          # (N, C)
    acc_orig = float(np.mean([len(set(top[k]) & set(labels[:, k])) / C for k in range(h.shape[1])]))
    return acc_comp, acc_orig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--design", choices=["sentences", "words", "imdb", "all"], default="all")
    args = ap.parse_args()
    tok, model = load_pythia(args.model)
    designs = ["sentences", "words", "imdb"] if args.design == "all" else [args.design]
    for design in designs:
        tr, te = make_design(tok, model, design)
        run = training.train(tr.x, tr.xc, beta=0.1, steps=1000, viz_idx=np.arange(150), n_snapshots=30)
        h = embed(run, tr)
        jp, jn = training.per_input_divergences(h)
        print(f"\n{design}: {len(tr.x)} training texts, {len(te.x)} held-out texts")
        print(f"  D(component, original) {np.median(jp):.4f} (predicted {vda.j_C(3):.4f}), "
              f"D(component, component) {np.median(jn):.4f} (predicted {np.log(2):.4f}), "
              f"at optimum {training.at_optimum(h):.0%}")
        ht, rt = embed(run, te), raw(te)
        rtr = raw(tr)
        for f, y in tr.texts.factors.items():
            yt, L = te.texts.factors[f], len(tr.texts.levels[f])
            owner = slot_owner(slot_usage(h, y, L))
            sc, so = slot_readout(ht, yt, owner, L)
            print(f"  {f}: from a component (held out): Pythia probe {component_probe(rtr[1:], y, rt[1:], yt):.2f}, "
                  f"VDA probe {component_probe(h[1:], y, ht[1:], yt):.2f}, VDA slots {sc:.2f}")
            po, vo = original_probe(rtr[0], y, rt[0], yt, L), original_probe(h[0], y, ht[0], yt, L)
            if po is not None:
                print(f"  {f}: from the original (held out): Pythia probe {po:.2f}, VDA probe {vo:.2f}, VDA slots {so:.2f}")

if __name__ == "__main__":
    main()
