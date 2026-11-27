"""Builds vda_pythia.ipynb (run from notebooks/: python build_pythia_notebook.py)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# VDA on a language model's latents: what does it identify?

The same VDA training as in `vda_demo.ipynb`, applied to the latent space of a pretrained language
model, **Pythia-160m**. The language model is frozen; each text (or word) is represented by Pythia's last
hidden state averaged over its tokens (768 numbers), and the same small MLP as in the SimVowels demo is
trained on these latents with the VDA objective ($\beta = 0.1$, 1000 steps).

To be able to say what the latent space learns, every component has **known factors**. Three set-ups:

1. **Sentences as components** (templates). The original is a paragraph of three sentences on three
   different topics; the components are its sentences, each passed through Pythia on its own. Factors: the
   **topic** (5) and the **sentiment** (2) of each sentence.
2. **Words as components** (templates). The original is a phrase "the *adjective noun verb*"; the
   components are its three words, each passed through Pythia on its own. Factors: the **part of speech**
   (3) and the **meaning category** (7: colour or size; animal, vehicle or food; motion or sound).
3. **Words in real text (IMDB).** The original is a sentence of a movie review; the components are three of
   its words, one noun, one verb and one other word, with the word classes of the pilot study
   (`08_pilot_spectra.py`: NOUN/PROPN, VERB/AUX, everything else; tagged with spaCy). Each word's latent is
   taken **in context**, from Pythia's pass over the whole sentence. Factors: the **part-of-speech class**
   and the **sentiment of the review**.

The labels are used only to evaluate and to colour the plots, never in training:

| Set-up | Original | Components | Labels of a component (levels) | Colour of the aggregate plots |
| --- | --- | --- | --- | --- |
| 1. Sentences | a paragraph of 3 sentences | its 3 sentences | **topic** (weather, sports, food, music, travel); **sentiment** (positive, negative) | the paragraph's three topics (10 combinations) |
| 2. Words | a phrase "the *adjective noun verb*" | its 3 words | **part of speech** (adjective, noun, verb); **meaning category**: colour or size (adjectives), animal, vehicle or food (nouns), motion or sound (verbs) | the category of the noun |
| 3. IMDB | a sentence of a movie review | a noun, a verb and another word of it | **part of speech** (noun, verb, other); **review sentiment** (negative, positive, the IMDB label of the whole review) | the sentiment of the review |

All tests use texts that were never seen in training: new sentences, new words, or reviews of the IMDB
test split. Runtime: about 5 minutes on a CPU.
""")

code(r"""
import math, os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import Video, display

ROOT = os.path.abspath('..')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'examples')]
import vda
import pythia_vda as ex
from demos import training, viz, schematic

torch.set_num_threads(max(1, os.cpu_count() or 1))
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.size': 9, 'axes.titlesize': 9})
LN2 = math.log(2)
MODEL = os.environ.get('VDA_PYTHIA', 'EleutherAI/pythia-160m')   # a local path also works
tok, model = ex.load_pythia(MODEL)
print('language model:', 'EleutherAI/pythia-160m', '| frozen | latent: mean over tokens of the last hidden state (768)')

def print_readouts(tr, te, run):
    # read-out scores on held-out texts: 0 = chance, 1 = perfect (chance-normalised balanced accuracy)
    rows = ex.readout_rows(tr, te, run)
    fs = list(rows)
    print(f"{'read-out score (held-out texts)':<44}" + ''.join(f'{f:>18}' for f in fs))
    for name in rows[fs[0]]:
        print(f"{name:<44}" + ''.join(f"{'n/a':>18}" if np.isnan(rows[f][name]) else f'{rows[f][name]:>18.2f}' for f in fs))

def aggregate_tsne(prep, run, design):
    # the aggregated representations of the held-out texts, coloured by a factor of the whole input
    labels, names, fname = ex.input_factor(prep, design)
    H = np.concatenate(list(ex.embed(run, prep)), -1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, (ax, A, title) in enumerate(zip(axes, (ex.raw_aggregate(prep), H),
                                         ('before VDA, Pythia: $[x_X; x_1; x_2; x_3]$', 'after VDA: $[h_X; h_1; h_2; h_3]$'))):
        viz.scatter2d_labels(ax, viz.TSNESequence(2)(viz.standardize(A)), labels, names, s=5)
        ax.set_title(title, fontsize=9)
    fig.suptitle(f'aggregated representation of the held-out texts, coloured by {fname}', x=0.01, ha='left')
    plt.tight_layout(); plt.show()

def show_video(name):
    path = os.path.join(ROOT, 'media', name)
    if os.path.exists(path):
        display(Video(path, embed=True, width=900))
    else:
        print(f'{name} not found: run  python -m demos.make_videos --pythia  from the repository root')
""")

code(r"""
schematic.pipeline_figure([
    dict(original='paragraph\n(3 sentences,\n3 topics)', decomposition='split into\nsentences',
         components='each sentence through\nPythia on its own', encoder='shared encoder $f$\n(MLP on the\nPythia latent)',
         title='1. Sentences as components'),
    dict(original='phrase\n"the red dog runs"', decomposition='split into\nwords',
         components='each word through\nPythia on its own', encoder='shared encoder $f$\n(MLP on the\nPythia latent)',
         title='2. Words as components')])
plt.show()
""")

# ------------------------------------------------------------------ design 1
md(r"""
## 1. Sentences as components

**Data.** Sentences are "*subject* *predicate*": the subject sets the **topic** (5 topics, 6 subjects
each) and the predicate sets the **sentiment** (positive or negative, 5 predicates each), so every
subject is combined with every predicate: 300 sentences in all, listed below. 60% of them (within each
topic) build the 300 training paragraphs, the other 40% the 200 test paragraphs. A paragraph takes three
sentences on three **different** topics, so there are 10 possible topic combinations; the sentiments of
its sentences are drawn independently and may be all the same or mixed.
""")

code(r"""
for topic, subjects in ex.TOPICS.items():
    print(f'topic {topic:<8}: subjects ' + ', '.join(f'"{s}"' for s in subjects))
for sentiment, preds in ex.SENTIMENT.items():
    print(f'sentiment {sentiment:<8}: predicates ' + ', '.join(f'"{p}"' for p in preds))
print()
tr, te = ex.make_design(tok, model, 'sentences')
for k in range(3):
    print(f'paragraph {k + 1}:', tr.texts.originals[k])
    print('   topics:', [tr.texts.levels['topic'][tr.texts.factors['topic'][i, k]] for i in range(3)],
          ' sentiments:', [tr.texts.levels['sentiment'][tr.texts.factors['sentiment'][i, k]] for i in range(3)])
print('\nlatents:', tuple(tr.x.shape), 'paragraphs,', tuple(tr.xc.shape), 'sentences (training)')
""")

md(r"""
**Training** (1000 steps, a few seconds). As on SimVowels, the divergences converge to the values of
Proposition 2.
""")

code(r"""
run_s = training.train(tr.x, tr.xc, beta=0.1, steps=1000, log_every=250, viz_idx=np.arange(150), n_snapshots=30)
h_tr, h_te = ex.embed(run_s, tr), ex.embed(run_s, te)
jp, jn = training.per_input_divergences(h_tr)
print(f"\nD(sentence, paragraph) {np.median(jp):.4f} (predicted {vda.j_C(3):.4f});  "
      f"D(sentence, sentence) {np.median(jn):.4f} (predicted {LN2:.4f});  "
      f"paragraphs at the optimum: {training.at_optimum(h_tr):.0%}")
fig = plt.figure(figsize=(12, 3))
ax = fig.add_subplot(1, 3, (1, 2)); viz.curves(ax, run_s.history, 3); ax.set_title('training curves')
ax = fig.add_subplot(1, 3, 3); viz.distributions(ax, viz.softmax(h_tr[0, 0]), viz.softmax(h_tr[1:, 0]), 3)
ax.set_title('paragraph 1: sentences (colours), paragraph (black)')
plt.tight_layout(); plt.show()
""")

md(r"""
**The aggregated representation.** As in the paper, the representation of an input is the latents of the
original and of its components side by side. Below, for the 200 held-out paragraphs: Pythia's latents
$[x_X; x_1; x_2; x_3]$ (4 x 768 numbers) and, after VDA, the embeddings $[h_X; h_1; h_2; h_3]$ (4 x 16).
Colour: which three topics the paragraph contains, one of the 10 combinations (e.g. food+music+travel).
""")

code(r"""
aggregate_tsne(te, run_s, 'sentences')
print_readouts(tr, te, run_s)
""")

md(r"""
*Rows*: a linear classifier reads the factor of each sentence from the aggregated representation (one
classifier per sentence position), or from the sentence's own latent; the last row reads it from the
slots of the embedding with no classifier (see below). Scores: **0 = chance, 1 = perfect** (below chance
counts as 0).

* After VDA the aggregate keeps the **topic** completely, as does each sentence on its own, and loses the
  **sentiment**: the three sentences of a paragraph always differ in topic, so the objective separates them
  by topic, while sentiment does not tell them apart and fades.
* Pythia's own latents already contain both factors; what VDA changes is how the topic is laid out.
* In the paper, at full scale, the aggregated representation gives the best read-out of every factor.
  Here VDA is trained on 300 paragraphs with 16 dimensions per text, so a factor that is lost may also
  be lost because of the small scale.
""")

md(r"""
**Each sentence on its own.** t-SNE maps of the 120 distinct test sentences, before VDA (the
Pythia latents) and after (the VDA embeddings), coloured by topic and by sentiment.
""")

code(r"""
def tsne_before_after(prep, emb, factor, title, perplexity=30):
    # t-SNE of the distinct component texts of a set (each text once), before and after VDA
    names, labels = prep.texts.levels[factor], prep.texts.factors[factor]
    texts = [t for c in prep.texts.components for t in c]
    first = {}
    for k, t in enumerate(texts):
        first.setdefault(t, k)
    idx = np.array(list(first.values()))
    cols = viz.factor_colors(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, z, when in zip(axes, (ex.raw(prep), emb), ('before VDA (Pythia latent)', 'after VDA (embedding)')):
        Z = z[1:].reshape(-1, z.shape[-1])[idx]; L = labels.reshape(-1)[idx]
        Y = viz.TSNESequence(2, perplexity=perplexity)(Z)
        for v in range(len(names)):
            m = L == v
            ax.scatter(*Y[m].T, s=5, color=cols[v], label=names[v])
        ax.set(xticks=[], yticks=[], title=when)
    for ax in axes:
        ax.legend(fontsize=6, frameon=False, ncol=1, loc='best', markerscale=2)
    fig.suptitle(title, x=0.01, ha='left'); plt.tight_layout(); plt.show()

for f in ('topic', 'sentiment'):
    tsne_before_after(te, h_te, f, f'distinct test sentences coloured by {f}')
""")

md(r"""
After VDA the sentences group by **topic**, and the **sentiment** is no longer visible.

**Reading the slots.** At the optimum each sentence owns its slots and the paragraph is their average.
Below, the average distribution of the training sentences of each topic: each topic has taken its own
slots. So a sentence's topic, and the three topics of a paragraph, can be **read off the slots
directly**, with no trained classifier.
""")

code(r"""
L = len(tr.texts.levels['topic'])
usage = ex.slot_usage(h_tr, tr.texts.factors['topic'], L)
owner = ex.slot_owner(usage)
fig, ax = plt.subplots(figsize=(8, 2.2))
im = ax.imshow(usage, aspect='auto', cmap='Greys')
ax.set(yticks=range(L), yticklabels=tr.texts.levels['topic'], xticks=range(16), xlabel='slot (embedding dimension)',
       title='average distribution r of the training sentences of each topic')
plt.colorbar(im, ax=ax, fraction=0.02); plt.tight_layout(); plt.show()
""")

code(r"""
acc_c, acc_o = ex.slot_readout(h_te, te.texts.factors['topic'], owner, L)
print(f"read from the slots, no classifier (accuracy on held-out texts): topic of a sentence {acc_c:.2f}; "
      f"the three topics of a paragraph, from the paragraph alone {acc_o:.2f}")
""")

md(r"""
The paragraph's distribution is the average of its sentences', so its slots show which topics it is made
of: the three topics of a held-out paragraph can be read from the paragraph alone.
""")

md(r"""
**Video.** The training on the paragraphs. Top row: the head means of the sentences (3D t-SNE, with the
gray $\mathcal N(0, I)$ sphere), the embeddings of the paragraph (black) and of its sentences (3D t-SNE),
the aggregated representation coloured by the paragraph's three topics, and the divergence curves.
Bottom row: each sentence's embedding coloured by its **topic**, and the distributions of one paragraph.
""")

code(r"""
show_video('pythia_sentences.mp4')
""")

# ------------------------------------------------------------------ design 2
md(r"""
## 2. Words as components

**Data.** Every word has two labels: its **part of speech** (adjective, noun or verb) and its **meaning
category**, 7 in all: adjectives of **colour** or **size**, nouns of **animals**, **vehicles** or **food**,
verbs of **motion** or **sound**. There are 24 words per category (168 words). In every category 16 words
build the 600 training phrases and the other **8 words are held out**, so the 300 test phrases consist
only of words never seen in training (the held-out words are listed below). A phrase takes one
adjective, one noun and one verb, each drawn at random, so the categories of its three words are
independent; component 1 is always the adjective, but the shared encoder does not know which component
it is reading, so it can only tell the words apart by the words themselves.
""")

code(r"""
_, held_out = ex.word_split(np.random.default_rng(0))
for pos, groups in ex.WORDS.items():
    for cat in groups:
        test_words = [w for w, c in held_out[pos] if c == cat]
        print(f'{pos:<9} {cat:<8}: held out: ' + ', '.join(test_words))
print()
trw, tew = ex.make_design(tok, model, 'words')
print('training phrases:', trw.texts.originals[:4])
print('test phrases:    ', tew.texts.originals[:4])
run_w = training.train(trw.x, trw.xc, beta=0.1, steps=1000, log_every=250, viz_idx=np.arange(150), n_snapshots=30)
hw_tr, hw_te = ex.embed(run_w, trw), ex.embed(run_w, tew)
jp, jn = training.per_input_divergences(hw_tr)
print(f"\nD(word, phrase) {np.median(jp):.4f} (predicted {vda.j_C(3):.4f});  "
      f"D(word, word) {np.median(jn):.4f} (predicted {LN2:.4f});  phrases at the optimum: {training.at_optimum(hw_tr):.0%}")
""")

md(r"""
**The aggregated representation**, coloured by the category of the phrase's noun, and the read-outs. The
part of speech is fixed by the position in the phrase, so it is only read from single words. The meaning
category is read **within each position** (colour or size for the adjective; animal, vehicle or food for
the noun; motion or sound for the verb), so its score measures the meaning and not the part of speech.
""")

code(r"""
aggregate_tsne(tew, run_w, 'words')
print_readouts(trw, tew, run_w)
""")

md(r"""
**Each word on its own.**
""")

code(r"""
def slot_heatmap(prep, h, factor, title):
    L = len(prep.texts.levels[factor])
    usage = ex.slot_usage(h, prep.texts.factors[factor], L)
    fig, ax = plt.subplots(figsize=(8, 0.4 * L + 1))
    ax.imshow(usage, aspect='auto', cmap='Greys')
    ax.set(yticks=range(L), yticklabels=prep.texts.levels[factor], xticks=range(16), xlabel='slot (embedding dimension)',
           title=title)
    plt.tight_layout(); plt.show()

tsne_before_after(tew, hw_te, 'part of speech', 'the 56 held-out words, coloured by part of speech', perplexity=15)
tsne_before_after(tew, hw_te, 'category', 'the 56 held-out words, coloured by meaning category', perplexity=15)
slot_heatmap(trw, hw_tr, 'part of speech', 'average distribution r of the training words of each part of speech')
""")

md(r"""
On words never seen in training, the part of speech is recovered about as well from VDA's 16 slots
**without a classifier** as a linear probe trained on Pythia's full 768-number latent recovers it: VDA
does not add information that Pythia lacks, but it lays the factor that tells the three words of a phrase
apart out in separate slots, where it can be read directly.

The **meaning category is lost**, in the aggregate as well as in each word, while Pythia's latents carry
it (best in its aggregate). Every phrase has one adjective, one noun and one verb, so the part of speech
alone is enough to tell its three words apart; the objective has no reason to keep anything else, and
with 16 slots and three words per phrase it does not.
""")

md(r"""
**Video.** The same panels for the phrases: the aggregated representation is coloured by the category of
the noun (animal, vehicle, food), and each word's embedding by its own **meaning category** (colour or
size for component 1, the adjective; animal, vehicle or food for component 2, the noun; motion or sound
for component 3, the verb).
""")

code(r"""
show_video('pythia_words.mp4')
""")

# ------------------------------------------------------------------ design 3
md(r"""
## 3. Words in real text: IMDB reviews

**Data.**
* **Sentences**: reviews are drawn at random from the IMDB **train** split (for training) and **test** split
  (for testing), `<br />` tags removed, split into sentences with spaCy; up to 2 sentences of 8 to 30
  tokens are kept per review: 600 training and 300 test sentences.
* **Components**: in each sentence, every alphabetic word gets the class of the pilot study from its spaCy
  tag: **noun** (NOUN, PROPN), **verb** (VERB, AUX) or **other** (everything else, e.g. adjectives, adverbs,
  determiners, pronouns). One word of each class is drawn at random, and the three are put in a random
  order, so that a component's position says nothing about its class.
* **Latents in context**: Pythia reads the whole sentence once; the original is the average of its tokens'
  last hidden states, and a word's latent is the average over that word's own tokens in the same pass.
* **Labels**: the word's **part-of-speech class** (noun, verb or other), which differs between the three
  components of a sentence by construction, and the **sentiment of the review** (negative or positive,
  IMDB's label for the whole review), which all three words of a sentence share.
""")

code(r"""
tri, tei = ex.make_design(tok, model, 'imdb')
for k in range(3):
    words = [f"{tri.texts.components[i][k]} ({tri.texts.levels['part of speech'][tri.texts.factors['part of speech'][i, k]]})" for i in range(3)]
    print(f"sentence: {tri.texts.originals[k]}\n   components: {words}")
run_i = training.train(tri.x, tri.xc, beta=0.1, steps=1000, log_every=250, viz_idx=np.arange(150), n_snapshots=30)
hi_tr, hi_te = ex.embed(run_i, tri), ex.embed(run_i, tei)
jp, jn = training.per_input_divergences(hi_tr)
print(f"\nD(word, sentence) {np.median(jp):.4f} (predicted {vda.j_C(3):.4f});  "
      f"D(word, word) {np.median(jn):.4f} (predicted {LN2:.4f});  sentences at the optimum: {training.at_optimum(hi_tr):.0%}")
""")

code(r"""
def tsne_occurrences(prep, emb, factor, title):
    names, labels = prep.texts.levels[factor], prep.texts.factors[factor].reshape(-1)
    cols = viz.factor_colors(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, z, when in zip(axes, (ex.raw(prep), emb), ('before VDA (Pythia latent in context)', 'after VDA (embedding)')):
        Y = viz.TSNESequence(2)(z[1:].reshape(-1, z.shape[-1]))
        for v in range(len(names)):
            m = labels == v
            ax.scatter(*Y[m].T, s=4, color=cols[v], label=names[v])
        ax.set(xticks=[], yticks=[], title=when)
    for ax in axes:
        ax.legend(fontsize=6, frameon=False, markerscale=2)
    fig.suptitle(title, x=0.01, ha='left'); plt.tight_layout(); plt.show()

aggregate_tsne(tei, run_i, 'imdb')
print_readouts(tri, tei, run_i)
tsne_occurrences(tei, hi_te, 'part of speech', 'each word on its own: the 900 word occurrences of the 300 test sentences, coloured by word class')
slot_heatmap(tri, hi_tr, 'part of speech', 'average distribution r of the training words of each class')
""")

md(r"""
On real sentences, with words read in context, training again reaches the equilibrium of Proposition 2,
and the three components of a sentence are told apart by their **word class**. The aggregated embedding
$[h_X; h_1; h_2; h_3]$ reads the class of each word of an unseen review as well as Pythia's aggregate
(4 x 768 numbers) does, from 4 x 16 numbers; each class takes its own slots, and a word's class can also be
read from the slots without a classifier. The review's
**sentiment** is barely present in single words or single sentences even in Pythia's latent (a trained
probe is near chance), so this set-up says little about it.

## 4. What VDA identifies

In all three set-ups the training reaches the equilibrium of Proposition 2. The aggregated embedding
$[h_X; h_1; \dots; h_C]$ is the most informative representation VDA gives, as in the paper, and for the
factor below it matches Pythia's aggregate with a few dozen numbers instead of a few thousand. The
embedding is organized by **the factor that differs between the components of the same input**: the topic when the components
are sentences on different topics; the part of speech or word class when they are the words of a phrase
or of a sentence. That factor is laid out in separate slots, so it can be read directly from a component.
When the inputs differ in which levels their components have (the three topics of a paragraph, out of
five), it can also be read from the original, because the original is the average of its components; in
the word set-ups every input contains one word of each class, so there is nothing to read there. VDA does not
create this information (Pythia's latent already contains it); it makes it explicit. Factors that are not needed to tell the
components of an input apart (the sentiment of the sentences, the meaning category of the words) are not
rewarded by the objective and are lost, in the aggregate as well. Which factors VDA brings
out is therefore decided by the decomposition: by what distinguishes the parts.

These are small trainings (a few hundred texts, 16 dimensions per text). In the paper, at full scale,
the aggregated representation is what gives the best read-out and the most interpretable latent space;
where the aggregate here does not separate a factor, the small scale may be part of the reason.
""")

md(r"""
**Video.** The same panels for the IMDB sentences: the aggregated representation is coloured by the
sentiment of the review, and each component's embedding by its **part-of-speech class** (noun, verb,
other); the classes are in a random order across the three components.
""")

code(r"""
show_video('pythia_imdb.mp4')
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "vda_pythia.ipynb")
print("wrote vda_pythia.ipynb with", len(cells), "cells")
