# q-lm

Experiments in language modelling on a language whose grammar is known
exactly: the French of Alain Colmerauer's Q-systems report of 1970, as
rebuilt in [q-systems](https://github.com/chrishayuk/q-systems).

**Nothing here is historical.** The historical machine is the `qsystems`
crate, and nothing in this repository changes it. It is used for three
things:

- **The corpus.** Every sentence of every tree with at most one level of
  embedding, synthesised by the report's rules: 131,424 sentences. In a
  fixed shuffle, one tenth (13,143) is for development, measured during
  experiments. Another tenth (13,143) is for confirmation, and is not read
  until a final evaluation. The rest (105,138) are training sentences.
- **The deeper tests.**
  - 300 sentences of trees with two levels of embedding.
  - 300 more that use only words of the training sentences, so that depth
    is tested apart from unseen words. Some of these words occur only in
    the deeper sentences: `CE`, as in `DE CE QUE`.
- **The judge.** A sentence is grammatical if the report's system, inverted,
  analyses it to exactly one tree. Its depth is read from that tree.

The learners see the training sentences and the vocabulary, and nothing
else: no rules and no trees.

## The question

Can a learner that sees only sentences recover the structure that generated
them, and how many sentences does it need? That is Q-LM-001 and
Q-LM-SAMPLE-001. Each learner is trained on 100, 1,000, 10,000 and 105,138
sentences, and measured on:

- **Development cross-entropy.** Bits per token, END included, on the
  13,143 development sentences.
  - The floor is the true distribution, the graph of all 131,424 sentences
    (QSYS-E16). It is uniform over the corpus.
- **Deeper sentences.** Bits per token on the 300 sentences with two levels
  of embedding.
  - The true distribution gives them zero.
  - The report's rules read as an open grammar (QSYS-E17) give them all a
    probability. That reference is given the grammar, so it is not a
    learner.
- **Samples.** 300 samples per model: how many are grammatical, how many of
  those are not among its training sentences, and how many are deeper than
  anything it was trained on.
- **Cost.** Training time and model size.

## The learners

| learner | what it is | where |
|---|---|---|
| Kneser–Ney n-gram, n = 2 to 6 | interpolated, one discount of 0.75 | `src/ngram.rs` |
| merged graph, k = 1 to 4 | the prefix tree of the training sentences, with states merged when their continuations of up to k words agree (k-tails, Biermann and Feldman 1972), counted | `src/ktails.rs` |
| transformer | 4 layers, width 128, 4 heads, 832,023 parameters; AdamW, 6,000 steps of 64 sentences; the best of every 200 steps on a tenth of its training sentences is kept; three seeds | `transformer/train.py` |

## Running it

The grammar learners are the `qlm-grammar` crate of the engine, `qlm` (moved from this repository
on 2026-12-02; its binary was `qlm` here; commands recorded in older documents ran it from this
repository's root, up to commit 0aeb3c9). Build it in a `qlm` checkout, then run from here:

```sh
cargo build --release -p qlm-grammar        # in ~/chris-source/qlm
G=~/chris-source/qlm/target/release/qlm-grammar
$G data data/base                              # the corpus split, subsets, deeper test, vocabulary
for s in 1 2 3; do for n in 100 1000 10000 105138; do python3 transformer/train.py data/base $n 6000 $s; done; done
$G report data/base                            # every model, as a table
$G em data/base 10000                            # inside–outside, round by round
$G mdl data/base 10000                           # pruning by expected rule count
python3 transformer/bench.py data/base 10000 1   # transformer cost per next token
```

The first run, kept as the baseline, is
[docs/results-run1.md](docs/results-run1.md). QLM-002, which corrects it,
is [docs/results.md](docs/results.md). Inside–outside convergence,
rule pruning (QLM-004) and matched inference cost (QLM-PERF-001) are
[docs/results-qlm004.md](docs/results-qlm004.md). The Llama arm, which
narrows the depth gap to the grammar to almost nothing at full size, is
[docs/results-architectures.md](docs/results-architectures.md). QLM-005,
three generated languages, is [docs/results-qlm005.md](docs/results-qlm005.md).
Which part of the transformer carries depth (rotary positions) is
[docs/results-qlm-arch-001.md](docs/results-qlm-arch-001.md). Facts and
relations (the grammar learner fails; transformers transfer phrasings and
Llama composes, but neither reverses) are
[docs/results-qlm-semantic-001.md](docs/results-qlm-semantic-001.md). Inside
the transformers (answer states, and an entity state before the query is
computed): [docs/results-larql-qlm-sem-001-v2.md](docs/results-larql-qlm-sem-001-v2.md);
how it reaches the answer position (a few attention heads):
[docs/results-larql-qlm-transport-001.md](docs/results-larql-qlm-transport-001.md);
a relation component separable from the entity, and a recombined query, in
Llama: [docs/results-larql-qlm-sem-001-v3.md](docs/results-larql-qlm-sem-001-v3.md);
where the fact is looked up (at the answer position, not the entity's):
[docs/results-larql-qlm-enrich-001.md](docs/results-larql-qlm-enrich-001.md);
where the answer forms, and a fact edited from an external table with no
weight changed: [docs/results-larql-qlm-resolve-001.md](docs/results-larql-qlm-resolve-001.md);
an external graph driven only by activations (relation readable, entity
the bottleneck; facts edited and added at 42 to 62%):
[docs/results-larql-qlm-external-001.md](docs/results-larql-qlm-external-001.md).
How the learner's cost grows (the model stops growing; its bookkeeping
does not): [docs/results-qlm-scale-001-kind1.md](docs/results-qlm-scale-001-kind1.md).
On TinyStories it breaks (whole-sentence contexts never recur; nothing
merges): [docs/results-qlm-scale-001-tinystories.md](docs/results-qlm-scale-001-tinystories.md).
Q-LM v2 on TinyStories: bounded-context classes beat the 5-gram, and the
transformer with little data ([docs/results-qlm-v2-e1-e3.md](docs/results-qlm-v2-e1-e3.md));
abstractions-as-contexts (E4) add nothing beyond ensembling
([docs/results-qlm-v2-e4.md](docs/results-qlm-v2-e4.md)); counted
association attention adds nothing, and the transformer's lead splits into
local generalisation and long context
([docs/results-qlm-attention-001.md](docs/results-qlm-attention-001.md)).
A transformer trained with a 5-gram's window splits v2's 0.29-bit gap into
0.12 of local generalisation and 0.17 of long context
([docs/results-qlm-key-001-b.md](docs/results-qlm-key-001-b.md)). Keys learned
by held-out gain widen with data and recover about 14% of long context's
value ([docs/results-qlm-key-001-cde.md](docs/results-qlm-key-001-cde.md)).

## TinyStories (v3 and the working graph)

From v3 on, the work is on TinyStories, with words and punctuation as tokens.
- **Preprocessing:** `tools/ts_prep.py` reproduces `data/ts` exactly. `tools/story_ids.py`
  aligns sentences to their stories.
- **Splits:** fit (development 0 to 999), select (1,000 to 2,999), and confirmation sets
  read once each (confirm3 used; confirm4 reserved).
- **Results, in order:**
  - Learned computation on synthetic worlds: v3.0 to v3.4
    ([oracle](docs/results-qlm-v3.0-oracle.md),
    [learned knowledge](docs/results-qlm-v3.1-learned-knowledge.md),
    [learned computation](docs/results-qlm-v3.2-v3.4-learned-computation.md),
    [latent conditions](docs/results-qlm-v3-latent-conditions.md),
    [soft routing](docs/results-qlm-soft-routing-001.md),
    [state](docs/results-qlm-state-001.md)).
  - Story memory on TinyStories, B3 (caches) and D (learned binding), confirmed on
    confirm3: [results-qlm-tinystories-v3-001.md](docs/results-qlm-tinystories-v3-001.md).
  - The working graph: a node per token, learned addressing, writable features.
    - [WG-001](docs/results-qlm-working-graph-001-stage1.md): selection against the full
      model; (w, w) subject retrieval.
    - [WG-002](docs/results-qlm-working-graph-002.md): values decide what enters the graph;
      identity decoding.
    - [WG-003, interim](docs/results-qlm-working-graph-003-interim.md): conjunctions;
      composition fails; generation.
    - The architecture as built and as targeted:
      [qlm-architecture.md](docs/qlm-architecture.md).
  - **Now:** one graph-native block that builds sentences,
    [qlm-block-001-plan.md](docs/qlm-block-001-plan.md). It is motivated by the sentence
    diagnostic ([sentence-diag-100k.txt](docs/tables/sentence-diag-100k.txt)): Q-LM wins on
    story memory and loses inside sentences, on frequent words, against a same-data
    transformer.

### Running the TinyStories model

`v2/composite.py DIR N [options]` builds the model on the first N training sentences, fits
its mixture weights on the fit split, and scores a split.

| option | what |
|---|---|
| `--arm V --keys w2,...,cw6 --buckets` | v2: 5-gram, four class models, composite keys, weights per position bucket |
| `--story cache,bicache,tricache,rcache95,rcache99` | B3: story caches |
| `--story ...,bind` | D: learned binding |
| `--story ...,wgid=w:c:succ` | WG-002: the working graph's successor write, decoded by identity |
| `--story ...,wgconj=w:c:succ/w` | WG-003: the contextual conjunction decoder |
| `--hmm FILE.npz` | BLOCK-001 S1: contextual roles (an HMM from `v5/hmm.py`) |
| `--split select\|confirm3\|confirm4` | the split scored (confirmation sets once only) |
| `--dump FILE` | every scored token's probability (row, position, p) |
| `--run DIR` | a watchable run directory (below) |

The best model so far, at 100,000 sentences on the select split: B3 + D + `wgid=w:c:succ` +
`wgconj=w:c:succ/w`, **3.7912** bits per token (B3 + D: 3.8090).

**Generation.** `v2/generate.py DIR N [composite options] --stories K --sentences learned
--seed S --top-p 1.0,0.9 --opening "A|B" --out PREFIX --check-then-generate` samples from
exactly the scored model:
- it runs the composite with the same options;
- it checks scorer-to-sampler parity first (`--check` alone stops there);
- it writes one file per top-p value.

**Checks and tools:**
- `tools/check_story_leak.py`: no story component reads future text.
- `tools/check_conj_parity.py`: the conjunction component against the experiment.
- `tools/story_metrics.py`: restarts, early endings, name persistence.
- `tools/sentence_diag.py`: Q-LM against the same-data Llama, token by token, by position,
  frequency and repetition.
- Transformer baselines: `transformer/train.py` (`ARCH=llama`, `LAYERS=1` for the one-block
  control), run with `.venv-gpt2/bin/python`.

### Watching a run

Any run started with `--run DIR` (composite, generator, the signed decoder) can be watched
from outside while it is going:
- `DIR/events.jsonl` holds one record per event, flushed immediately;
- `DIR/status.json` holds the latest snapshot (stage, progress, estimated time left),
  replaced atomically.

```sh
python3 <qlm>/python/bin/qlm_watch.py runs/NAME          # live
python3 <qlm>/python/bin/qlm_watch.py runs/NAME --once   # one snapshot
```

Each run has a unique id and one writer (`writer.lock`), and a lifecycle state (running,
completed, failed, cancelled). A heartbeat every 10 seconds records resources; the watcher
flags a running run with a stale heartbeat. To stop a run cleanly from outside:
`touch runs/NAME/cancel`.

The format is the engine's (`qlm-metrics`; contracts in its `docs/DESIGN.md`). `v2/runlog.py`
writes it with no dependencies.
`runs/` is not committed.

### The native engine

**`qlm` (GitHub `chrishayuk/qlm`, published) is the QLM engine: the implementation of QLM.** This
repository is experimentation only. It holds the experiments that discover and evaluate
mechanisms, and their Python prototypes, which serve as references when a mechanism is ported
to and qualified in `qlm`. `qlm` runs with Python bindings.
- **Language model:** the working graph (bit-identical to `v4/wgraph.py`), the HMM (matches
  `v5/hmm.py` to 1e-12), and the embedding-native block (matches `v6/fblock.py` to 1e-12).
- **Computation:** an exact machine (`qlm-alu`, `qlm-store`, `qlm-step`) and acquired programs as
  data (`qlm-program`). The rules and programs acquired in `mid/` run on it with exact parity,
  intermediate states included. Acquisition from examples (`qlm-synth`) is being ported.

`v5/hmm_continue.py` trains the HMM with it.

## Architecture and where code goes

| layer | where | what |
|---|---|---|
| machinery: the implementation of QLM | the engine `qlm` (published) | language-model stages, statistical learning, the exact machine, program representation and acquisition |
| knowledge: what a model learns | data: checkpoints (`ckpt/`, local), acquired programs, rule sets | loaded and stored, never written as code |
| experimentation | this repository (`q-lm`) | experiments, task generators and benchmarks, analysis, prototypes of mechanisms not yet in `qlm` (used as parity references when ported), the Z3 reference learner, Lean proofs (`mid/lean/`) |
| comparators and judges | `transformer/`, `tools/` | neural baselines and external evaluation only; never on a Q-LM model path |

A mechanism moves into the engine once it is established. It is qualified against the Python
reference (parity tests), after which new experiments call the engine. Rules for agents:
[AGENTS.md](AGENTS.md). Current review of crates and naming:
[docs/architecture/review-2026-12-02.md](docs/architecture/review-2026-12-02.md).
Which Python file prototypes which engine module, and what is not ported:
[docs/architecture/prototype-inventory.md](docs/architecture/prototype-inventory.md).

All documents, and where new ones go: [`docs/README.md`](docs/README.md).

## Direction

The long-term target is a learned, executable grammar that models language
as well as GPT-2 Small (124M parameters). TinyStories is the first
natural-language milestone. In order:

1. Colmerauer's language: done, with the corrections in
   [docs/results-qlm004.md](docs/results-qlm004.md).
2. Independently generated grammar families: QLM-005,
   [docs/qlm005-plan.md](docs/qlm005-plan.md).
3. Facts and compositional relationships in a synthetic language.
4. TinyStories: in progress (story memory confirmed; sentence construction is the current
   gap, QLM-BLOCK-001).
5. WikiText, then GPT-2 Small and SmolLM2 (135M) for comparison.

**What stands between steps 2 and 4.** The learner as built does not scale
to natural text.
- It takes the context of a substring to be the whole rest of the
  sentence. In natural text, almost no two contexts match.
- It enumerates every substring of every sentence.

TinyStories needs a different way of finding categories, such as bounded
or clustered contexts, not a larger run of this one. The way the
probabilities are fitted (inside–outside) also suppresses rarely exercised
rules (results-qlm004.md). A learner meant to keep capabilities its data
rarely shows needs an answer to that as well.

## Licence

Apache-2.0, as q-systems.
