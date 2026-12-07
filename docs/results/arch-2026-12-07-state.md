# ARCH window 2026-12-07 13:47–15:47: contextual state, learned reads, QA pre-training, open vocabulary

One agent did development and evaluation, so every public and sealed exposure is logged in qlm-bench
`benchmarks/ISOLATION.md`.

**Frozen candidate:** `ov-st-mix4`, frozen at 14:15; hashes are in `docs/tables/explore/candidates/ov-st-mix4.FROZEN.sha256`.
It is one configuration, used for both scoring and generation.

**Selection data:**
- LAMBADA dev;
- bAbI validation (forced and generative);
- devprobe binding;
- TinyStories dev;
- devprompts-v2 rows 64–127 for development generation readings.

**Confirmation data:**
- a fresh QA set: held-out stories in a held-out frame;
- BIND-C (sealed);
- devprompts-v2 rows 0–63 (fresh pool, built this window).

**Public data:** BENCH.

## 1. The mechanism

### Contextual state (v6/state.py, ARCH-032 to ARCH-036)
Each document builds an entity state: for every entity, slots keyed by distributional class (k-means 64 over the corpus
SVD-64 embeddings; the classes are not named).
- **Transition:** at each sentence end, the subject's slots are written with the sentence's content words. A write
  overwrites that class, so it is an update. The other entities get a reverse link to the subject. Questions write
  nothing.
- **Recency:** newer facts about an entity dominate (0.5^age).
- **Entities:**
  - from corpus statistics (names; determiner-preceded nouns), generalised through the class;
  - acquired in context: a sentence's leading content word becomes addressable;
  - a word followed by ":" is a label, not an entity.
- **Focus:** the current sentence's entities, or else the previous sentence's. This lets a question's entity address
  the answer.
- **Successive read:** values that are themselves entities are read again (ρ 0.5).

### The learned read (ARCH-034/035)
p = (1 − λ(ctx)) p_model + λ(ctx) p_state.
- **λ(ctx), when to read:** the frequency, over one pass of the pre-training text, with which the next token after
  this two-token context was a current state value. For example, λ is 0.49 after "answer :", about 0.5 after
  "put the" and "with the", and 0.01 after "went to".
- **p_state, which slot:** spreads over the focus's values by P(slot class | context, question word), counted in the
  same pass.
- **Post-read continuation:** what follows a token read from state at this context, weighted by evidence ×
  concentration². After an answer, the learned continuation is a line end.
- **What the model gains:** no fixed read strength (the γ 2 / γ 3 dilemma). The model learns from data where
  retrieval pays.

### QA component of pre-training (v6/qacorpus.py, ARCH-033)
- **Size:** 9,455 question-and-answer documents (where / what / feel / who; the latest fact answers). They were built
  from QLM's own training stories.
- **Formats:** "question:/answer:", "q:/a:", and a question answered by a sentence.
- **Held out:** bAbI's names, rooms and "Passage:" frame.
- **Where it enters the model:** the KN5 memory, through the last sentence plus the Q/A lines (28k lines, 8% of the
  corpus), and the state statistics, through full documents.

### Open vocabulary (v6/openvocab.py, ARCH-031)
- **Spelling:** an out-of-vocabulary word is spelled (SPELL c1..ck EOW). The character distribution mixes a
  character 5-gram (from the training text's rare types) with a copy memory of earlier OOV words in the document,
  retrieved by context (Bhattacharyya affinity of the model's predictive distributions).
- **Base model:** it sees `<unk>`, exactly as before.

All four are corpus statistics, counts, associative memory and normalised mixtures (AGENTS.md permitted mechanisms).
There are no neural layers and no gradient fitting.
