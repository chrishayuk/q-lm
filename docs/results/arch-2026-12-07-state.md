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

## 2. Evidence (dev, selection data)

| configuration | TinyStories bits against h2g2 | devprobe LOC / CARRY / ATTR / UPD | bAbI forced 1/2/3 | bAbI generative 1/2/3 |
|---|---|---|---|---|
| stack5-h2g2 (previous candidate) | 0 | 59 / 58 / 62 / 68 | 27 / 26 / 22 | 0 / 0 / 0 |
| state, fixed boost γ 2 (ARCH-032) | +0.034 against kn5ent | 73 / 66 / 71 / 83 | 27 / 26 / 22 | 0 |
| + focus carry | +0.053 | 73 / 66 / 72 / 83 | 47 / 37 / 23 | 0 (dialogue after "Answer:") |
| + learned read + class entities + recency + in-context entities + post-read continuation (**st-mix4**) | **−0.009 ± 0.004** | **92.5 / 95 / 92.5 / 92.5** | **78 / 69 / 29** | **82 / 56 / 10** |
| + consumed reads (mix5) | −0.0002 against mix4 | | | 82 / 56 / 10 |
| + model-weighted values β 0.5 / 1 (ARCH-037) | −0.0006 / +0.0017 | ATTR 67.5 at β 1 | | 82 / 42 / 6 ; 78 / 28 / 6 (rejected) |
| state over the full stack5-h2g2, original memory (s5k) | −0.004 ± 0.003 | 94 / 96 / 92.5 / 92.5 | 78 / 69 / 29 | 82 / 52 / 10 |

**Two findings:**
- The learned read removes the γ 2 / γ 3 dilemma in scoring: binding and bits improve together.
- The QA ability lives in the state statistics, not in the KN memory. Over the original memory, QA is unchanged
  (82 / 52 / 10) and bits are identical.

## 3. Candidate and before/after (frozen ov-st-mix4; scored once)

| | dv3-ro100k (base) | stack5-h2g2 | **ov-st-mix4** |
|---|---|---|---|
| TinyStories smoke perplexity | 29.7 | 20.2 | **19.6** (open vocabulary: spelled words charged) |
| LAMBADA full (5,153) | 1.3 | 1.0 | **4.5 (+3.3 ± 0.3)** |
| **standard bAbI, generative (500 test items)** | **0.0** | 0 | **19.4 ± 1.8** |
| bAbI-where 1/2/3 full (forced choice) | 34.7 / 29.3 / 20.1 | 37.0 / 28.8 / 19.2 | **79.7 / 69.9 / 39.8** |
| ARC-Easy full | 26.1 | 26.1 | 26.7 (+0.6 ± 0.8) |
| CLUTRR / PrOntoQA smoke | 3.7 / 54 | 5.6 / 54 | 7.4 / 54 (chance) |
| GSM8K smoke | 0 | 0 | 0 |
| BIND-C (sealed) COPY / LOC / UPD / CARRY / ATTR / ORDER | | 93 / 62 / 64 / 59 / 68 / 63 | **97 / 84 / 86 / 89 / 89 / 74** |
| fresh QA confirmation (held-out stories, held-out frame, 148) | 0.0 | 0.0 | **21.6 ± 3.4** |
| context use, LAMBADA (gain from earlier sentences) | 2.0 | | **8.4** |
| throughput (smoke tokens/s) | 798 | 736 | 786 |
| footprint beyond the engine | | 132 MB | 133 MB (KN5 127 MB, state statistics 2.1, character n-gram 4.2) |
| added fitting | | KN5 build | KN5 build ~1 min + one counting pass < 1 min (no gradient fitting) |

**Standard bAbI per task:**

| task | 1 | 4 | 8 | 2 | 12 | 3 | 11 | 5, 13 | 20 | 6, 7, 9, 10, 14–19 |
|---|---|---|---|---|---|---|---|---|---|---|
| exact match | 76 | 68 | 52 | 48 | 36 | 32 | 24 | 20 | 12 | 0 |

**GSM8K (smoke 100):**
- Expressible answers: 24% closed vocabulary, 100% open.
- Gold answer appears in the question: 8%.
- Outputs containing a number: 0 for all three models.
- The 5-shot prompt's worked answers are `<unk>`-dense, so base and stack generate `<unk>` runs and the candidate
  spells fallback symbols.
- No numerical grounding and no operations: 0 is the honest result.

## 4. Generation (the negative)
**Confirmation, fresh devprompts-v2 rows 0–63 (38 prompts, two readers):**

| | base (gen) | ref (h2g2-rep4-gen) | ov-st-mix4 |
|---|---|---|---|
| horizon | 2.67 | 2.84 | **1.53 (−1.32 ± 0.29)** |
| well-formed first 5 | 0.85 | 0.93 | 0.75 |
| same character | 0.87 | 0.62 | 0.82 |

**Dev diagnosis, rows 64–127 (63 prompts, horizon against ref):**

| arm | horizon | well-formed | progress |
|---|---|---|---|
| state on the generation engine (m4g) | −0.71 ± 0.28 | | −0.76 ± 0.19 |
| + consumed reads (m5g), two readings | −0.32 ± 0.30 ; −0.56 ± 0.29 | −0.11 | −0.6 |
| + model-weighted values β 0.5 | −0.54 ± 0.26 | | −0.90 ± 0.21 |
| state over the full stack5 with the QA memory (sfg; + no-repeat sfrg) | −0.61 ; −0.75 | −0.15 | −0.6 |
| QA memory alone, no state (rqa) | −0.33 ± 0.33 | **−0.056 ± 0.021** | −0.21 |
| state over the full stack5 with the original memory + no-repeat (s5krg), two readings | −0.71 ± 0.31 ; −0.56 ± 0.32 | −0.15 | −0.6 |
| … post-read continuation off (s5knp) | −0.65 ± 0.33 | −0.13 | −0.39 |
| transparency control (read off) | **identical to ref, 16/16** | | |
| at T 1.0 instead of 0.6 (s5k against ref) | −0.20 ± 0.19 | −0.05 ± 0.03 | −0.41 ± 0.17 |

**Reading:**
- The QA lines in the memory cost a little well-formedness. That component is not needed and should be dropped (QA
  is unchanged without it).
- The read mixture itself costs about 0.6 sentences under the protocol's T 0.6 sampling. Most of the cost disappears
  at T 1.0, except progress.
- The learned read is calibrated for likelihood (bits improve). Under sharpened sampling its few concentrated values
  are over-sampled, and the story restates instead of progressing.
- So likelihood, QA and binding moved together; free generation did not.

## 5. Remaining deficiencies
- **Generation:**
  - the read over-commits under sharpened sampling, and it restates;
  - there is no event/progress state (what has happened, what comes next);
  - the horizon target of 4 sentences is not met (best remains about 2.5–2.8 for the previous setting).
- **Operations over state:** bAbI yes/no (6, 9, 17, 18), counting (7), lists beyond reading, deduction (15, 16) and
  paths (19) are all 0. The state is read, never computed on.
- **Numbers:** spelled but neither grounded nor operated on, so GSM8K stays at 0. The open-vocabulary output also
  degenerates into symbol spelling on `<unk>`-dense prompts.
- **LAMBADA:** 4.5%, limited by the base model's `<unk>` mass (SPELL top for only 59% of OOV targets) and by the
  KN memory draining copy mass.
- **ARC / CLUTRR / PrOntoQA:** unchanged (knowledge and multi-hop relations).
- **Entity detection:** still heuristic-statistical (topic words such as "suddenly" can become entities).

## 6. Recommended next direction
1. **Make the read sampling-safe in the model itself.** Options are a read whose strength is calibrated against
   the model's own entropy, or a read that proposes *which entity* rather than *which word* (a latent selection the
   decoder then realises), so that temperature acts on the base model's distribution. Test with a blind reading at
   T 0.6.
2. **Add event state.** Record per entity the last action/event as well as attributes, and a progress signal (what
   is new), so generation reads "what happens next" rather than "what is true".
3. **Operations over state (the computation track's interface).** Counting, yes/no and set membership over the
   slots, which are bAbI 6, 7, 9, 17 and 18. This is where qlm-alu / qlm-program meet the language model, and the
   same interface is the route to GSM8K (quantities as slot values, operations as programs). This is pre-training's
   language-to-computation interface; mid-training extends the operations.
4. **Numbers as compositional tokens.** Digits in the base vocabulary, so quantities can be bound in state rather
   than spelled as `<unk>`.
5. **Engine port.** State + learned read (counts, slot table, recency) is small and deterministic; parity fixtures
   should follow the same pattern as `port_fixtures.py`.

## 7. Second frozen candidate: ov-st-s5k (state over the full stack5-h2g2, original memory; frozen at 14:44)
It composes every mechanism and drops the QA lines from the memory.

| | ov-st-mix4 | ov-st-s5k |
|---|---|---|
| TinyStories smoke | 19.6 | 19.8 |
| LAMBADA full | 4.5 | 4.5 (+3.2 ± 0.3) |
| bAbI-where 1/2/3 full | 79.7 / 69.9 / 39.8 | identical |
| standard bAbI (500) | **19.4** | 17.8 |
| fresh QA confirmation | **21.6** | 19.6 |
| BIND-C COPY / LOC / UPD / CARRY / ATTR / ORDER | 97 / 84 / 86 / 89 / 89 / 74 | **98 / 87 / 89 / 91 / 91 / 78** |
| throughput (tokens/s) | **786** | 610 |
| generation horizon against ref (fresh rows 128–191, two readers) | | −0.97 ± 0.31 as scored; −0.88 ± 0.30 in the generation setting |

**Verdict:** ov-st-mix4 remains the candidate (simpler, faster, better on standard bAbI). ov-st-s5k is the
binding-strongest variant. The confirmation reading reproduces the generation negative on fresh prompts.

## 8. ARCH-038: the read weight fitted by maximum likelihood (EM) (15:00–15:07)
**Diagnosis behind it.** The count estimate λ = hits / n credits every re-mention, including those the model already
predicts. In narrative contexts, therefore, the read overstates how often it helps, and under T 0.6 sampling it
over-commits.

**Mechanism (v6/state_em.py).** For each context key, λ maximises Σ log((1 − λ) p_model + λ p_state):
- fitted by EM, shrunk towards the count estimate with 10 pseudo-positions;
- run on a pre-training subset disjoint from the counted lines (train lines 200,000+, 390k positions) and on the last
  3,000 QA documents.

**Result.** EM keeps the read where the model cannot know (λ "answer :" 0.50 → 0.46) and cuts it where the model
already predicts the word ("to the" 0.24 → 0.04, "and the" 0.34 → 0.10).

| dev | count read (mix4) | **EM read** |
|---|---|---|
| TinyStories bits | 3.4242 | **−0.0098 ± 0.0010** (best of the day; −0.019 against h2g2) |
| bAbI generative 1/2/3 | 82 / 56 / 10 | 82 / 56 / 6 |
| devprobe LOC / CARRY / ATTR / UPD | 92.5 / 95 / 92.5 / 92.5 | 63 / 67 / 92 / 82 (narrative-position binding loses) |
| generation (dev rows 64–127), engine generation setting, against ref | −0.71 ± 0.28 | **−0.13 ± 0.32** |
| generation, as scored, against ref | | −0.87 ± 0.24 |
| **generation confirmation (fresh rows 192–255), engine generation setting** | | **+0.04 ± 0.31** horizon; well-formed −0.03 ± 0.02; progress −0.25 ± 0.20; same character +0.10 |

- **What it shows.** Fitting the read's weight by likelihood against the model's own predictions makes it
  generation-safe. It matches the previous best generation configuration without a no-repeat term, while keeping
  question answering.
- **The caveat.** Parity holds in the engine's established generation coefficients (in_sentence 6, cache 0), as the
  reference's does. Used for scoring, those coefficients cost +0.16 bits.
  - This split predates the window (it belongs to the engine, not to the state); removing it is engine work.
  - With the scoring coefficients, generation is still −0.87.
- **The price.** EM shrinks reads at narrative "the" positions, so the binding probes posed in narrative form lose
  (LOC 92 → 63). Question-form binding does not.

## 9. Third frozen candidate: ov-st-mix4em (EM read; frozen at 15:07, scored once)

| | ov-st-mix4 (count read) | **ov-st-mix4em (EM read)** |
|---|---|---|
| TinyStories smoke | 19.6 | 19.6 |
| LAMBADA full | 4.5 (+3.3 ± 0.3) | 4.5 (+3.2 ± 0.3) |
| bAbI-where 1/2/3 full | 79.7 / 69.9 / 39.8 | 79.7 / 69.9 / 39.7 |
| standard bAbI (500) | 19.4 | 18.0 |
| ARC-Easy full | 26.7 | 26.8 |
| BIND-C COPY / LOC / UPD / CARRY / ATTR / ORDER | 97 / 84 / 86 / 89 / 89 / 74 | 94 / 73 / 74 / 81 / 88 / 66 |
| throughput (tokens/s) | 786 | 729 |
| fresh QA confirmation (148) | 21.6 | 19.6 |
| generation, engine generation setting, against the previous best (fresh) | not tested in that setting; −0.71 on dev | **+0.04 ± 0.31** |

**Recommendation:** ov-st-mix4em.
- It keeps every public gain of ov-st-mix4.
- It is the only state configuration whose free generation matches the previous best, in the same engine
  generation setting the previous best used.
- It costs about 10 points of BIND-C, mostly in narrative-position binding.
- Removing the engine's scoring/generation coefficient split is the remaining step to a single configuration.
