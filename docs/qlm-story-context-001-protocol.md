# QLM-STORY-CONTEXT-001: what does one block do with the rest of the story?

**Status:** frozen 2026-11-30T23:14Z, before anything was built, trained or generated for it, after
review by the research session. That review added the 917-story fitting subset and budget gate,
the lexicon spot check, abstaining pronoun cases, the rubric's separation, the token-presentation
record and the engine-session contract. The extended-bands arm still needs the advisor's recorded
approval, and the Q-LM arms wait for the penalised readout's qualification.

**Owners:**
- the research session (esoteric-f0): the Q-LM fitting (pair construction across sentences, the BC
  alternating fit, the engine check);
- the attention-video session: the data split, the transformer references, generation, judging and
  this text.

**Scope:**
- one block, one attention channel;
- development only: choices on dev 0-999, reported on select (dev 1000-2999); confirm5 sealed;
- GENERATION-001 is immutable. Nothing here re-scores or replaces it.

## The question

Every model so far is sentence-level: trained and run one sentence at a time, starting afresh at
each sentence (GENERATION-001, "Out of scope"). A story's later sentences depend on its earlier ones:
"there was a girl named lily. … lily …".

**Given the same sentences, what does a single block gain when it can read the earlier sentences
of the story?**
- In prediction: by sentence index, and on words that occurred only in an earlier sentence.
- In generation: whether characters, objects and pronouns are carried across sentences.

This is measured for Q-LM's learned attention (BC) and for one-block transformers, and **only
context changes**: same sentences, tokens, vocabulary, embeddings and readout positions. More
training data is a separate, later factor (STORY-CONTEXT-002), run only after this result is
known. The two are never changed at once.

**No hand-coded story rules.** Nothing in any model tracks characters, names, pronouns or
objects. The measures below use fixed lexicons, but only to *measure*.

## 1. Data (fixed)

**Training sentences:** `train.txt[:100000]`, exactly the sentence-level models' sentences.
- In story order, from `train.txt.story`: 6,685 stories, about 15.0 sentences and 205.2 tokens
  each (END included).
- The last story is cut at the 100,000 boundary. It is kept, cut, in both conditions.

**Context unit:** each story is split greedily at sentence boundaries into chunks of at most 256
tokens. That is the transformer's MAX_LEN, counting a story-end token.
- 849 stories (13%) exceed it.
- A sentence longer than 256 tokens alone is its own chunk, truncated, and counted.
- Both conditions and both model families use the same chunks.
- The share of sentences that start a chunk (so have no earlier context) is reported.

**Conditions:**

| | S (sentence) | ST (story) |
|---|---|---|
| sequence | one sentence | one chunk: its sentences in order |
| boundary | sentence start = START | after each END the next current-word input is START, exactly as in S (not END's zero embedding) |
| attention candidates (Q-LM) | earlier words in the sentence | earlier words in the chunk, across sentences |
| story end | none | a story-end token at the end of the chunk that ends a story: a **target only**, excluded from every bits figure |
| targets | every word and END | identical: the same words and ENDs |

**Matching, checked before any fit:**
- the identical sentence multiset;
- identical target tokens (apart from the excluded story-end token);
- identical readout fit positions for Q-LM;
- the identical vocabulary and embeddings.

The PPMI-SVD embeddings (±2 offsets within sentences) are built exactly as now and kept fixed. The
transformers' holdback is drawn by story for ST and by sentence for S, as each was trained. That
difference is disclosed.

**Evaluation:**
- **Story-level select:** the 121 dev stories wholly inside dev 1000-2999 (stories 82 and 204
  straddle a boundary and are excluded), chunked by the same rule.
- **S is scored on exactly those tokens,** each sentence in isolation: the "no cross-sentence
  context" reference on identical tokens.
- **Prompts for generation:** the 82 dev stories wholly inside dev 0-999.

## 2. Models

**Transformers** (`transformer/train.py`, llama arm, MLP ablated, width 128, one layer):
- TF-ATT-1 and TF-ATT-4, 3 seeds each, in ST;
- S is the existing sentence-level checkpoints (`llama-L1-nomlp{-H1}-sel-100000-s{1,2,3}`).
- **ST training is token-matched to S:** S saw 6,000 steps × 64 sentences, about 5.25M target
  tokens. ST uses batches of whole chunks, with steps set so its target tokens match to within 1%,
  and the same optimiser, learning rate and early-stopping rule. The tokens presented (steps ×
  batch, padding included and excluded) are recorded, since chunk batches pad differently.
- ST training is a new mode of `train.py`, default off. Its default outputs must stay
  bit-identical, checked by re-running one existing 1k configuration.

**Q-LM** (the research session):
- **Primary, BC-ST with the original bands (1, 3, 7):** learned from exactly uniform with the
  alternating rule, as in ATTENTION-LEARN-003. U-ST (uniform, readout refit) is its control.
- **Fitting subset (cost; added at review):** Q-LM fits attention **and** readout on the first
  **917 whole stories** of `train.txt[:100000]`. They cover exactly 15,000 sentences and 199,474
  positions: the same sentences and positions as ATTENTION-SCALE-001's fitting subset. S and ST use
  the identical sentences and readout positions.
  - Chunked at 256, ST has about 20.0M (query, key) pairs against S's 1.47M (13.6×). That is about
    0.8 GB as five int64 arrays.
  - Representations stay built from all 100k sentences, as now.
  - If step 1's measured pair count or peak memory exceeds the budget gate (section 5), the
    experiment waits for a native attention path (the research session's). It does not shrink the
    context.
- **Reference, BC-S and U-S on exactly the matched data:** refit under the same readout rule as
  the ST arms, never the early-stopped ATTENTION-SCALE-001 readouts.
- **Conditional, BC-ST with extended bands (1, 3, 7, 15, 31, 63):** this adds qb rows, which is
  arguably a mechanism change. It runs only with the advisor's explicit approval, recorded here
  before it runs.
- **Readout rule:** the **qualified penalised readout** (LEARNING-CURVE-001 section 7) for every
  Q-LM arm. No Q-LM arm is fitted until that rule is qualified. The early-stopped rule is not
  used: at 1k it is path-dependent by up to 2.9 bits.
- **Engine:** Q-LM generation across sentences needs a story-level session in `qlm-block`,
  built on a qlm branch and merged through main. Its contract: bit-identical log-probabilities
  against full-chunk execution, and against the research layer's reference (`v6/lcurve.py`'s
  `states()` over chunks, dumped by the research session). Today's
  `Session` ends at END. The same rule as S at each boundary: START as the current word after END,
  candidates across sentences. It is contract-tested against full-chunk execution (bit-identical)
  before use.

**Cost:** candidates over a chunk make the pairs grow roughly with chunk length squared. About
10 times today's pairs at the mean is expected, which would take attention from about 5% to about
35% of an evaluation. Measured and reported, per arm.

## 3. Measures

**Prediction (story-level select):**
- bits per token, story-end excluded, **by sentence index within the story**: 1, 2, 3-5, 6+;
- **retrieval-eligible tokens,** split into:
  - (a) the word occurred earlier in the same sentence;
  - (b) it occurred only in an earlier sentence of the chunk (new to ST);
  - (c) it did not occur earlier;
- **names:** the cost of a name token when it occurred in an earlier sentence, against its first
  mention.

**Fixed lexicons, used only to measure** (built from `train.txt[:100000]` by registered rules
before any model output is seen):
- **names:** words that follow "named" at least 5 times. The number found is reported, with a
  spot check of 20 (seed 3) for false positives such as "named" followed by an adjective;
- **female cues:** girl, woman, mom, mommy, mother, princess, queen, sister, grandma, lady;
  **male cues:** boy, man, dad, daddy, father, prince, king, brother, grandpa;
- **pronouns:** she/her/hers and he/him/his;
- **stopwords:** the 150 most frequent words.

**Generation:**
- From each of the 82 prompt stories' first sentence, generate 5 further sentences: up to 5 ENDs,
  at most 200 generated tokens, the cap counted.
- Ancestral sampling, temperature 1, no truncation, seeds 2000 + prompt index, 4 samples per
  prompt. Arms: U-ST, BC-ST, TF-ATT-1-ST and TF-ATT-4-ST (3 seeds each), plus the S versions.
- S arms generate the 5 sentences independently, each from START. That is the reference for what
  carrying context adds.

Generation measures (per arm; bootstrap over prompts):
- **character retention:** the share of continuations that reuse a name from the prompt sentence,
  and the rate of names not in the prompt per sentence;
- **object retention:** the share of the prompt's non-stopword, non-name words that reappear in
  the continuation, minus the same share against another story's prompt (a shuffled-prompt
  baseline, seed 7). That gives retention above chance;
- **pronoun consistency:** for prompts whose cue words are all female or all male, the share of
  continuation pronouns that match, against the same arm's S generation. A prompt with no gendered
  cue, or with both, is **not scored**: never counted as consistent;
- **judges:**
  - J2: GPT-2 small, which reads multi-sentence context natively, in bits per word of the
    continuation given the prompt;
  - J1-ST: a 4-layer, 4-head transformer with MLPs trained in ST on the same data (registered
    recipe: `train.py` defaults, ST mode, seed 1). It is in neither comparison.
- **sentence well-formedness:** the end rate and length per sentence; the guard from GENERATION-001.

**Blinded human reading:**
- 20 continuations per arm (seed 1 for transformers), shuffled, labels in a separate key, read by
  the owner;
- rubric, fixed now:
  - coherence, 0-2: 0 incoherent, 1 locally sensible, 2 a sensible sequence of events;
  - character consistency, 0-2: 0 characters lost or swapped, 1 partly kept, 2 kept throughout.
    **Ignore grammaticality when scoring this,** so the two scores stay separate.

## 4. Readings (registered)

Paired bootstrap over stories (prediction) or prompts (generation), 95%, 10,000 resamples. A
prediction difference counts at an interval excluding 0 and |diff| ≥ 0.05 bits.

0. **Sanity: sentence index 1.** ST − S must be within 0.05 bits for every arm: nothing earlier
   exists to read. A larger difference means leakage or a boundary bug. The arm is investigated
   before any other reading is reported.
1. **TF:** ST − S at sentence index ≥ 2, for TF-ATT-1 and TF-ATT-4. Does a one-block transformer
   use earlier sentences?
2. **Q-LM:** BC-ST − BC-S and U-ST − U-S at index ≥ 2. Does Q-LM's learned attention use earlier
   sentences, and does uniform attention?
3. **Where it helps:** readings 1 and 2 on retrieval class (b), and on names in an earlier
   sentence.
4. **Generation:** ST − S on character retention, object retention above chance, pronoun
   consistency and J2, per family. BC-ST − TF-ATT-1-ST on the same. That last one counts only if
   J2 and J1-ST agree in sign.
5. **Human reading:** mean rubric scores per arm, descriptive. With 20 per arm, no difference is
   claimed from them alone.

## 5. Order

1. Data split and the matching checks. Lexicons built. Nothing model-dependent. **Budget gate:**
   the Q-LM ST pair count and peak memory are measured on the 917-story subset. If they exceed
   30M pairs or 6 GB peak, nothing is fitted until a native attention path exists.
2. Freeze this protocol (both sessions sign off; the advisor for the conditional arm).
3. Transformer ST training on MPS (allowed at any time). The `train.py` default bit-identity check
   comes first.
4. Q-LM arms, after the penalised readout qualifies (the research session).
5. The story-level engine session, with its contract test, before Q-LM generation.
6. Scoring, generation, judging and the blind set. The results go to
   `docs/results/story-context-001.md`.

If the transformer side finishes first, its readings (0, 1, 3) may be reported as an interim,
labelled as such, before the Q-LM arms exist.

## Amendments

- **2026-11-30T23:22Z, a reading added before any result (owner request).** No model output, score or generation existed when this was registered. **Reading 6, recall by distance:**
  - The unit is a name token (from the registered name lexicon) whose previous mention in the same chunk is k sentences earlier, bucketed k = 1, 2, 3-4, 5-9, 10+. A mention earlier in the *same* sentence is k = 0, reported separately.
  - **Measure:** the name token's cost under each arm, ST − S by bucket, with a paired bootstrap over stories. The count of tokens per bucket is reported; a bucket with fewer than 100 tokens is descriptive only.
  - **Q-LM arms also report**, per bucket, the attention weight on the earlier mention and the score parts (content, distance, by-query) for it, through `Model::explain`'s decomposition. That connects recall to the learned distance preference.
  - **Why:** Q-LM's learned distance bands penalise everything beyond 7 words (8+ is one band), so a name mentioned sentences earlier competes at the same distance penalty however far back it is. The transformers have no such bands.
  - **Readings 0 to 5 are unchanged.**
- **2026-11-30T23:35Z, step 3's default-path check replaced, before any ST training** (no ST model has been trained; no reading exists).
  - **Why:** the registered check (re-run one 1k sentence-level configuration with ST off and reproduce its saved `.bits` and `.tok.npy` exactly) cannot pass on MPS. Training there is not deterministic.
    - Saved: 7.301959. Modified `train.py`, default off: 7.301977. Unmodified at 0bd48f3: 7.301962. Modified, repeated: 7.301952.
    - Per-token dump differences are up to 2.0e-3. The curves agree at step 250 and drift from step 500.
    - The change is not the cause (next point).
  - **Replacement check (passed, `docs/tables/story001-step3.{json,log}`):** on CPU, one thread, 400 steps, the modified and unmodified `train.py` with ST off give byte-identical `.tok.npy`, `.curve`, `.samples` and `.pt`, and the same `.bits` apart from timing. The default path is unchanged.
  - **Noise floor, recorded:** MPS run-to-run spread at 1k is about 2.5e-5 bits on held. That is three orders of magnitude below the 0.05-bit threshold. Seeds remain the registered unit of replication.
- **2026-11-30T23:35Z, descriptive corrections (counting conventions; no reading changes):**
  - Section 1's "849 stories exceed 256" counted START and the story-end token. Under the registered rule (targets plus story-end), **831 stories** exceed 256 and are split. The data and chunks are as built in step 1 (7,680 chunks; none truncated).
  - Section 2's pair counts (20.0M ST, 1.47M S) counted keys including the current word. Under `lcurve.py`'s `pairs()` convention (keys before the current word) they are 19.62M with END keys (18.21M words only) against 1.28M. The budget gate passes either way (peak 1.42 GB).
  - **Note for step 4:** `attend()` builds (pairs × 17) float64 temporaries, about 2.67 GB each, several at once. The Q-LM step must block it, or use the native path, to stay inside the 6 GB gate.
  - The cut last story (6684) has no story-end token, since it does not end in the data.
- **2026-11-30T23:39Z, reading 0 restated before any reading exists (owner).** Independently trained S and ST models need not agree on a story's first sentence: their parameters differ. So the sanity gate becomes an **execution-equivalence test on the same checkpoint**:
  - **0a (gate).** For every ST checkpoint (transformer, and later Q-LM), score each story's first-sentence tokens two ways: within its chunk (ST execution), and as an isolated sentence (S execution).
    - Transformers must agree to within MPS numerical noise: max per-token difference ≤ 1e-4 bits, mean ≤ 1e-5. Q-LM must agree exactly (native, deterministic).
    - A failure means leakage or a boundary bug. That arm is investigated before anything else is reported.
  - **0b (descriptive).** ST − S on sentence index 1 between the independently trained models, with intervals. This is the effect of the training regime alone. Readings 1 and 3 are reported beside it, and as differences from it (index ≥ 2 minus index 1). That separates context use from regime.
