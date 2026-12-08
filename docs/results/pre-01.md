# PRE-01: does QLM know what happens next?

> **CORRECTION (2026-12-08 01:40):** the QLM rows below used scoring protocol v1, in which the candidate continued the
> context's last sentence (no sentence end between them). See `arch-rep-2026-12-08.md` (top) for the corrected (v2)
> numbers: cr1-em progression 0.585 pmi, identity 0.94, last-only identity 0.84, order used (−0.058 when shuffled).
> The GPT-2 rows and the PRE-02 tilt arms' relative comparisons are unaffected in kind but PRE-02's baseline was v1.
 (2026-12-07, ~23:20, exploratory, development data only)

No architectural change. 400 items from the TinyStories v2 development split (validation 0-999), stories of >= 7
sentences, seed 1. Context = sentences 0..t-1; four candidate next sentences, all real story sentences:
TRUE (sentence t), LATER (same story, t+k, k >= 2), PAST (same story, an earlier sentence j < t-1: a restatement),
OTHER (another story's sentence starting with the same word). raw = log p(candidate | context);
pmi = raw - log p(candidate | no context). Tools: `v6/pre01.py`; `v6/pre01_ref.py` (GPT-2, evaluation tool only,
never feeds a Q-LM model). Scores per item: `runs/pre/pre01.jsonl`. No confirmation set was read.

Pairwise: share of items where TRUE scores above the distractor (chance 0.50); 4-way chance 0.25.

| model | 4-way raw / pmi | TRUE > LATER (progression) raw / pmi | TRUE > PAST (restatement) raw / pmi | TRUE > OTHER (story identity) raw / pmi |
|---|---|---|---|---|
| cr1-em (frozen reference) | 0.20 / 0.26 | 0.59 / 0.53 | 0.28 / 0.44 | 0.57 / 0.86 |
| dv3-ro100k-engine (story read, no state) | 0.20 / 0.27 | 0.60 / 0.53 | 0.28 / 0.44 | 0.59 / 0.85 |
| h2g2-rep4-gen (+ decoding no-repeat penalty) | 0.28 / 0.43 | 0.59 / 0.56 | 0.53 / 0.95 | 0.55 / 0.64 |
| GPT-2 small (reference) | 0.05 / 0.09 | 0.66 / 0.63 | 0.05 / 0.13 | 0.69 / 0.92 |
| GPT-2 medium (reference) | 0.13 / 0.23 | 0.74 / 0.65 | 0.13 / 0.33 | 0.79 / 0.96 |

Standard error about ±0.025 on each share. Length-normalised pmi for cr1-em gives the same picture (LATER 0.49, PAST 0.46, OTHER 0.77).

## Findings
1. **Story identity is learned.** With the prior removed, cr1-em picks the true sentence over another story's at 0.86
   (GPT-2 0.92-0.96). The model knows which story it is in.
2. **Progression is absent.** TRUE vs a later sentence of the same story: 0.53 pmi, chance. GPT-2 medium reaches
   0.65-0.74. This is the real "what happens next" gap: QLM represents the story's content, not its order of events.
   Neither the story read nor contextual state (dv3ro → cr1-em) moves it.
3. **Restatement preference is not QLM-specific.** Every likelihood model prefers an exact earlier sentence to the
   true next one, GPT-2 more strongly (0.05-0.33) than QLM (0.28-0.44). Copy mechanisms over the context reward
   repetition in teacher-forced scoring. So the loops in generation are not evidence of a QLM-only deficit; they are
   what any likelihood copy mechanism does without a notion of "this has already happened". The rep4 penalty fixes
   PAST (0.95) by construction and does not help progression. (Correction, see PRE-01C: rep4 does NOT cost story
   identity; h2g2's base stack is weaker on identity with or without it.)
4. So the distinction you drew holds and is now measured: QLM models **what the story is about** about as well as
   GPT-2 does after removing priors, and **what happens next** not at all.

## Consequence for PRE-02
The target is the LATER comparison: an intermediate prediction of the next event/state should raise TRUE > LATER
above 0.53, and an "already happened" state should raise TRUE > PAST without the rep penalty's cost to story identity.
PRE-01 is now the cheap gate for PRE-02 arms (400 items, about 1 minute per arm); generation reading confirms after.

# PRE-01C/E/F: validating the diagnostic (23:15-23:45)

Same 400 items. Per-word pmi (pmi divided by the candidate's word count, a unit common to QLM and GPT-2) and paired
differences (`v6/pre01_paired.py`; scores in `runs/pre/v/`). Context conditions: orig, shuf (prefix sentences
permuted), rev (reversed), last (most recent sentence only).

**Length normalisation.** cr1-em: LATER 0.48, PAST 0.45, OTHER 0.77 (pmi/w); the picture is unchanged.

**h2g2 with and without the REP4 decoding penalty (same checkpoint, same items):** LATER 0.56 / 0.56, PAST 0.95 / 0.50,
OTHER 0.64 / 0.65. REP4 changes only restatement.

**TRUE > LATER (progression), pmi, paired against orig:**

| model | orig | shuf | rev | last only |
|---|---|---|---|---|
| GPT-2 medium (reference) | 0.65 | 0.60 (−0.045 ± 0.014) | 0.55 (−0.100 ± 0.017) | **0.61** (−0.040 ± 0.025) |
| h2g2 (stack5, no rep) | 0.56 | 0.48 (−0.083 ± 0.030) | 0.47 (−0.090 ± 0.032) | 0.51 (−0.050 ± 0.020) |
| dv3-ro100k-engine | 0.53 | 0.52 (−0.015 ± 0.022) | | |
| cr1-em | 0.53 | 0.51 (−0.020 ± 0.022) | 0.48 (−0.045 ± 0.023) | **0.51** (−0.013 ± 0.027) |

**TRUE > OTHER (story identity):** GPT-2 medium 0.96 / shuf 0.91 / rev 0.89 / **last 0.85**; cr1-em 0.86 / 0.86 / 0.86 /
**last 0.57**.

## Findings
1. **GPT-2's advantage is mostly in the last sentence.** From the most recent sentence alone it reaches 0.61 on
   progression and 0.85 on story identity; cr1-em reaches 0.51 and 0.57. Most of the gap is not long-range memory or
   event order. It is how much the model extracts from the immediately preceding sentence: its representation of one
   sentence and what follows from it.
2. **Order over the whole story is a second, smaller component.** GPT-2 loses 0.045-0.10 when the prefix is shuffled
   or reversed, and so does the older h2g2 stack (−0.08 to −0.09). cr1-em and dv3ro do not use order (shuffling changes
   nothing, identity included: they read the story as a bag). The dv3 story read gained identity but lost order.
3. So the diagnostic measures temporal use, not only semantic compatibility: reversal hurts GPT-2 by 0.10.

# PRE-02: predicting the next sentence's representation (23:20-23:40)

`v6/pre02.py`. Nothing story-specific: a sentence vector z (normalised mean of 64-d content-word vectors from PPMI over
within-sentence co-occurrence on the training text, SVD), and a log-linear tilt of the frozen cr1-em next-word
distribution toward it, normalised at every position. β per arm fitted by likelihood of true next sentences on
training stories 15,000-15,149 (disjoint from the ridge slice 0-4,999). PRE-01 items, orig context.

| arm | information | fitted β | Δ bits/token (fit slice) | TRUE > LATER pmi | TRUE > PAST | TRUE > OTHER |
|---|---|---|---|---|---|---|
| A | baseline | 0 | 0 | 0.53 | 0.44 | 0.86 |
| B | lexical oracle (true next sentence's content words; leaks the answer, positive control) | 4 | −1.081 | 0.88 | 0.79 | 0.98 |
| C | latent oracle z(true next), 64 numbers | 4 | −0.333 | **0.71** | 0.61 | 0.95 |
| Crand | z of a random other-story sentence (capacity-matched control) | **0** | 0 | 0.53 | 0.44 | 0.86 |
| D | ridge prediction of z from [z(last), mean z(prefix), z(first)] | 1 | −0.008 | 0.53 | 0.45 | 0.87 |
| D2 | directional sentence transition: PPMI(content word in s_t-1 → content word in s_t) | 1 | **−0.079** | 0.55 | 0.47 | 0.88 |
| P | story-relative position: PPMI(content word, sentence index) | 1 | −0.009 | 0.54 | 0.45 | 0.86 |
| D2+P | both | 1 | −0.072 | 0.56 | 0.47 | 0.88 |

## Findings
1. **A compressed future representation would be enough.** 64 numbers about the true next sentence take progression
   to 0.71, above GPT-2 medium's 0.65, and the capacity-matched random control fits to zero. The readout can use a
   higher-level prediction.
2. **The learned predictors cannot produce it from the current representation.** The ridge prediction is as close to a
   later sentence as to the true next one (cosine 0.59 vs 0.60): it predicts the story's topic, not its next step.
   The directional transition D2 is a real likelihood gain from context alone (−0.079 bits/token on the fit slice,
   ten times D; to be confirmed on development text) but moves progression only to 0.55. Position adds nothing.
3. Together with PRE-01F: the missing ingredient is the representation of the preceding sentence. A bag of content
   words (D, D2) carries the topic; what follows from "she looked under her bed, but it wasn't there" depends on the
   sentence's structure (who did what to what, negation, outcome), which a bag discards. That is what contextual
   query/key composition and depth build in a transformer.

Not done in this window: the explanatory/procedural-text check of the same representation; perplexity on development
text (the bits above are on a training slice the base model was fitted on); blind generation (nothing has passed the
gate yet).

## Next (recommended)
ARCH-Q/K on the **last-sentence** condition. Target: cr1-em's last-only progression 0.51 → GPT-2's 0.61, and last-only
identity 0.57 → 0.85, then full-context progression. Start from what exists: GEN-004 (contextual query addressing),
BND-002 PQC (previous-sentence contextual query), the parked context-keys engine branch, and INT (second-order
interactions; a stacked second INT was negative for bits but was never measured on this diagnostic). Then ARCH-D: a
second pass whose query is the first pass's output, measured on the same gate.
