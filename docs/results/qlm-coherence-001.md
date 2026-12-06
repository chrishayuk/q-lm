# QLM-COHERENCE-001: the coherence horizon (baseline)

Status: EXPLORATORY, 2026-12-06. Development prompts only; no model was fitted or selected on this measure.

## Question

For how long does generated text stay coherent, and what breaks it first? Before another architectural expansion, the
coherence horizon tells us which failure limits stories today.

## Protocol

- Material: the GEN-003 fresh stories (prompts.tsv rows 25-48 plus the 7-prompt suite, seeds 301-302; T 0.8, top-p 0.9,
  in-sentence 6, cache cap 3), 62 per arm for FR-story-open, H2xL and H2xL+R: 186 stories, shuffled and unlabelled
  (`docs/stories/coherence-001/stories.txt`, key `key.json`, rng 20261206).
- Two independent AI readers (reader B in reverse order) marked, per story, the first generated sentence that breaks
  coherence given the prompt and earlier sentences, with its type: character, contradiction, loop, nonsense
  (ungrammatical or meaningless to a child reader), drift. Minor awkwardness is not a break.
- Horizon = coherent sentences before the first break (0 = the first generated sentence breaks).
- Caveat: the two readers shared a scratch file by accident; reader B saw reader A's verdicts for S001-S003 before
  noticing and states it did not use them; both rebuilt their files from their own rows. Both are AI agents, not humans.

## Results (`docs/stories/coherence-001/horizon.json`)

| arm | horizon (sentences), A / B | first sentence breaks, A / B | horizon (words), A / B |
|---|---|---|---|
| FR-story-open | 0.76 / 0.52 | 58% / 65% | 5.9 / 4.0 |
| H2xL | 1.15 / 0.76 | 42% / 53% | 10.3 / 6.1 |
| H2xL+R | 0.92 / 0.52 | 55% / 66% | 7.8 / 4.0 |

Agreement: same break sentence 78%, within one sentence 89%, correlation 0.71.

Paired against FR-story-open (same prompt and seed, readers averaged): H2xL +0.32 sentences (se 0.14; 23 better,
14 worse); H2xL+R +0.08 (se 0.17; 17 better, 18 worse). Whole-story coherent: 0 of 186 for both readers.

Break types (reader A / B, all arms): nonsense 137 / 127, character 38 / 48, drift 2 / 7, contradiction 3 / 3, loop 6 / 1.

## What it means

1. **The horizon is under one sentence.** Most stories break in their first generated sentence.
2. **The first failure is within the sentence.** About 70% of first breaks are nonsense (an ungrammatical or meaningless
   sentence), about 25% character errors; loops, contradictions and drift are rare. Cross-sentence state (binding,
   memory) cannot be the binding constraint while most stories never produce a well-formed second sentence.
3. **Predictive gains do not map one-to-one onto the horizon.** H2xL extends it modestly; H2xL+R, better in bits and
   in the overall blind preference, does not. Bits are necessary, not sufficient.
4. Priority for coherent generation: sentence well-formedness under sampling, then character consistency. Follow-ups:
   whether the nonsense comes from sampling the distribution's tail (decoding diagnostic, below), and which positions
   and constructions break sentences.

## Sentence-boundary information (`v6/coh_boundary.py`, `docs/tables/explore/coherence-boundary.json`)

Dev stories (dev lines 1000-2999, 25,865 tokens). Each token is classed by what earlier text in the story could tell:
a content word already in the sentence (within), a content word seen only in earlier sentences (cross), a new
content word, or a function token. Scored by the sentence model alone and with FR's story memory.

| class | share of tokens | bits: FR sentence model / + story memory | H2xL+R / + memory | share of bits (FR + memory) |
|---|---|---|---|---|
| within | 0.5% | 6.45 / 5.49 | 5.97 / 5.08 | 0.7% |
| cross | 13.5% | 7.55 / 5.04 | 7.40 / 4.94 | 16.8% |
| new | 27.3% | 6.82 / 6.88 | 6.51 / 6.59 | 46.1% |
| function | 58.7% | 2.55 / 2.52 | 2.37 / 2.35 | 36.4% |
| all | | 4.41 / 4.07 | 4.20 / 3.87 | |

The first three positions of later sentences: 4.89 bits by the sentence model, 4.43 with memory (all positions: 4.41 / 4.07).

What crosses the boundary:
- **The boundary loses repeated content.** 13.5% of tokens are content words seen only in earlier sentences, for
  example the character's name or the object. The sentence model pays 7.5 bits for each. Story memory recovers
  2.5 bits but still pays 5.0, a copy far from exact. H2xL+R's within-sentence gains barely touch this class
  (7.40 bits).
- **Sentence openings are the costliest positions**, and memory helps them most (−0.7 bits at position 0).
- **Function words and new content words** carry 82% of the bits, and memory cannot help either. In generation,
  these are where the sentence-internal nonsense comes from.

Implication: the horizon (most first breaks are within-sentence nonsense) and the bits agree. Within-sentence
well-formedness is the first constraint. Carrying entities across the boundary is the second: it is worth up to
~0.5 bits per token overall if copying were exact (13.5% × ~4 bits), and it underlies the character breaks (about 25%).
Training contextual computation on continuous multi-sentence text targets the second constraint, not the first.

## Follow-up: decoding diagnostic (QLM-COHERENCE-002, `docs/stories/coherence-002/`)

FR-story-open and H2xL+R at T 0.8 / top-p 0.9 (the GEN-003 stories) and at T 0.6 / top-p 0.8 (new; otherwise the same
policy, the native engine). Seed 301, 31 prompts each: 124 stories, shuffled and blind to two new AI readers (B in
reverse). Same protocol and types. Each reader had a private working directory, with no collision this time.

| arm | horizon (sentences), A / B | first sentence breaks, A / B |
|---|---|---|
| FR-story-open T0.8 | 0.48 / 0.48 | 71% / 68% |
| FR-story-open T0.6 | 1.35 / 1.13 | 32% / 45% |
| H2xL+R T0.8 | 0.58 / 0.39 | 61% / 71% |
| H2xL+R T0.6 | 1.45 / 0.94 | 39% / 48% |

Paired by prompt (readers averaged), in sentences:

| comparison | difference | se | stories better / worse |
|---|---|---|---|
| FR, T0.6 vs T0.8 | +0.76 | 0.26 | 19 / 4 |
| H2xL+R, T0.6 vs T0.8 | +0.71 | 0.24 | 15 / 5 |
| H2xL+R vs FR at T0.8 | +0.00 | 0.20 | |
| H2xL+R vs FR at T0.6 | −0.05 | 0.27 | |

Agreement: exact 85%, within one 94%. Under cooler decoding the nonsense share of first breaks falls, and loops
appear: 10–12 of 62 stories.

Reading:
1. **Decoding moves the horizon more than any architecture has so far.** About +0.7 sentences, roughly 2.5 times the
   horizon at T 0.8. A large part of the sentence-internal nonsense is sampled from the distribution's tail.
2. **The architectures do not differ in horizon** at either temperature, despite H2xL+R's 0.2 bits per token. The
   bits it gains are not where the first break happens.
3. Cooler decoding exposes the next failures: **character errors** (wrong-gender pronouns, intruding names; now the
   largest class for reader B) and **loops**. These are the cross-sentence failures that the boundary diagnostic and
   contextual binding address.
4. **The cost is later in the story.** By the automatic measures (`v6/storygen_score.py`; both seeds, 62 stories per arm),
   T 0.6 stories copy an earlier sentence in 31% (FR) / 22% (H2xL+R) of sentences, against 3% at T 0.8, and
   distinct-2 drops from 0.73 to 0.37 / 0.42. Cooler decoding buys a longer opening at the price of loops. H2xL+R
   loops less than FR at T 0.6 and keeps pronouns consistent more often (0.71 vs 0.65).
5. **Blocking copies trades loops for character errors (negative).** A generic soft penalty on completing an n-gram
   seen in an earlier sentence (`copy_block`, screening option in `v6/storygen.py`; n=4 penalty 4, n=3 penalty 3; T 0.6)
   removes copied sentences: 22-31% → 0%, and distinct-2 0.37-0.42 → 0.72-0.79. But **name intrusion rises from
   4-5% to 22-26%** and pronoun agreement falls from 0.65-0.71 to 0.53-0.59. J1 also worsens, 3.3-3.7 → 3.7-4.1 bits.
   Blocking "lily was ..." when it would repeat blocks the name, so the sampler reaches for another name. **Loops
   and entity reuse are one mechanism here.** The model has no separate state for "who the story is about", so
   suppressing repetition suppresses the character. This is a direct argument for an entity state that
   persists across sentences, and against fixing coherence in decoding.
6. Caveats: AI readers, 31 prompts, one seed; T 0.6 was chosen ad hoc, not tuned, and nothing was selected on it.

Recommendation for the 13 December stopping point:
- Treat decoding as part of the system. Tune it on development prompts by a horizon-style measure, with the confirm5
  seal kept.
- Report horizon at more than one temperature.
- Aim the remaining architectural time at character consistency: binding name and gender across sentences, and the
  cross-sentence content-copy class (13.5% of tokens).
