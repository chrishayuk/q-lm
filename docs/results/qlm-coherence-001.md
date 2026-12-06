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

## Follow-up: decoding diagnostic

PENDING
