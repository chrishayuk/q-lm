# PRE-01: does QLM know what happens next? (2026-12-07, ~23:20, exploratory, development data only)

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
   PAST (0.95) by construction but costs story identity (0.86 → 0.64) and does not help progression.
4. So the distinction you drew holds and is now measured: QLM models **what the story is about** about as well as
   GPT-2 does after removing priors, and **what happens next** not at all.

## Consequence for PRE-02
The target is the LATER comparison: an intermediate prediction of the next event/state should raise TRUE > LATER
above 0.53, and an "already happened" state should raise TRUE > PAST without the rep penalty's cost to story identity.
PRE-01 is now the cheap gate for PRE-02 arms (400 items, about 1 minute per arm); generation reading confirms after.
