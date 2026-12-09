# DRIFT-LOCALISE (2026-12-08 night): which part of QLM's state carries generation drift?

## Setup
- **Stories:** 73 fresh dev stories (dev lines 13000–13958, at least 7 sentences). The prompt is the first two true sentences.
- **Generation:** 3 free continuations of 4 sentences per story, from dv3c at T 0.7 with top-k 20, and 3 more with a repetition guard (a decoding control that masks any token completing a trigram already present).
- **Measure:** the loss, in bits per token, of the true sentence k (k = 3..7) under each context arm, and under the model with one story component switched off through the existing engine APIs (`with_story_params`, or the composition without the story read). No fitting and no new mechanism.
- **Statistics:** story-level paired bootstrap, 95% intervals. Code: `drift.py`, `analyze.py`; data: `drift.jsonl`; full tables: `analysis.txt`.

## Results

**A. Context arms.** Cost against true context, in bits per token, with k−3 generated sentences before the target:

| k (generated before) | FREE (all generated) | PROMPT (generated dropped) | original prompt + one generated local sentence | true document + generated local | generated document + true local |
|---|---|---|---|---|---|
| 4 (1) | +0.38 [0.29, 0.49] | +0.25 | +0.38 | +0.38 | 0 (equals true) |
| 5 (2) | +0.62 [0.47, 0.78] | +0.32 | +0.46 | +0.31 | +0.14 |
| 6 (3) | +1.04 [0.83, 1.27] | +0.39 | +0.65 | +0.37 | +0.39 |
| 7 (4) | **+1.47** [1.18, 1.83] | **+0.41** [0.30, 0.53] | +0.87 | +0.58 | +0.50 |

**B. Components.** Drift (FREE − TRUE) at k = 7 with one component off, each against its own true-context loss:

| component off | drift at k = 7 | change in drift | cost on true context |
|---|---|---|---|
| none (full model) | +1.47 | | |
| story read | +0.44 | **−1.03** [−1.27, −0.82] | +0.12 |
| content cache | +0.63 | **−0.84** [−1.11, −0.60] | +0.17 |
| trigger / signed | +1.13 | −0.34 [−0.44, −0.26] | +0.02 |
| opening operator | +1.47 | 0.00 | 0.00 |

**C. Repetition guard.** It removes repeated trigrams completely, and cuts drift at k = 7 from 1.47 to 1.07 (−0.40 [−0.66, −0.19]). But it invents more new names (0.34 against 0.22 per sentence at position 4).

**Free generations by position, sentences 1 → 4:**

| measure | sentence 1 | sentence 4 |
|---|---|---|
| trigrams copied from earlier text | 0.04 | 0.25 |
| topicality (content words found in the true story) | 0.37 | 0.29 |

## Findings
1. **QLM is better off ignoring its own generated sentences.** Dropping them entirely (PROMPT) costs only +0.41 at k = 7, against +1.47 with them. That is, generated context is worse than no context at all (FREE − PROMPT = +1.06 [+0.78, +1.36]).
2. **The drift travels mainly through the story-level memory that reads earlier sentences: the story read, then the content cache.**
   - With the story read off, drift at k = 7 falls by 70%, while true-context loss rises by only 0.12.
   - So the story read buys little with true context but transmits generated errors strongly. The content cache behaves similarly, which agrees with COPY-ABLATE, where the cache drives repetition loops.
   - The sentence-opening operator plays no part.
3. **Both the document and the local sentence matter, and they interact.**
   - At k = 7, a generated local sentence alone costs +0.58 and a generated document alone +0.50; both together cost +1.47.
   - That is more than their sum: errors compound once both the document and the local sentence are generated.
4. **Repetition explains part of the drift, not all of it.** The guard removes about a quarter of the drift at k = 7.

## Implication
The result supports protecting the story-level state from the model's own output:
- The anchored arm (the prompt's state only) already beats free generation by about 1 bit per token at k = 7.
- The next test is selective admission: let generated sentences into the story read and the cache only through a filter, with the anchored and free arms as its bounds.
- This uses existing mechanisms, configured differently during generation; it needs no story planner.

## Caveats
- Loss of the true sentence also penalises valid alternative trajectories; it is a proxy, not a judgement of coherence.
- This dev slice is harder for the base model (true-context loss 4.0–4.35 bits per token).
- The component switch-offs change the model, which was fitted with every component on. The "change in drift" column compares each variant with its own true-context loss.
