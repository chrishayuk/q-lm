# MID-GROUND-001: first development results (v0, 2026-12-03; EXPLORATORY, not frozen)

Script `mid/ground001.py`, data `tables/ground001/dev-v0.json` (540 fits: 9 arms, 6 nested sizes, 10 seeds). Base frozen:
`ckpt/ctx100k-H1@3+K4@3` (id 545f26729eae…, every array hash verified; itself labelled exploratory in its provenance), run through `qlm.so` b9ec9fad….
Comparison base `ckpt/day-100k-BC-pen` (id a6ebad5b481a…, verified).

## Built so far

One-operation stories (add, mul, absdiff, max2, rem). mul, absdiff, max2 and rem run as programs acquired by their own learners; add is the engine's
ADD. The learner sees a story and its answer; the operation and operands are latent. One log-linear layer, L2 0.1, one value for every arm and size, not tuned.

**Supplied:** number words to integers, which tokens are numbers, the executables, the candidate interface (one operation, two different quantities),
and, in `match` arms, counts of words shared with the question (weights learned). **Not built:** two-operation composition, entity
ownership as a separate measure, answer generation in words, misleading-cue templates, G4.

## End-to-end exact answers (mean over 10 seeds; 300 stories per split)

Unseen templates (3 of each operation's 9 held out, redrawn per seed):

| arm | 10 | 25 | 50 | 100 | 250 | 1,000 |
|---|---|---|---|---|---|---|
| floor (no features) | 0.19 | 0.18 | 0.16 | 0.18 | 0.22 | 0.24 |
| words | 0.31 | 0.34 | 0.36 | 0.37 | 0.35 | 0.33 |
| words + match | 0.33 | 0.37 | 0.38 | 0.39 | 0.40 | 0.39 |
| shuffled base + match | 0.19 | 0.18 | 0.23 | 0.26 | 0.31 | 0.33 |
| **base (H1+K4) + match** | 0.27 | 0.36 | 0.42 | 0.51 | 0.57 | 0.61 |
| old base (BC) + match | 0.27 | 0.36 | 0.42 | 0.50 | 0.58 | 0.58 |
| **word embeddings only + match** | 0.27 | 0.30 | 0.41 | 0.53 | **0.66** | **0.67** |

Familiar templates (fresh stories; unseen quantities; unseen names and objects): words reach 0.94 to 0.95 at 100 examples and 0.98 to 0.99 at 250
and above; base + match 0.93 to 0.94 and 0.99 to 1.00. Base + match is at or below words + match at 10 to 100 examples on these splits.

## What this shows

- **Pre-trained representations help on unseen templates from 100 examples:** base + match over words + match +0.12, +0.17, +0.22 at 100, 250, 1,000
  (9, 10, 10 of 10 seeds); over the shuffled base +0.25 to +0.28 (10 of 10).
- **No advantage at 10 to 25 examples, the hoped-for region:** -0.07 and -0.01 against words + match; +0.04 at 50 (7 of 10). On familiar templates the base
  adds nothing over words.
- **The context and role machinery adds nothing visible here.** H1+K4 equals the older base (differences within 0.03). Word embeddings alone, no
  context, do as well at 50 and 100 and better at 250 and 1,000 (+0.09, +0.06, better in 8 of 10). So the benefit comes from word similarity.
  (The fixed penalty was a possible cause; see the cross-validated run below: it is not.)
- **Operand binding is nearly solved and operation selection is not:** on unseen templates with base + match at 1,000, binding 1.00, selection 0.57; given the true
  operation 0.99 is right. Selection fails on unfamiliar wording. This ease of binding is partly the `match` interface and simple distractors.

## The penalty chosen per arm (cross-validated; `mid/ground001_cv.py`, `tables/ground001/dev-cv.json`, 300 fits, 2026-12-03)

Chosen per arm, size and seed by leaving whole templates out inside the n training examples (no extra labels), grid 0.01 to 30, ties to the larger.
Unseen templates, mean of 10 seeds:

| arm | 10 | 25 | 50 | 100 | 250 | 1,000 |
|---|---|---|---|---|---|---|
| words + match | 0.34 | 0.37 | 0.41 | 0.39 | 0.40 | 0.39 |
| shuffled base + match | 0.18 | 0.19 | 0.22 | 0.25 | 0.31 | 0.34 |
| base (H1+K4) + match | 0.27 | 0.36 | 0.41 | 0.50 | 0.55 | 0.60 |
| old base + match | 0.27 | 0.36 | 0.42 | 0.50 | 0.56 | 0.57 |
| **embeddings only + match** | 0.28 | 0.31 | 0.40 | 0.53 | **0.65** | **0.69** |

- **Nothing changes.** The contextual base minus embeddings is -0.10 at 250 and -0.09 at 1,000 (better in 2 of 10 seeds each); +0.05 at 25 (9 of 10). So the fixed penalty is
  not the reason contextual states do no better. One penalty per arm still covers features of different kinds; a separate one for each is untested.
- Against words + match, embeddings gain +0.14, +0.25, +0.29 at 100, 250, 1,000. At 10 to 50 examples no pre-trained arm is reliably above words.
- **Weak instrument:** the chosen penalty varies widely between seeds; 77 of 300 choices are the largest on the grid (30) and 63 the smallest; 124 of 300 had tied best scores, broken to the larger
  penalty, 39 of them at 30. The median spread of cross-validated scores across the grid is 0.08. An earlier run of this script crashed (a fold with
  no distractors divided by zero) after 90 fits, with a grid to 3; it is not used.

## Limits

Templates (45) were written by the harness author: effective sample size is templates, not stories, and seeds share them. One penalty. Seeds differ in data and held-out
templates, so spread is not a sampling interval. One base family. Not general language understanding.

## Next

Misleading cues; ownership and two-operation stories; **independently authored problems (G4)**; then freeze.
