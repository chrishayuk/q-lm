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
  Contextual states are higher-dimensional under one penalty, so fit may explain part.
- **Operand binding is nearly solved and operation selection is not:** on unseen templates with base + match at 1,000, binding 1.00, selection 0.57; given the true
  operation 0.99 is right. Selection fails on unfamiliar wording. This ease of binding is partly the `match` interface and simple distractors.

## Limits

Templates (45) were written by the harness author: effective sample size is templates, not stories, and seeds share them. One penalty. Seeds differ in data and held-out
templates, so spread is not a sampling interval. One base family. Not general language understanding.

## Next

Misleading cues; ownership and two-operation stories; **independently authored problems (G4)**; a penalty chosen on separate development templates for every arm
(so the context question is fair); then freeze.
