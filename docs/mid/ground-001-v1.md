# MID-GROUND-001 v1: two operations, misleading cues, ownership, authored stories (development, exploratory, 2026-12-03)

**The learner was not frozen and G4 was not opened. On independently written stories it answers about 0.26 to 0.44 of one-operation and 0.10 to 0.22 of
two-operation stories. The advantage of pre-trained embeddings seen on templates does not carry over to them when trained on templates.**

`mid/ground002.py`: candidates are op(i,j), op2(op1(i,j),k) or op2(k,op1(i,j)), each executed on the acquired programs; one log-linear layer, answers only, penalty
fixed at 0.1 (not tuned). `rem` is the only order-sensitive operation, tested with its operands in either story order and in both places of a composition.

## Templates (5 seeds, 300 tests per split, 1,000 training stories, exact answers)

| split | words | shuffled | base | embeddings | emb+base | emb+words | embeddings, told the expression |
|---|---|---|---|---|---|---|---|
| one op, familiar templates | 0.99 | 0.98 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 |
| one op, unseen templates | 0.48 | 0.43 | 0.56 | **0.71** | 0.59 | 0.58 | 0.68 |
| misleading cues, unseen templates | **0.64** | 0.38 | 0.57 | 0.59 | 0.59 | 0.62 | 0.58 |
| two ops, familiar clauses | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| two ops, familiar clauses, **unseen pair of operations** | 1.00 | 0.98 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 |
| two ops, **unseen clauses** | 0.19 | 0.20 | 0.30 | **0.34** | 0.30 | 0.30 | 0.34 |
| unseen clauses and unseen pair | 0.17 | 0.16 | 0.30 | 0.31 | 0.29 | 0.34 | 0.33 |
| third quantity first (rem), unseen clause | 0.19 | 0.15 | 0.11 | 0.29 | 0.18 | 0.20 | 0.28 |

- **Compositions recombine.** With familiar clauses, pairs of operations never seen together in training are answered at 0.98 to 1.00, in every
  arm including shuffled, so this is the additive form of the learner, not the base.
- **Unseen wording is the failure.** With the operations supplied, binding is 0.97 to 0.99 on unseen one-operation templates and 0.83 to 0.89 on two-operation clauses;
  the operation itself is right for 0.50 to 0.56 of each step (embeddings). Number of operations: 0.78.
- **Answers alone are enough supervision on templates:** telling the embeddings learner the expression adds nothing at 1,000 and little at 250.
- **Putting representations together did not help.** Embeddings plus contextual states, on unseen one-operation templates: −0.12 against embeddings alone (0 of 5 seeds better).
  This is one shared penalty over concatenated features, so it does not test learned choice between representations.
- **Misleading cues:** words is best (embeddings −0.05, better in 2 of 5). Embeddings is 0.12 lower here than on ordinary unseen templates.
- Ownership distractors (same thing, other owner) do no visible harm on unseen one-operation templates to embeddings (0.74 against 0.71 with none); words
  falls to 0.31 from 0.50.

## Authored stories (development set, 300, a fresh agent; not G4)

`data/mid/dev-authored/` (not in git; items.jsonl sha256 10a1fd0e…; 150 one-operation, 150 two-operation over all 25 pairs). The author read only the G4
brief and the vocabulary. Commissioned after the G4 audit report; its shares come from the request to its author. No blind second solver. The brief is the same as G4's, so it is
likely close to G4 in style; author and auditor are Claude models. Candidates giving the right answer by chance: 0.094 (average over both kinds).
Templates: 1,000. Authored: five folds. Mean of 5 seeds; the seeds share the 300 stories.

| arm | one op: templates only | authored 240 | both | two ops: templates only | authored 240 | both |
|---|---|---|---|---|---|---|
| words | **0.38** | 0.22 | 0.41 | 0.11 | 0.14 | 0.20 |
| shuffled base | 0.23 | 0.23 | 0.29 | 0.10 | 0.09 | 0.12 |
| base (H1+K4) | 0.24 | 0.32 | 0.31 | 0.11 | 0.15 | **0.22** |
| embeddings | 0.26 | 0.31 | 0.33 | 0.13 | 0.14 | 0.17 |
| emb+base | 0.24 | 0.32 | 0.32 | 0.13 | 0.13 | 0.20 |
| emb+words | 0.34 | 0.27 | **0.44** | 0.12 | 0.16 | 0.21 |
| embeddings, told the expression | 0.27 | 0.38 | 0.36 | 0.12 | 0.18 | 0.20 |

- **The template ranking does not transfer.** Trained on templates, words beats embeddings by 0.12 on one-operation stories (embeddings better in 0 of 5). The claim "embeddings
  transfer semantic knowledge to grounding from 100 examples" holds on templates written by the learner's author, and **is not supported by these stories**.
- **Trained on authored stories only (240), embeddings beats words on one-operation stories by 0.09 (5 of 5),** and words is no better than shuffled states.
- **Context against embeddings:** on two-operation stories with both training sources, base is +0.05 (4 of 5); on one-operation −0.02 (1 of 5). The only sign in favour of
  context so far, small, among many contrasts, on a shared 300-item pool; not a finding.
- **Right answers overstate right expressions:** two-operation expressions are exact for 0.02 to 0.12, so about half or more of the right two-operation answers are
  coincidences or equivalent expressions.
- **Here weak supervision does cost something:** told the expression, +0.08 (one op) and +0.05 (two op) with 240 authored stories (5 of 5 seeds).
- **Number of operations is right for 0.78**, nearly a constant near what the count of quantities gives, so it is not evidence of understanding.

## What follows

1. The bottleneck is variety of wording, not the number of examples or the penalty: 1,000 template stories use few distinct clauses.
2. **Do not open G4 yet.** A frozen version of this learner would probably score close to the authored figures; spending the one sealed evaluation on that buys little.
   Opening would need a learner that at least doubles the two-operation result on fresh authored stories, or a decision to report it as the baseline.
3. Training on authored-style stories is a real option but the training and G4 authors would be the same kind of model with the same brief: declare it as its own arm.
4. Answer generation was not measured. Computed values above twenty are not generally sayable from the supplied list.
   `sub` and division were not added, because G4's operations are fixed.

## Public word problems: coverage (`mid/public_coverage.py`; counts only, nothing solved)

Words are lower-cased and matched to the base's 8,525 entries; digits count as sayable if the supplied list has the number. No problem is dropped silently.

| set | problems | all words known | all numbers sayable | both | exactly one unknown word type |
|---|---|---|---|---|---|
| SVAMP | 1,000 | 389 | 226 | **93** | 379 |
| ASDiv | 2,305 | 548 | 820 | **213** | 691 |
| GSM8K test | 1,319 | 125 | 287 | **38** | 230 |

Unknown words are 4.4%, 6.5% and 8.1% of tokens (frequent ones: per, altogether, initially, ratio, packs, percent signs). The numbers are a supplied-list limit, not a property of the
base: a declared way to place an unlisted number as its own token would raise the numbers column, and has not been chosen. Operations outside our five (division, fractions) are not yet excluded,
so "both" is an upper bound on what could be attempted. GSM8K's is too small to report as a score.
