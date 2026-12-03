# MID-GROUND-001: connecting the frozen TinyStories base to acquired operations (design, DRAFT 2026-12-03; nothing built)

## Question

Can a learner find, from stories and answers, which acquired operation a story calls for, which quantities it applies to, and who owns them,
using the representations of a frozen Q-LM base and no word-to-operation rules?

## What the base gives (checked)

- 8,525-word vocabulary; the 346,098 training sentences contain two 2,047, three 1,240, ten 116, four 150, five 102, six 55, seven 26, eight 35, nine 22, zero 67,
  `total` 2, `altogether` 0,  Digits: 3 (425), 10 (19), 20 (8), others under 8.
- **So the base has almost no evidence about quantities above five, or about operation words.** Good grounding of these words cannot come from the
  base alone; any success on them is learned from the grounding examples, and must be measured as that.
- Checkpoints: `ckpt/`, immutable (vocab, embeddings, addressing, readout); which one is the frozen base is undecided.

## Separately measured

| stage | supplied | learned | measure |
|---|---|---|---|
| number reading | the token-to-integer list (zero to twenty, declared) | | exactness; kept outside the claim |
| operation selection | library of acquired capabilities, no names shown | which capability a story needs | against random, majority, and bag-of-words controls |
| operand binding | quantities' positions | which quantities, in which order | exact, including stories where order matters |
| entity grounding | | which quantity belongs to whom | stories with distractor quantities and owners |
| composition | COMPOSE-001's mechanism | two-operation stories | exact |
| answer generation | | stating the number in words | exact, separate from the computed value |

Full accuracy is reported next to each stage with the others supplied (oracle), so a failure is attributable.

## Learner and controls

- Learner: allowed mechanisms only (explicit bilinear or log-linear scores, counts, retrieval; no neural networks, no backprop through the base). Candidate
  (operation, binding) pairs are executed on the training stories; those giving the right answers are the only supervision.
- Arms: base representations; **shuffled-base** (same vectors, words permuted); **word counts only** (no base); operation oracle; binding oracle;
  fixed-rule keyword baseline (comparator only). If word counts match the base, the base adds nothing, and that is reported.
- Operations: the acquired programs (mul, absdiff, max2, rem …), each executed by the native executor, not recomputed.

## Stories

Templates are held out, not only numbers: training and test stories share no template, and lexical cues (more, left, each) are made to disagree with the operation
in a declared share of test stories. Names, objects and numbers are drawn from the base vocabulary, with numbers from an unseen range in one test split.
Splits: new numbers, new names, new templates, counter-cue, two-operation. **confirm5 and the other sealed data are not used.**

## Decisions (user, 2026-12-03)

1. Primary frozen base `ckpt/ctx100k-H1@3+K4@3`; `day-100k-BC-pen` for comparison; later bases repeat it. Controls: no base, shuffled base, words.
2. The number-word mapping is supplied and declared; no operation, operand-order or ownership rule is.
3. Synthetic training stories are approved; held-out templates; levels G1 to G4 (G4 independently authored before any stronger claim).
4. Nested sizes 10, 25, 50, 100, 250, 1,000.

Vocabulary limit found: `altogether`, thirteen, fourteen, seventeen, eighteen, nineteen are not in the base vocabulary; not used.
