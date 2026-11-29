# QLM-ATTENTION-LEARN-002: content against position in learned attention

**Status:** frozen 2026-11-29 ~23:10Z, before any run.

**Background:** ATTENTION-LEARN-001 (`docs/results/attention-learn-001.md`).
- At 10k on select, relevance learned against prediction from uniform scores 5.2659, against
  uniform's 5.3371 (L-U − U = −0.071, counts).
- Both of its starts learned nearly the same band biases (centred corr +0.998): a strong recency
  gradient.

**The question:** how much of the gain is position (distance weighting), and how much is content
(query-key relevance)?

## Arms (10k)

Everything is as in ATTENTION-LEARN-001: candidates are every earlier word, dense softmax with the
temperature absorbed, embeddings, values and eq1 fixed, the alternating rule (attention step, then
readout refit), up to 3 rounds chosen on dev 0-999, every early stop on dev 0-999, and strict
admissibility. Every arm starts from exactly uniform (M = 0, bb = 0) with the uniform checkpoint's
readout.

| arm | learned (others held at 0) | parameters |
|---|---|---|
| U | none (`ckpt/fblock-F1-10k-att-uniform`) | 0 |
| **P** | bb only: s = bb[band] | 4 |
| **C** | M only: s = q M k. eq1 carries no position, so this is content alone (including query-dependent offsets through eq1's constant component) | 289 |
| CP | M and bb, ATTENTION-LEARN-001's L-U (reused, round 3) | 293 |

## Readings

A difference counts if its 95% story-bootstrap interval excludes 0 and its size is at least 0.05.
- **P − U:** does learned distance weighting alone beat uniform?
- **C − U:** does learned content relevance alone beat uniform?
- **CP − P:** does content add beyond position? Counting means the addressing is genuinely
  content-dependent.
- **CP − C:** does position add beyond content?
- **Also reported:**
  - every contrast by position band;
  - the attention statistics (effective reads, entropy, largest weight, by band);
  - P's learned biases;
  - the share of CP's gain over U recovered by P, as (U − P)/(U − CP), descriptive.

**Not in scope:** content-dependent positional scoring (the next step), changes to eq1 capacity,
multiple channels, 100k. confirm5 stays sealed.

**Interpretation note** (on review, during the run; before any select result exists):
- **If CP − P does not count, content is not shown to be useless.** The interval is reported in
  full. A sub-threshold contribution may matter when the remaining gap to TF-ATT-4 is about 0.064.
- **The combined model is additive:** s = q M k + bb[band]. Content-dependent positional
  preference ("which distances are useful for this query") cannot be expressed. That is the next
  experiment.
- **An efficiency fact for later:** position-only attention can be computed exactly and
  incrementally from 4 per-band value sums and counts, updated as nodes cross band boundaries. The
  cost per step is constant in context length.
