# QLM-ATTENTION-GAP-001: why does one attention head get more from context than Q-LM's reads?

**Status:** frozen 2026-11-29 ~20:20Z, before any diagnostic or fit. The transformer's attention
export had been qualified; nothing else had run.

**The target, at 10k on select (dev 1000-2999):**
- Q-LM F1 with the matched refit: 5.4790.
- The one-head attention-only transformer (TF-ATT-1): 5.410 averaged over 3 seeds. Seed 1, whose
  attention is used here, scores 5.468.
- The 4-head version: 5.202.

**The question:** is the difference in *where* each model looks (addressing), in *how* the weights
are normalised, or in *what* it reads (values)?

## The transformer's attention

`transformer/attn_dump.py` rebuilds `data-ts/llama-L1-nomlp-H1-sel-10000-s1.pt` with eager
attention.
- **Qualification:** it reproduces the run's own per-token select dump within 1.1e-5 bits, at
  5.468028 both ways.
- It exports, for each predicted position, the attention over keys: START, the earlier words, and
  the current word. Output: `runs/attngap/att1-10k-s1.npz`.

**Alignment with Q-LM.** Predicting word t:
- Q-LM's base is the current word t − 1. Its candidates are words j ≤ t − 2.
- In the transformer these are keys 1..t − 1. Key 0 is START, and key t is the current word.

## (A) Diagnostics on select (no fitting)

For each position band (0-1, 2-4, 5-9, 10+):
- the transformer's attention mass on START, on the current word, and on the candidates;
- its entropy over the candidates (renormalised);
- Q-LM's reads and read mass;
- **agreement:** whether Q-LM's top read is the transformer's argmax candidate, and how much of
  the transformer's candidate mass falls on Q-LM's chosen nodes;
- the quantiles of Q-LM's scores s over candidates (train split).

## Fitted arms (10k; each gets the same readout refit as ROLE-001 and CONTEXT-001: FBLOCK's ML rule, early stopping on dev 0-999)

| arm | routes | question |
|---|---|---|
| K0 | Q-LM threshold (damped) | baseline. Reused from ROLE-001's K0, the same refit: 5.4790 |
| N-unit | Q-LM's nodes, weights s / Σ s (unit mass) | is the damping, the mass < 1, limiting? |
| N-soft | Q-LM's scores, dense softmax over every candidate, temperature τ | is positive top-4 selection limiting? |
| U-tf | the transformer's attention over the candidates, raw weights (mass as the head gives it) | with Q-LM's own values, does the head's addressing help? |
| U-tf-unit | the same, renormalised to unit mass over candidates | the head's addressing without its mass on START and self |
| U-tf-top4 | the head's top 4 candidates, raw weights | the head's addressing at Q-LM's budget |

**τ (fixed now, not tuned):** the pooled within-position standard deviation of Q-LM's candidate
scores on the training split. That is neither near-uniform nor near-hard.
- Softmax ignores a constant shift within a position, so the within-position spread is the only
  scale that matters.
- The scores are recovered exactly from the temperature-1 dense softmax: log w_j = s_j + c within
  a position.

## Readings

A difference counts if its 95% story-bootstrap interval excludes 0 and its size is at least 0.05.
Every arm is read against K0.
- **N-unit or N-soft counts** → normalisation or selection limits Q-LM.
- **U-tf counts** → the transformer's addressing finds more useful nodes for Q-LM's own values.
  How much of the gap to TF-ATT-1 seed 1 (5.468) it closes is reported.
  - If U-tf gets near seed 1's 5.468 → the gap is addressing.
  - If U-tf does not count → the head's advantage lies in what it reads and combines (values,
    projections), not where it looks.
- **U-tf-top4 against U-tf** → whether the head's benefit needs more than 4 reads.

**Not in scope:** learned query, key or value projections; multiple channels; 100k. Those come
next, depending on the answers. confirm5 stays sealed.

## Interpretation constraints (added on review during the run; the arms and rules are unchanged)

- **If the transformer's routes do not improve Q-LM, addressing is not shown to be irrelevant.**
  The head's addressing may depend on its jointly learned value space. The reading becomes "the
  head's addressing does not transfer to Q-LM's values".
- **Seed 1 (5.468) is only 0.011 better than K0**, so reaching it would be a weak test. The 3-seed
  mean of 5.410 is the development target.
- **Agreement baselines** (descriptive, computed from the saved attention, no fitting): top-1
  agreement and covered mass for recency addressing (the 4 most recent candidates, weighted
  equally) and for random addressing (4 uniform candidates, seed 0), by band, beside Q-LM's.

## Addendum B: matched selection (registered during the run, before any fitted result exists)

Read count, total weight and the candidate set are held fixed, and only *which* nodes fill the
slots changes. At every position, Q-LM's own threshold route supplies the slot count and the
weights, in rank order. The slots are then filled by:

| arm | slot filling | question |
|---|---|---|
| M-recency | the most recent candidates | does predictive recency beat Q-LM's learned addressing? |
| M-random | uniform random candidates (seed 0) | the floor |
| M-tf | the transformer head's highest-weighted candidates | does the head's choice of nodes help, at Q-LM's own count and weights? |

- Each arm gets the same readout refit.
- Readings against K0 use the same rule.
- M-tf − M-recency is reported too.
- If M-recency counts better than K0, Q-LM's learned addressing is worse than reading the most
  recent words.

## Revision 1 (20:3xZ, during the run): the warm start

**What went wrong.** The first fitted arm, N-unit, started its refit at 69.8 bits on dev 0-999 and
hit the 300-iteration cap at 8.1151, still improving. Its select score of 8.0957 is invalid. The
checkpoint's W has read-block weights sized for read mass of about 0.05. Unit-mass reads (and the
transformer's routes, with mass 0.3-0.6) are 15-40 times larger, so the warm start was far from any
fit. The run was stopped, and no other arm had been fitted.

**The fixed rule.** Every arm's refit starts from W0 with its read-block rows multiplied by
(mean training read norm of K0) / (mean training read norm of the arm). The rule is deterministic,
and does not depend on any outcome. For an arm with K0's own nodes and weights, the factor is 1.
Each arm records its factor and whether it converged. An arm that hits the iteration cap is
reported as unconverged and is not read.

K0 stays the reused ROLE-001 refit (factor 1).

**Refit outcome categories** (on review; the analysis is unchanged, and the outcomes are classified
from each refit's recorded stop message):
- **early stopping:** model selection on dev 0-999 ended the fit. This is selection, not
  mathematical convergence.
- **optimiser convergence:** L-BFGS-B reported CONVERGENCE.
- **iteration-budget exhaustion:** the 300-iteration cap was reached. Such an arm is not read.
- **numerical failure:** ABNORMAL termination, or non-finite values. Such an arm is not read.

The scripts' `converged` field means only "not budget-exhausted". The write-up uses these four
categories instead.

**Held in reserve, if the revised fits remain problematic:** feature-block normalisation (each
input block scaled by a fixed constant, with its decoder rows inversely scaled, so capacity is
unchanged), and a fresh readout initialisation as an independent control.

## Addendum C: separating density, positivity and weighting; self and START (registered before any C run, after reviewing the main arms' select scores)

**When it runs:** only after the main arms and addendum B report with intervals.

**C1, weighting × candidate set.** Q-LM's own scores; the same refit, with the revision 1 warm start:

| weighting | positive top-4 | all positive | all candidates |
|---|---|---|---|
| damped | K0 (5.4790) | CONTEXT-001 top-all, refit 5.4787 (reused) | — |
| unit-sum | N-unit | **C-unit-allpos** (new) | not applicable |
| softmax (τ = 0.0189) | **C-soft-top4** (new) | **C-soft-allpos** (new; control of the negatively scored candidates) | N-soft |

**C2, self and START** (on N-soft, the best Q-LM-only arm). Dense softmax at the same τ, with the
candidate set extended:

| arm | earlier words | self (the current word) | START |
|---|---|---|---|
| N-soft (control) | yes | no | no |
| C-self | yes | yes | no |
| C-start | yes | no | yes |
| C-both | yes | yes | yes |

**Scores, fixed now, with no new parameters.** Q-LM's own bilinear score is
s = (q_cur M) · k_node + bb[band(distance)], with distance = t − 1 − j for word j.
- **Self (the current word, word t − 1):** distance 0, which falls in band 0, the band of the
  immediately preceding word. Its value is the current word's own value row.
- **START:** treated as a node just before word 0, at distance t. It uses START's own addressing
  vector and value row.

The current word stays in the base state as before. Self adds a *context-weighted* copy of its
value to the read.

**Readings:** against N-soft for C2, and against the matched cell of the table for C1, with the
same rule. The engine needs a candidate-set option for self and START (a read slot for START, which
is not a node of the sentence). That is built and tested before C runs.

## Addendum D: score scale (registered before any C result; runs after C)

N-soft is dense softmax over Q-LM's own scores at τ0 = 0.0189. Addendum D tests whether the
dynamic range matters.

- **The sweep:** τ ∈ {τ0/4, τ0/2, 2τ0, 4τ0}. N-soft itself is the τ0 point.
- **Arms:** each with the same refit and the revision 1 warm start.
- **The choice:** τ is chosen on dev 0-999, ties to τ0.
- **On select:** only the chosen τ is scored on select, against N-soft. The rest of the curve is
  reported on dev 0-999 only.
- **Self / START:** if C2 shows that self or START counts, the sweep uses that candidate set, and
  its control is that C2 arm instead of N-soft.

**Reading:** the chosen τ minus τ0, with the same rule. If τ0 stays best, or the difference does not
count, the fixed rule is adequate.

**Later, in order, not yet designed:**
1. content-dependent distance scoring (position interacting with content, not an additive band
   bias);
2. key and query capacity;
3. independent channels at matched total width (Vaswani et al., Table 3: diversity against
   capacity);
4. predictive utility as the addressing objective.

**Addendum C implementation notes** (on review, before C runs):
- **C-soft-top4** is softmax at τ over Q-LM's *positive* top-4: the same nodes as N-unit, so it
  differs from N-unit only in weighting. An earlier draft of the script would have allowed
  negatively scored candidates; this was corrected before any run.
- **C-soft-allpos** is softmax over every positive candidate.
- Both recover the exact scores from the damped rule over the same set.
- **START is not a candidate at position 0.** There the current node is START itself and there are
  no words. This differs from a transformer, where the first position attends to the start token,
  and is a deliberately scoped choice.

**Addendum D refinements** (before any C or D result):
- **If more than one C2 candidate set counts against N-soft,** D uses the one with the best dev
  0-999 bits; ties go to the set with fewer additions.
- **A D result that does not count shows adequacy only over the tested range** (τ0/4 to 4τ0).
- **C starts only if B wrote a valid results file:** `docs/tables/attngap-10k-b.json`, newer than
  B's launch, with all three arms and their contrasts.

**Addendum D admissibility** (on review, while D runs): only fits that end by early stopping or by
optimiser convergence take part in the τ choice. If any alternative is budget-exhausted or fails
numerically, the choice is redone among the admissible ones under the same rule, and that is
reported. "τ0 is adequate" is conditional on the alternatives being admissible.

## Addendum E (registered during D, before D reports; runs after D)

Both arms use dense softmax over Q-LM's own candidate scores, at D's chosen τ (τ0 if D keeps it),
with the same refit and warm start. Both are read against N-soft at that τ.

| arm | weights | question |
|---|---|---|
| E-zero | softmax over every candidate, but only the positively scored candidates are read; the negatives keep their share of the normalisation and contribute zero value (read mass < 1) | is N-soft's gain over positive-only softmax redistribution of weight, or the content of the negatively scored words? |
| E-uniform | 1/n over every earlier word (the limit τ → ∞) | under dense normalisation, how much do Q-LM's relevance scores add over plain averaging of the context? |

**Exact scores** (needed for E-zero's sign):
- positives come from the damped rule over all positives (s_i = w_i (S + 1));
- the per-position constant of the temperature-1 softmax (log w_j = s_j + c) is fixed from any
  positive node, which gives every candidate's exact score.

**Readings (same rule):**
- **N-soft − E-zero counts (negative):** the negatively scored words carry useful content.
- **E-zero ≈ N-soft:** the gain was redistribution of weight.
- **E-uniform − N-soft counts (positive):** the relevance scores contribute under the new
  normalisation. If it does not count, most of the gain comes from aggregating context.
