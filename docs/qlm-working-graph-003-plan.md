# QLM-WORKING-GRAPH-003 plan: conjunctions, a first graph-native FFN

Written before any code. It follows WORKING-GRAPH-002.

## What 002 showed

- **Values decide what enters the graph.** Word-valued writes gain
  nothing. Successor-valued writes carry the stage-1 readout's information.
- **Identity decoding works; learned context-free decoding does not.** A
  decoder that predicts each written value's own value (R-id) recovers the
  gain. One that learns P(y | v) gains nothing, and its learning curve at
  100,000 sentences is flat from 391 to 5,685 decoder stories.
- **In the full refit,** writing then decoding by identity keeps 0.0157
  of the readout's 0.0181 on the select split at 10,000 sentences (pruning
  costs 0.0024). It is essentially the readout, now as a reusable feature.
- **Composition is still not shown.** <filled in when 002's 100,000 pass 2
  is read>

## The question

Can an operation construct a feature that did not exist before, from two
features on the current node, such that:
- the new feature predicts what neither feature predicts alone; and
- a later operation that addresses through it gains further?

The second is the milestone: a constructed representation whose value
shows only in subsequent computation.

## The operation: a conjunction

At the current node, after the addressing passes, a conjunction (u, v)
writes a new type j1 whose values are pairs:
- u is a feature type of the current node: w, c, ps or ss;
- v is a written type (p1, the retrieved successors) or its class image
  cls(p1), which maps each retrieved word to its class (fewer, denser
  values);
- the weight of (a, b) is w_u(a) · w_v(b), with the write's usual bounds:
  scaled to a total of at most 1, the top 16, each at least 0.01, and the
  discarded mass recorded.

**Decoding j1, learned with backoff** (by counting, no gradient):
- P(y | a, b) = (C(a, b, y) + BETA · P(y | b)) / (N(a, b) + BETA), backing
  off to the learned P(y | b) and from there to the unigram, as in 002.
- Kept beside the identity pathway, not instead of it. EM weighs the
  pathways per position bucket.

**Addressing through j1 (arm D).** A later pass (j1, k, succ) uses
conjunction values as queries. Its lift table, over (pair, key value),
is counted on the lift stories like any other.

## Arms (selection stories as in 002; 10,000 and 100,000 sentences)

| arm | what |
|---|---|
| A | R-id with its selected pass (identity graph): the base |
| BC | A + the best conjunction (u, v) involving a retrieved value, written and decoded |
| D | BC + the best later pass that addresses through j1 |
| D-ctrl | A + the best later pass of the same form but addressing through p1 directly (no conjunction): what a second pass gives without the constructed feature |
| D-ctrl-j | BC + the best later pass addressing through p1 directly, with the conjunction still decoded (revision 1, before results): D against it isolates computing with the constructed feature from merely having it as a predictor |
| E | A + the best conjunction of original features only (u, v both in w, c, ps, ss): richer statistics with no computed value |

B (decoded only) and C (written) are numerically one arm. A written
feature changes nothing until something reads it, so the difference
between writing and not writing is D against BC.

## Criteria

- **The conjunction adds:** BC below A by at least 0.003, and below E by
  at least 0.003 (combining with retrieved values, not just richer
  statistics).
- **Construction is used later (the milestone):** D below BC by at least
  0.003, and below D-ctrl and D-ctrl-j by at least 0.003. The strongest
  form: a conjunction that gains little through the decoder (BC near A)
  but makes D gain.
- **Full refit:** any arm that passes is then scored in `composite.py` on
  the select split, at 10,000 sentences.
- **confirm4 stays untouched** until the architecture to be confirmed is
  chosen.

## Data

As in 002:
- lifts on stories 0 to 299;
- decoder counts on the remaining stories of the first 90%;
- the frozen full model's probabilities on `data-ts-sel`, rows 1,000 to
  1,999 to fit and 2,000 to 2,999 to score.

At 10,000 sentences the conjunction's counts will be sparse (391 decoder
stories), so the result at 100,000 is the one weighed.

**Every pass is decoded.** If A has more than one addressing pass, each
pass's write is its own identity component. The conjunctions take the last
pass's write as their retrieved input.

## Not in this experiment

- Variable-level operations (X to X learned rather than supplied), and a
  transformation language: later.
- Conjunctions of more than two features, and conjunctions of written
  features with each other.
- Pruning changes: the bounds stay as registered.

## Revision 2 (after the 10,000 result, before any 100,000 result)

**10,000 sentences** (`docs/tables/wg-003-conj-10k.txt`; A = (w, w, succ),
4.6061):
- **BC** = (c, p1) gains 0.0039 over A. It is the first learned decoder
  that uses a retrieved feature at all.
- **E** = (c, ss) gains 0.0055 over A, so "BC below E" fails, by 0.0017.
- **D** gains 0.0001 over BC, so the milestone fails at 10,000. Its lift
  table, (j1, w), has 501,114 pairs counted on 300 stories.

**At 100,000 sentences:**
- **A is (w, c, succ),** the operation selected there at pass 1 (WG-002).
  If WG-002's pass 2 at 100,000 keeps a second pass, A is rerun with it.
- **Nested lift samples for D.** The decoder gets 5,685 stories but the
  lifts only 300, so a failing D could be lift data rather than the
  conjunction representation.
  - Lifts from the first 300, 1,000 and 2,500 stories (`LIFT_STORIES`).
  - The decoder stories are fixed at stories 2,500 to 5,984 for all three
    (`DEC_FROM=2500`), disjoint from every lift sample.
  - Read as: D's gain over BC rising with lift stories means lift data; a
    flat gain means the representation.

## Revision 3 (before any 100,000 result)

**Isolating the second pass.** In revision 2's nested runs, `LIFT_STORIES`
changes the first pass too, and so the inputs to the conjunction. Those
runs stay as an end-to-end scaling test. A further control isolates the
second pass, with the conjunction fixed (`FIX_CONJ`) and the decoder
stories fixed at 2,500 onward:

| run | first-pass lifts | second-pass lifts (`LIFT2_STORIES`) |
|---|---:|---:|
| fixed baseline | 300 | 300 |
| second-pass scaling | 300 | 1,000 |
| second-pass scaling | 300 | 2,500 |
| whole architecture | 2,500 | 2,500 |

It is run if revision 2 shows D gaining with lift data, to establish the
cause, or alongside the next design if it does not.

**Next design if lifts are flat: factorised addressing.** Instead of a
lift for every (pair, key) triple, L((a, b), k), the second pass shares
evidence across the constituents. It uses L(a, k) and L(b, k), with an
interaction correction only where a triple has enough trials. This is
parameter sharing by counting, and it comes before any transformation
language.

**Factorised addressing, the form to be planned in detail when it is
used.**
- **Score in log-lift space:** S(a, b, k) = f(a, k) + g(b, k) + h(a, b, k).
  - f and g are the constituents' log-lifts, counted as now.
  - h is an interaction correction, shrunk towards 0 by the triple's own
    trials, so it is non-zero only where the evidence supports it.
- **Calibration before use:** the summed score is converted back to an
  addressing weight through a calibration counted on the lift stories (a
  monotone map from S to observed hit rate). Adding f and g directly would
  double-count evidence when a and b are correlated, as a current word and
  its retrieved successor usually are.
- **What it adds beyond storage:** a pair never seen in the lift stories
  still gets a score from its constituents. The test includes the gain on
  scoring positions whose pair was unseen in the lift stories, reported
  separately.

## Revision 4 (after BC passed at 100,000, before any decomposition is computed)

**Is BC transformation or gated copying?** (w, p1) passes at 100,000:
- it gains 0.0129 over A, with E at 0.0063;
- it passes in all four configurations.

But P(y | current word, retrieved successor) could be mostly a
context-dependent copy gate. Two measurements, on the same selection
rows, at 100,000 (300 lift stories, 5,685 decoder stories), with no new
selection.

**1. Decomposition of BC's gain over A,** by the next token's relation to
the retrieved values (p1 on the current node):

| group | definition |
|---|---|
| top | the next token is p1's highest-weighted value |
| other | the next token is a lower-weighted p1 value |
| absent | p1 has values, none of them the next token |
| none | p1 is empty (or the story's first token) |

For each group: tokens, mean bits gained (A against A + BC, with each
arm's fitted weights), and share of the total gain.
- Gains in "absent" do not by themselves show transformation: they can
  come from suppressing a wrong copy.

**2. A learned copy-gate control.**
- G(y) = g(a) · Σ_b w_b [y = b] + (1 − g(a) · Σ_b w_b) · p_uni(y), where
  g(a) is the copy rate given the current word a (gate-w) or its class
  (gate-c), counted on the decoder stories and smoothed towards the global
  rate.
- A + gate-w and A + gate-c are scored against A + BC.
- **Read as:** BC beats the better gate by at least 0.003, especially
  outside "top", means more than gated copying. Otherwise, BC is learned
  copying (still kept, as a component).

**The capabilities, kept apart in the write-up:**
- retrieve: positive;
- preserve: positive;
- contextually interpret: positive on selection stories;
- transform into new representations: unresolved;
- exploit them in later computation: D, under test.

**Generation track (planned, not run).** When D's result settles what is
integrated:
- the kept components go into `composite.py` with full distributions
  (the generator's parity check is extended to them);
- stories are generated from openings not in the training data;
- they are scored on character persistence, pronoun consistency, the
  grammaticality proxy and blind reading (WORKING-GRAPH-001 revision 1).
