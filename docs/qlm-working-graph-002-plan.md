# QLM-WORKING-GRAPH-002 plan: a decoder over the accumulated graph state

Written before any code. It follows WORKING-GRAPH-001 (stage 1 and
revision 2).

## What 001 showed

- Selected against the full model, one operation adds to it: (w, w), the
  current word addressing earlier occurrences. On the select split at
  10,000 sentences it gives 4.5716 against B3 + D's 4.5897 (−0.018), mostly
  at sentence starts. Not yet confirmed.
- No second pass helped. The graph predicts from its last pass only (what
  followed the nodes that pass addressed), so a second pass replaces the
  first's prediction. Every surviving two-pass composition was a single
  operation in disguise.
- Writes were made, but nothing except later addressing ever read them.

## The question

If the next token is predicted from everything accumulated on the current
node, written features included, do successive operations add to one
another? An intermediate result no longer has to be a good prediction by
itself. It only has to carry information the decoder can use.

## The decoder

At position t, the current node (the last token) carries, after all passes:
- the original features: w, c, ps, ss;
- each pass's written result p1 to pP: the words retrieved by that pass,
  weighted (absolute strength, with discarded mass).

The decoder learns, by counting on training stories, what each feature
predicts:
- **Per feature type τ and value v:** P_τ(y | v), the next token's
  distribution among positions whose current node holds v, weighted by
  v's feature weight; additive smoothing (β = 1) towards the unigram.
- **Per type:** P_τ(y) = Σ_v w_v P_τ(y | v) + (1 − Σ_v w_v) p_uni(y). Weak
  or discarded evidence falls back to the unigram, so uncertainty is not
  sharpened.
- **Output:** Σ_τ λ_{τ,b} P_τ(y), with weights per type and position bucket
  fitted by EM.

This is a learned output projection with no gradient: counts and EM.
P(y | p1 = "dog") is learned from data. It is not assumed to be the
successor of the retrieved "dog" occurrence, which is what the stage-1
readout assumed.

**Data, all training stories, disjoint (sizes verified, revision 1):**
- at 10,000 sentences the first 90% holds 692 stories (691 complete,
  13.0 sentences each), so the 300 + 600 first planned do not fit;
- lifts: stories 0 to 299 (as in 001, so W stays comparable);
- decoder counts: stories 300 to 690, the remaining 391 complete stories;
- decoder weights (λ) and candidate scoring: `data-ts-sel`, as in 001
  revision 2. Rows 1,000 to 1,999 fit the weights, and the decoder is then
  mixed with the frozen full model by bucketed EM on the same rows. Rows
  2,000 to 2,999 score.

## Credit assignment

- **Greedy, pass by pass,** against the full model, by the gain of the
  decoder (with every pass's features) mixed with the full model.
- A pass is kept if it lowers the scoring-story bits by at least 0.001, so
  a pass earns credit for what it adds to the decoded state, not for its
  own retrieval.
- Candidates: as in 001, every (q, k) over original and written types.
- **The shared walk stays exact:** a candidate's write is read only by the
  decoder's candidate-specific term, so all candidates still run in one
  walk. The parity check is extended to the decoder (and kept for the
  written-feature paths).

## Arms (select split, 10,000 sentences, full joint refit in composite.py)

| arm | what |
|---|---|
| A | B3 + D |
| W | A + (w, w) with the stage-1 readout (the current best) |
| R0 | A + the decoder over the original features only (no operations): what a decoder adds with no computation |
| R1, R2, R3 | A + the decoder over 1, 2, 3 greedily selected passes |
| R-succ | R's best passes, read out by the stage-1 rule (last pass's successors): decoder against readout, same operations |
| R-frozen | the best R without writes onto earlier nodes |
| R-indep | the decoder over as many independent operations as the best R has passes, each reading original features only and never another's writes, chosen greedily by the same rule: more feature types without composition |

## Criteria

- **The decoder reads the stream:** the best R is below R0 and below W by
  at least 0.005.
- **Composition helps (the main test):** R2 or R3 is below R1 by at least
  0.003, and below R-indep by at least 0.003. Otherwise more feature types,
  not composition, explain the gain.
- **Intermediate features:** for each kept pass, its gain through the
  decoder and its gain alone with the readout are both reported. Composition
  is shown if a kept pass gains through the decoder more than it does alone.
- **Revision helps:** R-frozen is worse than the best R by at least 0.002.

## Known limits of this design (revision 1)

- **The decoder is a mixture over feature types.** It learns P(y | p1) and
  P(y | p2), not P(y | p1, p2). A conjunction can carry information that
  neither feature carries alone. Conjunctions and transforms (the FFN
  analogue) come after this test, and only if the decoder works.
- **Values are word identities.** An operation writes the words of the
  nodes it addresses. A transformer's value can be any learned function of
  the addressed state.
- **Addresses are still learned for the wrong objective.** Lift tables are
  counted by whether the addressed node's successor matches the next
  token. Measured at 10,000 sentences, the gain from (w, w) is not in
  its self-pairs (they alone add nothing). It comes from cross pairs,
  above all END to "named", ",", "when" and similar, which retrieve the
  story's subjects at sentence starts. "she" to "lily" has no lift. Rewarding an address
  for what the decoder gains from what it retrieves is the deeper credit
  assignment problem, and is not attempted here.
- **The next stage, if the decoder works:** operations (q, k, v), where v
  chooses what is read from the addressed node (its word, its class, its
  successor, its written features). That is a first value projection.

## Held out

- **confirm4 is not read** in this experiment. It is kept for the
  architecture we intend to confirm, and opened once then. W's confirmation
  waits for it too.
- **Not in this experiment:** feature transformations and conjunctions
  (the FFN analogue, the next priority); the existing predictors writing
  into the graph; generation. No Rust port.

## Not a test of

- Whether the graph can replace the mixture. The full model stays as the
  control, and the decoder is added to it.
- Long contexts. TinyStories stories are about 200 tokens.

## Revision 2 (after the first decoder selection, before any further run)

**Result that prompted it** (`docs/tables/wg-002-select-*.txt`).
- The full model alone scores 4.6168 on the scoring stories.
- R0 scores 4.6166.
- No operation in compose, indep or frozen mode gains a further 0.001,
  so all three select nothing.
- On the same stories, (w, w) read out by its successors gained 0.0083.

**Diagnosis.** An operation writes the words of the nodes it addresses.
At a sentence start, (w, w) addresses earlier "named" nodes and writes
"named". The useful information is their successors ("Lily"), which the
readout used and which never enters the graph. The decoder can learn
only what "named" predicts across all stories, not what followed it in
this one.

**Change: a value type per operation**, the first value projection
(moved forward from "the next stage").
- Operations become (q, k, v), with v in {w, succ}. succ writes the
  addressed node's successor instead of its word.
- Lifts are unchanged (they depend on q and k only).
- Candidates: every (q, k) of revision 1, times both values.
- Graph.run supports v. A two-element op means v = w, so 001's results
  are unchanged.

**Machinery check (a criterion, not an arm).** With v = succ the decoder
must recover most of the readout's gain: the best single (q, k, succ)
must gain at least 0.005 over R0. If it does not, the decoder is at
fault, not the operations.

The other arms, criteria and data stay as in revision 1. Composition is
still the main test: R2 or R3 below R1 and below R-indep by at least
0.003.

## Revision 3 (before the revision-2 results are read)

**An identity-projection control, R-id.** The machinery check of
revision 2 assumed that a learned decoder over successor values must
recover the old readout's gain. It need not. The readout raises the
probability of the retrieved successor itself, while the decoder learns
what that value predicts across training stories, and those counts can be
sparse.
- R-id is the same selection with each written feature predicting its own
  values: P(y) = Σ_v w_v [y = v] + (1 − Σ_v w_v) p_uni(y). The weights are
  the write's weights, after scaling and pruning.
- R-id is the bridge between the proven readout and the learned decoder:
  - if R-id recovers the gain and the learned decoder does not, the
    decoder's counts are the limit;
  - if neither does, the write (scaling, pruning, strength) loses the
    information.
- The revision-2 criterion becomes a comparison: the learned decoder
  against R-id, on the same best (q, k, succ) operation.

**Indep cannot re-select a kept operation** (a duplicate feature). This
is now excluded in code. It could not have changed a selection, since a
duplicated column gains nothing.

## Revision 4 (after revision 2's result, before the identity result is read)

**Result.** With value choices, compose, indep and frozen again select
nothing. The best successor-valued feature, (w, w, succ), gets EM weight
0.018 at sentence starts and 0 elsewhere, and scores 4.6169 against R0's
4.6166.

**The feature is not empty** (a diagnostic, not an arm). It is present at
89% of positions, with mean mass 0.80 and 2,694 distinct values counted.

**Is it the decoder's data?** The decoder counts come from 391 stories at
10,000 sentences. More stories cannot be used at that size without
exceeding the model's training data.
- So the same selection, with the learned decoder and with R-id, is run at
  100,000 sentences:
  - lifts from stories 0 to 299, as at 10,000;
  - decoder counts from the remaining 5,685 complete stories of the first
    90% (about 15 times as many);
  - the full model frozen at 100,000 (B3 + D), dumped on the same
    selection stories, which are unseen at this size too.
- **If the learned decoder gains there** (at least 0.005 over R0) and not
  at 10,000, the 10,000 failure is decoder data, not design.

**Next mechanism, not yet run: contextual conjunction.** A mixture
decoder learns P(y | retrieved v), the same in every context. The next
step is P(y | retrieved v, current-state feature u), for pairs (u type,
v type) chosen by held-out gain, smoothed towards P(y | v). It comes
after the identity and data results, as a separate pathway beside
identity copying.

## Revision 5 (while the 100,000-sentence runs are under way, before any of their results)

**A nested decoder learning curve.** Going from 10,000 to 100,000
sentences changes the full model, the classes and the unigram, not only
the decoder's counts. To isolate the decoder's data:
- at 100,000 sentences, with the same lifts (stories 0 to 299, so the
  same tables), the same frozen full model and the same scoring stories;
- the learned decoder's pass-1 selection is run with nested decoder-count
  samples: the first 391, 1,000 and 2,500 decoder stories, and all 5,685
  (the run already going);
- `DEC_STORIES=k` in `v4/decoder.py`.

**Read as:**
- the learned decoder's best pass-1 gain rising with k, towards R-id's,
  means decoder data;
- flat, it means design: a context-free P(y | v) cannot express it, which
  points to conjunctions or variable-level operations.

**Recorded for later, not in this experiment: identity as a learned
operation.** R-id supplies "retrieved X predicts X". It generalises
because it is one operation over any value, not a mapping learned per
value. Whether Q-LM can discover such operations itself is a later
experiment: a small transformation language (literal, class-level and
variable-level), with operations selected by held-out gain and charged
for storage and computation. It would connect v3's program induction to
the natural-language graph.
