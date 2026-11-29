# FBLOCK-TRACE-001: learning from the computation's own history (graph-native credit assignment)

Written after FBLOCK v0 and during the readout diagnostic, before any trace code or result.

## Why

FBLOCK's stages are fitted one-directionally:
- embeddings from co-occurrence;
- attention from embedding residuals;
- memory from averaged corrections;
- the readout from next-token discrimination.

No stage learns whether it helped the final prediction. A transformer closes that loop by
differentiating through the computation. Q-LM's computation is explicit, so it can be retraced
and replayed instead:
- **provenance** says what each prediction used;
- **counterfactual replay** measures what an alternative would have done.

For an operation i on a prediction:

    C_i = L(without i, or with an alternative) - L(original)

Positive means the operation (or the original choice) helped. Unlike a gradient, this is the
measured effect of an actual intervention, and it applies equally to discrete choices: which
node was read, which memory key, which feature.

## The trace (a first-class record per prediction)

| element | recorded |
|---|---|
| input | the embedding row and its version |
| addressing | the candidate nodes and their relevance scores |
| reads | the selected nodes, their weights and values |
| transformation | the selected memory keys and their contributions |
| state | the resulting contextual representation |
| outcome | the target probability and the loss |
| interventions | the alternative and the change in loss |

**The evaluator is the readout,** frozen during a cycle. That needs the readout diagnostic
first: a poor readout makes a poor judge of interventions.

## Arms (each learning cycle is measured on held-out data)

| arm | what is refined from trace evidence |
|---|---|
| T0 | nothing: FBLOCK as fitted (the baseline) |
| T1 | memory values: each key's value is re-estimated from the interventions that improved the target probability |
| T2 | attention: relevance re-fitted to measured read utility, C(read j) = L(without j) − L(with j), in place of the embedding-residual proxy |
| T3 | embeddings: words that need the same corrections, or are helped by the same reads, are pulled together. Revised by factorising the accumulated utility relations (joint factorisation with co-occurrence), then the consumers are refitted |
| T4 | alternating: T1, T2 and T3 in turn, over several cycles |
| control | matched random interventions: the same number of updates, with random signs and targets |

**Splits.**
- Trace evidence comes from training positions.
- Each cycle's decision to keep a change uses development 3000-4999, which is disjoint from the
  readout fit (dev 0-999) and the select split (dev 1000-2999).
- Feedback must improve unseen examples, not only reinforce the model's own decisions.

**Measured per cycle:**
- held-out bits per token;
- generation (breaks after novel contexts with intervals, novelty, quality);
- compute cost: interventions per position, seconds per cycle, and trace storage.

**Pass:** a refinement arm beats T0 and the matched random control on held-out bits, by more
than the control's spread, and does not lower generation quality.

## Structural learning (later, named)

Because the operations are discrete, trace evidence can also change structure:
- split a feature that is serving two roles;
- merge two that do the same job;
- create a memory entry where interventions repeatedly want one;
- delete edges and keys that consistently worsen predictions.

That follows T1-T4 if they work.

## Not claimed

Retracing alone assigns no credit, and the loop is not guaranteed to converge or improve.
Efficiency is part of the experiment from the start: targeted interventions, cached
intermediate states, and statistical aggregation over examples.

## Revision 1 (before any trace code)

**Missed opportunities, not only existing decisions.** The interventions include the ones the
model did not make:

| intervention | learns |
|---|---|
| remove a selected read | was it useful? |
| add an unselected read | did attention miss something? |
| replace the selected memory key | was the wrong transformation chosen? |
| change a memory value | was the transformation itself wrong? |
| move an embedding feature | was the representation insufficient? |

**Local changes, global objective.** Each operation is refined locally, but its utility is
always measured against the final next-token loss through the frozen readout, never against a
stage's local proxy.

**Cheap replay at the output.** The readout is linear before the softmax (z = W x + b), so an
intervention that changes the state by Δx gives z' = z + W Δx without re-running the graph.
Earlier interventions replay only the affected downstream operations.

**Embedding refinement from separate relation matrices.** These are kept separate at first,
not merged into one factorisation:

| matrix | relation |
|---|---|
| C | co-occurrence (E1) |
| Q | useful outgoing attention (what a word usefully reads) |
| K | useful incoming attention (what usefully reads it) |
| M | useful memory activations |
| R | shared successful corrections |

This lets us test whether embeddings learned from computational utility beat embeddings learned
from co-occurrence alone.

**A stated limit.** For a continuous embedding under a frozen linear readout, small measured
interventions approximate the directional derivative. Refining embeddings that way is
derivative-free optimisation, and it is bounded by the best rank-d factorised bigram. It
validates the loop, not something gradients could not do. What interventions add over gradients
is the **discrete** choices: which node is read, which key fires, and whether a feature splits,
merges, is created or is deleted. T1 and T2 and structural learning are where that is tested.

## T3-lite, the first experiment (F0 only: no attention, no memory)

**The setup.** F0's state is e(current word); the readout is the maximum-likelihood linear
softmax, frozen within a cycle.

**One cycle:**
1. **Intervene.** For each word a, and each candidate move (± δ along each embedding axis, and
   δ toward each of its 8 nearest neighbours' embeddings), measure ΔL exactly over a's training
   positions (up to 200 per word) through z' = z + W Δx.
2. **Update.** Apply each word's best improving move (none if no move improves).
3. **Refit the readout** (the ML readout, warm-started).
4. **Measure** held-out bits on development 3000-4999.

**The control.** Random moves of the same size, accepted at the same rate as T3-lite's, with
5 seeds.

**The reference.** The lexical bigram (5.578 at 10k) is a benchmark, not a ceiling. Both models
see only the current word, but a learned low-rank representation can generalise better than a
particular smoothed bigram estimator on unseen text.

**A second control, ordinary alternating optimisation.** Each cycle, the embeddings are fitted
directly by L-BFGS on the same count objective with the readout frozen, then the readout is
refitted. This tests whether intervention-based refinement is competitive with an established
continuous method, not only better than random moves.

**Pre-registered pass:** over 5 cycles, held-out bits fall in every cycle; the total gain is at
least 0.05 bits, and more than 3 times the random control's largest gain across its seeds.

## Data discipline

- **Decision data.** Every cycle's acceptance uses development 3000-4999, so repeated
  decisions make that partition optimisation data. That is stated, not ignored.
- **A final confirmation set, untouched until the end:** development 7000-8999 (FBLOCK-TRACE
  confirm), read once for the final arms. confirm4 stays reserved for the block programme.
- **Thresholds** are numerical and fixed here, before any run.
- **The learning curve is the experiment.** Several cycles are required; one improvement is
  not success.

## Revision 2 (during the T3-lite run, after its first three cycles at 10k)

- **Exploratory.** The two-cycle check before the controlled run is reported as exploratory,
  separately from the controlled five-cycle result.
- **Matched compute.** The comparison with alternating optimisation is reported on compute as
  well as cycles: row-softmax evaluations and wall time.
- **A declared arm: alternating optimisation with early stopping.**
  - It stops at the cycle with the best decision-partition loss, and that checkpoint is read
    once on the confirmation set (dev 7000-8999).
  - T3-lite's arm is likewise read at its best decision-partition checkpoint, beside its cycle-5
    read.
  - This is declared before those reads.
- **The 10k strict criterion fails.** Decision-partition bits did not fall in every cycle
  (cycle 3 is flat, +0.0002). The negative result is kept, and the gain over the starting model
  is reported separately.
- **The 100k run changes data and dimension together** (64 dimensions against 32), so it does
  not isolate data from capacity. Stated.
- **Next investigations, not changes to this run:**
  - adaptive step size per feature (grow it on repeated same-direction successes, shrink it on
    alternation, freeze when nothing helps);
  - split a feature when its contexts want conflicting moves;
  - create a feature on persistent failures.

  These use the same intervention evidence.

## Revision 3 (after the 10k random control's first four cycles; before its confirmation reads)

**A confound.** Every cycle refits the readout (warm start, up to 400 more L-BFGS iterations),
and the cycle-0 readout was early-stopped. The random-move control gains 0.04-0.075 bits on the
decision partition by cycle 4, so part of every arm's gain may be the readout continuing to
fit, independent of the embedding moves.

**A declared control: readout only.** No embedding moves, the same five warm-started refits,
and one confirmation read. Credit is attributed to the interventions only beyond this control
and beyond the random control. Both are reported for 10k and 100k.

## T3-lite at 10k: recorded outcome (the readout-only control and 100k are still pending)

| arm | decision gain | confirmation set (start 5.9793) |
|---|---:|---:|
| T3-lite | 0.1027 | 5.8631 (gain 0.1162) |
| random, 5 seeds | 0.0410-0.0612 | 5.9327-5.9439 (gains 0.0354-0.0466) |
| alternating optimisation, cycle 5 | 0.0301 | 5.9512 (gain 0.0281) |
| readout only (no moves, same 5 refits) | 0.0799 | 5.8969 (gain 0.0824) |

- **Readout refitting explains most of the gain:** 0.082 of T3-lite's 0.116 on the
  confirmation set. The interventions' own contribution is about 0.034 bits beyond
  readout-only.
- **Random moves fall below readout-only** (they damage the embeddings). Targeted moves improve
  them, modestly.
- **Targeted beats random on untouched text in every seed.**
- **The pre-registered criterion fails.** It was defined on the decision partition, where T3-lite
  reaches 1.68× the best random gain (3× required). On the confirmation set it reaches 2.49×.
  "Falls every cycle" also fails.
- **The verdict is evidence for the mechanism, not a qualification.** No further T3-lite
  variants.

## T2: learning attention routes from measured read utility (before any T2 code)

**Frozen:** the embeddings, the readout (the evaluator) and the baseline map. Only routing
changes, so neither the readout-refit confound nor embedding moves can explain a gain.

**The base.** F1 (embeddings + attention), with the maximum-likelihood readout.

**One cycle.**
1. **Measure.** On training positions, for every earlier node j, measure the value of
   including it, with the read budget held at TOP = 4:
   - v_j = L(state without j) − L(state with j).
   - A node not selected is swapped in for the weakest selected read, or added if fewer than 4
     are selected, at the selected reads' mean weight.
   - This covers removed reads and missed opportunities alike.
   - Each v_j is exact through the frozen readout: z' = z + W_r Δr.
2. **Refit.** Relevance (the bilinear M and the band bias) is refitted by least squares to the
   measured v_j, in place of the embedding-residual proxy.
3. **Re-address and evaluate,** with the readout still frozen, on the decision partition
   (development 3000-4999) and the select split.

**Arms and controls:**
- **T0:** the original M.
- **T2:** 4 cycles.
- **Shuffled credit:** the same refit to v_j permuted across pairs (3 seeds). It tests whether
  the *measured* utility matters or any refit does.

**Pre-registered pass:**
- On the decision partition after 4 cycles, T2 beats T0 by at least 0.02 bits, and by more than
  3× the largest shuffled-control gain.
- The untouched confirmation set (dev 7000-8999) is read once per arm at the end, and its gain
  is reported beside it.

**Also reported:**
- read coverage (the share of positions with any read);
- compute (readout softmaxes per cycle).

**Order:** 10k first (qualification: the measured v_j against an explicit re-run of the state
for a sample of positions), then 100k.

**T2 reporting additions (before any T2 cycle):**
- **The three interventions measure different quantities,** so their credit is reported
  separately as well as pooled:
  - removing a read is a marginal contribution, and it changes the read mass, because the
    remaining weights are not renormalised;
  - swapping a node in is its advantage over the weakest read, at the same mass;
  - adding a node is an additional contribution.
- **The rescaling matches the mean selected score, not the read mass or coverage.** So read mass
  per position and coverage are reported every cycle. A gain is credited to *routing* only if
  the mass stays comparable to T0's.
- **Generation:** 1,000 sentences at the final checkpoint, scored by the judge.

## T3-lite at 100k (64 dimensions): recorded outcome

| arm | decision, cycle 5 (start 5.2122) | confirmation set | compute (row softmaxes) |
|---|---:|---:|---:|
| T3-lite | 5.1268 | 5.4289 | 4.96M |
| alternating optimisation | 5.0879 | 5.3907 | 2.03M |

- **Alternating optimisation beats T3-lite by 0.04 bits on untouched data, at 40% of the
  compute.** With ten times the data it does not overfit. T3-lite's apparent stability at 10k
  was small data, not an advantage of interventions.
- **For continuous embeddings, measured interventions are a weaker optimiser than standard
  optimisation,** as the stated limit predicted.
- **The complete 100k controls:**

| arm | decision gain | confirmation set (cycle 0: 5.5147) |
|---|---:|---:|
| T3-lite | +0.0853, falls every cycle | 5.4289 (gain 0.0858) |
| readout only | +0.0180 | 5.4966 (gain 0.0181) |
| random, 5 seeds | −0.0012 to +0.0029 | 5.5142-5.5205 (gain −0.006 to +0.0005) |
| alternating optimisation | +0.1242 | 5.3907 (gain 0.1240) |

- **At 100k, T3-lite passes the pre-registered criterion:** bits fall every cycle, the gain is
  0.085 (at least 0.05 required), and it exceeds 3× the best random gain (0.0029).
- **The readout confound is small at 100k:** T3-lite gains 0.067 beyond readout-only.
- **Alternating optimisation is better** (0.124), at 40% of the compute.
- **The T3-lite verdict.** At 10k it was confounded and failed; at 100k it passed. Measured
  interventions genuinely improve the embeddings, beyond chance and beyond the readout, but less
  efficiently than standard continuous optimisation.

**For T2.** Under the maximum-likelihood readout the transformation carries the block (F3 4.885
against F1 5.016 at 100k). The T2 runs on F1 continue as designed, and **T2 on F3** follows:
routing learned with the memory in the computation, the readout frozen.

## T2 v0 at 10k: recorded outcome (fails)

| arm | decision (cycle 0 5.7870) | confirmation (T0 5.8699) | read coverage, cycle 4 |
|---|---:|---:|---:|
| T2 | 5.9771 (−0.1901) | 6.0208 (−0.1510) | 21.9% (from 79.6%) |
| shuffled credit, 3 seeds | 6.0020 (−0.2150) | 6.0414 (−0.1715) | 0.0% |

**Measured credit at cycle 1** (before the collapse):
- removing a selected read costs +0.079 nats on average: the reads are useful;
- swapping a node in averages −0.025;
- adding a node averages −0.745.

**The failure is a feedback loop caused by design choices, not by the mechanism:**
1. **The add weight.** When a position has no selected reads, a node is "added" at a default
   weight of 0.25. A typical read is about 0.01 (total read mass is 0.045 per position), so the
   added read is about 20 times out of distribution for the frozen readout, and scores very
   negative (−0.75, then −2.2, −4.5, −6.4 per cycle).
2. **The target's mean.** The refit regresses relevance on values whose overall mean is
   negative, so it predicts negative relevance broadly.
3. **The threshold.** With the s > 0 rule, negative relevance removes reads. Coverage falls,
   more positions are empty, they get the oversized add, and the loop repeats. The rescaling
   held the mean selected score, not coverage.

**What survives:**
- the reads are useful on average (removal costs loss);
- measured credit damages the model less than shuffled credit (−0.15 against −0.17 on
  confirmation);
- with no reads at all (the shuffled arms' end state), F1 loses about 0.17-0.21 bits: that is
  attention's value to F1 at 10k.

Generation was written for every arm but is not judged; the arms failed on prediction.

## T2 revision 1 (as proposed; superseded by the approved version below)

1. **A fixed read budget.** Always the top 4 earlier nodes by learned relevance, with no
   threshold, so the number of reads equals T0's by construction. A separate arm keeps T0's
   threshold but calibrates it each cycle to T0's coverage.
2. **Adds at T0's mean read weight,** never at a default.
3. **Relative credit.** Each node's value is centred on the mean over the candidates at its
   position, so a negative global mean cannot suppress relevance. The refit learns which node
   is better than the others *here*.
4. **The same controls and thresholds:** shuffled credit with 3 seeds, at least 0.02 bits and
   more than 3× the control on the decision partition, one confirmation read.
5. **Then T2 on F3** (memory in the computation) if it passes on F1.

## T2 revision 1, approved with a correction (before any revision-1 code)

**The correction.** Always reading the top 4 does not keep T0's read budget: T0 reads fewer than 4
at some positions and nothing at others. So revision 1 keeps T0's routes' *shape* exactly and
learns only *which nodes fill them*:

1. **Matched slots.** At each position, T0's route gives a read count k (0-4) and its weights
   a_1 ≥ … ≥ a_k. The learned relevance ranks the earlier nodes (no threshold); the top k fill the
   k slots in rank order, at T0's weights. Read count, read mass and coverage equal T0's at every
   position by construction; only the computational route changes. Positions T0 leaves empty stay
   empty. The relevance scale is irrelevant (selection is by rank), so v0's rescaling is dropped.
2. **Same-slot substitutions.** At each position, for each slot s (weight a_s, occupant o_s), every
   candidate j that does not occupy another slot is measured in slot s:
   u(s, j) = log p(y | slot s holds j), exact through the frozen readout (z' = z + W_r a_s (e_j − e_o)).
   Each value is centred on the mean over that slot's candidates, so every comparison is between
   nodes under the same intervention, at the same weight. No adds, no removals, no default weights.
3. **Refit.** Relevance (M and the band bias) by weighted least squares to the centred values: a
   (position, node) pair's target is the mean of its centred values over the slots it was measured
   in, weighted by that count (identical to one row per same-slot comparison).
4. **The same arms and thresholds.** T0; T2r1, 4 cycles; shuffled credit (the centred targets
   permuted across pairs, with their weights kept on the features), 3 seeds. Pass: on the decision
   partition after 4 cycles T2r1 beats T0 by at least 0.02 bits and by more than 3× the largest
   shuffled gain. 10k first, with the qualification (the fast value against an explicit re-run of
   the state, and cycle 0 reproducing T0's bits exactly).
5. **A fresh confirmation set.** Dev 7000-8999 was used to diagnose v0, so revision 1 is
   confirmed on **dev 9000-10999** (unread by any experiment so far), read once per arm at the
   end. Dev 7000-8999 is not read again for T2.
6. **Reported every cycle:** read count, mass and coverage (they must equal T0's), the share of
   slots whose occupant differs from T0's, and the centred credit's spread.
7. **Separately, not part of this pass:** an always-top-4 arm, with its own refitted baseline.
   Not run in revision 1.
8. **T2 on F3 is run regardless of the F1 outcome,** since under the maximum-likelihood readout
   the transformation carries predictive information (F3 4.885 against F1 5.016 at 100k).

**T3-lite: recorded as qualified at 100k** (the criterion above). Alternating optimisation stays
the preferred optimiser for continuous parameters: it is better and cheaper. Measured
interventions are kept for discrete computational decisions (routes, graph structure), where
there is no gradient to follow.

**Implementation notes (v6/t2r1.py; v0's v6/t2.py is unchanged):**
- **F3.** A substituted read changes the transformation's input [e_cur; r]. So for every
  candidate the frozen memory is re-run exactly, and the logits are recomputed through all three
  readout blocks. Nothing is linearised.
- **A disclosure about the fresh set.** The code smoke test (300-sentence readout, 60 fit
  sentences, one shuffled cycle) ran `--confirm` once, so it read dev 9000-10999 with a
  throwaway model. Its numbers (T0 6.1175) informed nothing, and nothing was changed after it.
  No later smoke test reads that set.

## T2 revision 1 on F1 at 10k: recorded outcome (fails the pre-registered pass)

| arm | decision (cycle 0 5.7870) | select (5.4990) | confirmation, dev 9000-10999 (T0 5.8350) | slots changed from T0, cycle 4 |
|---|---:|---:|---:|---:|
| T2r1 | 5.7946 (−0.0076) | 5.5023 (−0.0033) | 5.8372 (−0.0022) | 57.1% |
| shuffled credit, seed 1 | 5.8612 (−0.0742) | 5.5849 (−0.0859) | 5.9107 (−0.0757) | 81.1% |
| shuffled credit, seed 2 | 5.8414 (−0.0544) | 5.5612 (−0.0621) | 5.8992 (−0.0642) | 81.5% |
| shuffled credit, seed 3 | 5.8547 (−0.0677) | 5.5702 (−0.0712) | 5.9024 (−0.0673) | 81.5% |

- **Qualified.** The same-slot fast value matches an explicit re-run of the state to 8.9e-15.
  Cycle 0 reproduces T0 exactly: 5.7870 bits, no slot changed.
- **The invariants hold in every cycle of every arm:** 2.337 reads per position, read mass
  0.0445 and coverage 79.8%, all equal to T0's. The v0 collapse is gone, so any change is
  routing alone.
- **The pass fails.** T2r1 does not beat T0: it is 0.0076 bits worse on the decision partition
  (+0.02 required). On the fresh confirmation set it is 0.0022 worse.
- **The measured credit carries information.** With the same refit, shuffled targets cost
  0.054-0.074 bits on the decision partition and 0.064-0.076 on confirmation. Measured targets
  cost 0.008 and 0.002, in every seed and on both partitions. These are reductions in
  degradation, and the shuffled arms change more slots (81% against 57%).
- **The update procedure does not exploit it.**
  - The refit relevance replaces 56% of T0's slot occupants at cycle 1 and stays there
    (56-57% through cycle 4). Bits are flat after cycle 1: −0.0071, −0.0069, −0.0074, −0.0076.
  - So one least-squares fit of the bilinear relevance to the centred same-slot values
    reaches a different routing of about equal quality to T0's, but not a better one.
  - The centred credit's scale does not change across cycles (mean |target| 0.092 nats,
    within-slot spread 0.099).
- **Against the outcome table** (written before the result): F1 falls under "beats shuffled
  but not T0", a useful credit signal with an ineffective update procedure. The table's
  verdict needs F3, which is still running.
- Not diagnosed yet: whether the bilinear form cannot represent the measured preferences,
  or whether single-slot values do not compose when the router changes several slots at once
  (the interaction limitation noted before the run).

Generation (1,000 sentences, `docs/stories/t2r1/t2r1-10k-topp1.0.txt`) is written but not
judged, since the arm failed on prediction.

## T2 revision 1 on F3 at 10k: recorded outcome (fails the pre-registered pass)

| arm | decision (cycle 0 5.6472) | select (5.3451) | confirmation, dev 9000-10999 (T0 5.6725) | slots changed, cycle 4 |
|---|---:|---:|---:|---:|
| T2r1 | 5.6558 (−0.0085) | 5.3498 (−0.0047) | 5.6759 (−0.0033) | 61.7% |
| shuffled credit, seed 1 | 5.7743 (−0.1270) | 5.4803 (−0.1352) | 5.7915 (−0.1189) | 81.2% |
| shuffled credit, seed 2 | 5.7440 (−0.0967) | 5.4476 (−0.1025) | 5.7844 (−0.1119) | 80.9% |
| shuffled credit, seed 3 | 5.7687 (−0.1214) | 5.4740 (−0.1289) | 5.7959 (−0.1233) | 82.1% |

- **Qualified.** The same-slot value matches an explicit re-run, through the frozen memory, to
  4.5e-12, inside the 1e-9 qualification threshold. That is the memory distances' rounding
  floor measured in the engine parity (4.3e-12). Cycle 0 reproduces T0 exactly.
- **Invariants:** read count, mass and coverage equal T0's in every cycle of every arm.
- **The pass fails.** T2r1 does not beat T0: −0.0085 on the decision partition (+0.02 required)
  and −0.0033 on the fresh confirmation set.
- **Measured credit degrades much less than shuffled credit** in every seed: −0.0085 against
  −0.097 to −0.127 on the decision partition, and −0.003 against −0.112 to −0.123 on confirmation.
  These are reductions in degradation, not gains, and the shuffled arms change more slots (81%
  against 62%), so the ratio is not a measure of how much better than chance the learning is.
- **Routing matters more with the memory downstream.** Shuffled routes cost F3 0.10-0.13
  bits, against 0.05-0.07 for F1. Credit measured through the nonlinear memory steers the
  refit away from that damage (to −0.0085), but not past T0.
- **At 10k with the maximum-likelihood readout, F3's T0 (5.6472) is 0.140 bits better than
  F1's (5.7870):** the transformation's value at 10k.

## T2 revision 1: verdict (F1 and F3): a failed qualification

**Both arms beat shuffled credit, and neither beats T0.** The outcome table, written before the
result, reads this as **a useful credit signal with an ineffective update procedure**.

- **The credit signal is informative across stages.** Through F3's nonlinear memory, with no
  backpropagation and the evaluator frozen, refits to the measured same-slot values degrade
  the model far less than refits to shuffled values. They change fewer slots, so the
  comparison is not matched on route change.
- **The update does not convert it into a gain.** One least-squares refit of the bilinear
  relevance to the centred values moves 56-62% of the slots to a routing of about equal quality
  to T0's, and stays there. Cycles 2-4 add nothing.
- **Untested explanations, for the next design (not run):**
  1. **Representation.** A 17×17 bilinear form plus 4 band biases cannot express the measured
     preferences. Test: the refit's fit to its own targets, and the ranking accuracy (does the
     top-ranked node have the best measured value?) on held-out positions.
  2. **Interaction.** Single-slot values do not compose when several slots change at once.
     Test: replay the refit's actual multi-slot changes, and compare the sum of single-slot
     predictions with the joint effect. The engine's `replay` measures this directly.
  3. **The update rule.** Replace the global refit with accepting only the changes whose
     replayed joint effect improves the fit partition (a direct discrete search), using the
     relevance only to propose candidates.
- **100k is not run:** the 10k pass failed.

## T2 diagnostics D1-D4 (before any code; no training run)

**The question.** Is the bottleneck routing capacity, credit estimation, interaction, or update
size? No new T2 training run is designed until these are read.

**The setup.**
- **Base:** the shared, engine-qualified checkpoints (F1 and F3 at 10k, `v6/fblock_ckpt.py`).
  They are fitted with T2r1's arguments, and each must reproduce T2r1's cycle-0 decision bits
  exactly (F1 5.7870, F3 5.6472).
- **Execution:** the native engine (`qlm.BlockModel`: `slot_sweep`, `evaluate`, `run`).
  Analysis is in `v6/t2diag.py`.
- **The proposed relevance M_p:** T2r1's cycle-1 refit, recomputed from the same targets. It
  must reproduce T2r1's cycle-1 decision bits (F1 5.7941, F3 5.6588) as a consistency check.
- **Partitions.**
  - Training sentences 0-4999 (T2r1's fit sentences) for the refit.
  - Development 3000-4999 (the decision partition, already optimisation data) for every
    diagnostic, and select 1000-2999 as a second read for D4.
  - **No confirmation set is read** (7000-8999 and 9000-10999 untouched).

**D1. Oracle routing headroom** (uses the target, so it is not a deployable model). This is
the improvement available from routing alone, at T0's matched slots (count and weights fixed):
- **single:** at each position, the best single-slot substitution;
- **coordinated:** at each position, greedy best-improvement substitutions until none
  improves (at most 8 steps). Each step is exact given the current route.

Reported:
- bits on dev 3000-4999 for T0, single and coordinated;
- the share of covered positions that improve;
- the fraction of the coordinated headroom T2r1's M_p captures.

**D2. Ranking accuracy.** On every slot with two or more candidates (dev 3000-4999), with the
measured same-slot values:
- does the relevance's top candidate equal the measured best? Reported as top-1 accuracy
  against chance (the mean of 1/candidates);
- the Spearman correlation between relevance scores and measured values;
- the regret of the relevance's choice (nats);
- for M_p, the weighted R² against its targets: in-sample on the fit sentences, and held out
  on dev 3000-4999.

Reported for T0 (M0) and M_p.

**D3. Interaction.** At positions where M_p changes T0's route (dev 3000-4999):
- the joint effect: M_p's route, as run;
- the sum of the single-slot effects of the same substitutions, each made alone on T0's route.
  Substitutions whose node occupies another T0 slot cannot be made alone, so they are
  counted and excluded.
- Reported separately for one-slot changes (where joint and single must be equal: a check)
  and multi-slot changes: means, correlation, sign disagreement, and joint minus sum.

**D4. Update size.** M_η = (1 − η) M0/σ0 + η M_p/σ_p, and likewise for the band biases.
- σ is the standard deviation of each relevance's scores over the fit sentences' candidate
  pairs, so the two are on one scale before interpolation.
- η ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1}.
- Reported per η: slots changed from T0, and bits on dev 3000-4999 and select 1000-2999.
- Control: the same η sweep toward a shuffled-credit refit (seed 1).

**Reading the results (fixed now):**
- **D1:** coordinated headroom below 0.05 bits means routing within matched slots is not where
  the gain is: invest in embeddings and memory. At or above 0.05, the opportunity exists and
  the learning procedure is not exploiting it.
- **D2:** if M_p's held-out top-1 accuracy is below 1.5× chance, or no better than M0's, the
  relevance cannot predict the measured preferences: a representation or credit-estimation
  bottleneck.
- **D3:** if, at multi-slot positions with positive summed single effects, the mean joint effect
  is below half the mean sum, negative interactions matter.
- **D4:** if some η < 1 beats T0 on dev 3000-4999 by at least 0.01 bits, and the shuffled
  control at that η does not, update size is a bottleneck.
  - D4 reads the decision partition, so such a gain would be exploratory. It must be confirmed
    on a fresh set before any claim.
  - That set is not yet chosen. The dev rows after 11000 have not been read.

## T2 diagnostics D1-D4: recorded outcome (10k; dev 3000-4999; no confirmation set read)

**Base.** The shared checkpoints `ckpt/fblock-F1-10k` and `ckpt/fblock-F3-10k`, fitted once.
- Each was qualified in the fitting process against the reference's own functions
  (`docs/tables/ckpt-fblock-*.txt`): no route or memory-key mismatches, and select-split bits
  equal to 1e-12 (F1 5.499048, F3 5.345091). Worst log-probability difference: 4.1e-13 for F1;
  1.7e-12 for F3, where the reference's floor is 5.7e-12.
- The 100k F3 checkpoint also qualifies and reproduces its published select bits, 4.885293
  (floor 1.6e-11: the smaller tau, 0.0009).
- Loading a checkpoint takes 0.02-0.05 s, against 918-1,596 s to refit the base in each arm.

**Consistency.** Through the engine, the checkpoints reproduce T2r1 exactly on the decision
partition:

| arm | T0 | M_p (cycle-1 refit) | shuffled, seed 1 |
|---|---|---|---|
| F1 | 5.7870 | 5.7941 | 5.8537 |
| F3 | 5.6472 | 5.6588 | 5.7560 |

**D1. Oracle routing headroom (matched slots; uses the target):**

| | F1 | F3 |
|---|---:|---:|
| T0 | 5.7870 | 5.6472 |
| oracle, best single substitution | 5.6177 (0.169) | 5.4914 (0.156) |
| oracle, coordinated (greedy, 6-7 steps) | 5.5623 (**0.225**) | 5.4410 (**0.206**) |
| covered positions improvable by one substitution | 70.8% | 70.8% |
| share of the coordinated headroom M_p captures | −3.2% | −5.6% |

The read count and mass are unchanged: an identical 56,068 reads, and mass 1,068.37. **Rule:
headroom ≥ 0.05, so the opportunity exists, and the learning procedure is not exploiting it.**
- Caveat: this oracle chooses with the target, so part of the headroom is target-specific and
  may be unreachable by any router that sees only the context.

**D2. Ranking accuracy against measured same-slot values (50,786 slots, chance 0.231):**

| | F1 top-1 / ×chance | F1 Spearman | F3 top-1 / ×chance | F3 Spearman |
|---|---:|---:|---:|---:|
| M0 (T0's relevance) | 0.292 / 1.27 | 0.037 | 0.321 / 1.39 | 0.071 |
| M_p (fitted to measured values) | 0.272 / 1.18 | 0.059 | 0.288 / 1.25 | 0.064 |
| shuffled refit | 0.258 / 1.12 | 0.049 | 0.244 / 1.06 | 0.035 |

M_p's weighted R² against its own targets is 0.030 in-sample and −0.008 held out (F1), and
0.040 and 0.029 (F3).
- **Rule: M_p's held-out top-1 is below 1.5× chance and below M0's in both arms. The
  relevance cannot predict the measured preferences.**
- The 17×17 bilinear form plus band biases explains about 3% of the variance of the measured
  values. The refit to them ranks worse than T0's original relevance, which was fitted to an
  embedding-space proxy.

**D3. Interaction (positions where M_p changes T0's route):**

| | F1 | F3 |
|---|---:|---:|
| one-slot changes: joint = sum of singles (check) | 1,893 positions, worst 1.6e-14 | 1,932, worst 3.3e-14 |
| multi-slot, decomposable: mean joint / mean sum | −0.0046 / +0.0040 (474) | +0.0160 / +0.0168 (690) |
| where the summed singles are positive: joint / sum | 0.125 / 0.140 (89%) | 0.149 / 0.176 (85%) |
| reorderings only (same nodes, slots permuted): mean joint | −0.0073 (3,933) | −0.0220 (3,573) |
| new nodes and reordering: mean joint | −0.0132 (5,947) | −0.0155 (6,647) |

- **Rule: where the singles help, the joint effect keeps 85-89% of their sum, so negative
  interactions are not the bottleneck.**
- Most of M_p's changes, about 10,000 of about 12,000 changed positions, move T0's own reads
  between slots (that is, between weights) or mix that with new nodes. Those changes cost
  bits.

**D4. Update size (scale-normalised interpolation M0 → M_p):** no η < 1 beats T0 by 0.01.
- The best gains are +0.0000 (F1, η = 0.05) and +0.0002 (F3, η 0.05-0.1), at 5-11% of slots
  changed.
- Damage grows steadily with η, and the shuffled control's grows faster.
- **Rule: update size is not the bottleneck.** A smaller step only changes less.

**Diagnosis.** The headroom exists (D1), interactions are mild (D3), and smaller steps do not help
(D4). **The bottleneck is the relevance's ability to predict the measured preferences (D2).**
- The measured same-slot values carry information: refits to them degrade far less than
  shuffled refits.
- But the bilinear form over 16 addressing dimensions cannot represent which candidate is
  better. Its least-squares fit spends its capacity reordering T0's existing reads.

**Next, a diagnostic (designed, not run).** How much of the oracle headroom is predictable from
the context at all?
- A non-parametric router: the mean measured value per (current token, candidate token, band),
  fitted on the fit sentences and ranked on dev 3000-4999.
- It bounds what a richer relevance could reach without the target.
- If it captures a meaningful share of D1's headroom, the next T2 design changes the relevance's
  family (richer features or token-level terms), not the update rule. If not, the headroom is
  target-specific, and routing learned from the context alone has little to gain.

**Correction to the D3 reading.** It rules out severe interactions only on the decomposable
subset: 474 positions for F1 and 690 for F3. Most changed positions, about 10,000 of 12,000,
involve reordering T0's own reads and cannot be decomposed. Their joint effects are negative,
so D3 says nothing about interactions there.

## T2 diagnostic D5: what predicts useful routing? (before any code; no training run)

**The question.** Three explanations for D2 differ:
- the relevance lacks capacity;
- its inputs lack context;
- the measured utility is mostly target-specific, and so unpredictable from the context.

D5 separates them by measuring how well each information set predicts the measured same-slot
preferences, and what routing it actually yields. No arm is an upper bound on what the context
can predict: a failure can mean that the features or the counts are insufficient.

**Data.**
- **Fit:** the same-slot sweep on training sentences 0-4999, T2r1's centred, slot-averaged
  targets.
- **Held out:** the sweep on dev 3000-4999.
- **Base:** the shared checkpoints `ckpt/fblock-F1-10k` and `ckpt/fblock-F3-10k`, through the
  engine.
- **No confirmation set is read.**

Every feature is available before the prediction at position t: the current node, earlier
tokens, and the frozen T0 pass's states at positions up to t. Those states are fixed, which
makes T0 an initial pass.

**Arms (each scores every earlier node at a position):**

| arm | information | form |
|---|---|---|
| A0 | T0's relevance M0 | bilinear, 16 addressing dims |
| A1 | T2r1's refit M_p | bilinear, 16 dims, fitted to measured values |
| A2 | current token, candidate token, band, at full width | bilinear [e_cur; 1] ⊗ [e_cand; 1], all 32 dims: the capacity control |
| B | (current token, candidate token, band) | non-parametric table |
| C | B plus the previous token | non-parametric table, backing off to B |
| D | A2 plus a summary of the preceding embeddings (the mean of e over tokens 0..t-1) | bilinear [e_cur; summary; 1] ⊗ [e_cand; 1] |
| E | A2 plus the T0 pass's attention read r_t | bilinear [e_cur; r_t; 1] ⊗ [e_cand; 1] |
| F | A2 plus the T0 pass's memory output f_t (F3 only) | bilinear [e_cur; f_t; 1] ⊗ [e_cand; 1] |

- **Fitting.** Bilinear arms use weighted least squares to the centred targets with T2r1's
  ridge (1e-3 × trace / P).
- **Shrinkage and backoff.** Table arms estimate each key as (sum + k × backoff) / (count + k),
  with k = 5 (fixed now). The backoff chain is (current, candidate, band) → (candidate, band) →
  (band), and C backs off to B.
- **Ties and unseen keys.** Every arm breaks ties by T0's relevance order, so unseen keys fall
  back to it. Coverage reports how often that happens.
- **The noise ceiling.** For the table arms, a split-half reliability: the correlation between
  per-key means estimated on even and odd fit sentences, for keys seen at least 5 times in each
  half.

**Reported per arm (dev 3000-4999):**
- **ranking:** held-out top-1 against chance, Spearman, regret (nats), and weighted R² against the
  centred targets;
- **coverage:** for table arms, the share of candidate rows whose full key was seen in the fit
  data;
- **actual routing**, at T0's matched slots (count and weights fixed):
  - *ranked*: the arm's top-k nodes fill the slots in rank order, so reordering is allowed;
  - *replace-only*: T0's nodes that stay in the arm's top-k keep their slots, and only the
    dropped ones are replaced, by the arm's next-ranked nodes;
  - for each, bits and slots changed;
- **the oracle**, as a target-informed reference and not an achievable bound: D1's 0.225 (F1)
  and 0.206 (F3).

**Reading the results (fixed now):**
- An arm **predicts useful routing** if its held-out top-1 is at least 1.5× chance and its
  routing (ranked or replace-only) beats T0 by at least 0.01 bits.
- **Capacity:** A2 against A1. A2 at least 1.5× chance, or a routing gain of 0.01 or more,
  means the 16-dimensional bilinear form was too small.
- **Context:** D, E or F against A2. An improvement of at least 0.1 in top-1 × chance, or at
  least 0.01 bits of routing gain, means contextual state predicts routing beyond the token
  pair. That is a grounded reason for a second computational pass whose state informs
  addressing.
- **Unpredictable:** if no arm reaches 1.5× chance, and the noise ceiling is low (split-half
  correlation < 0.3), the measured utility is mostly target-specific.
- These read the decision partition, so any routing gain is exploratory and needs a fresh
  confirmation set (the dev rows after 11000, not yet read) before a claim.

## T2 diagnostic D5: recorded outcome (10k; dev 3000-4999; no confirmation set read)

Held out: 50,786 slots with two or more candidates; chance top-1 0.231. Routing is at T0's
matched slots, and the read mass is identical in every arm (difference 0.0). The gain is in bits
against T0 (F1 5.7870, F3 5.6472).

| arm | F1 top-1 ×chance | F1 R² held out | F1 gain, ranked / replace-only | F3 top-1 ×chance | F3 R² held out | F3 gain, ranked / replace-only |
|---|---:|---:|---:|---:|---:|---:|
| A0 M0 | 1.27 | — | 0 / 0 | 1.39 | — | 0 / 0 |
| A1 M_p | 1.18 | −0.008 | −0.0071 / −0.0036 | 1.25 | 0.029 | −0.0115 / −0.0044 |
| A2 full-width bilinear | 1.15 | −0.006 | −0.0100 / −0.0041 | 1.23 | 0.054 | −0.0141 / −0.0076 |
| B table (cur, cand, band) | 1.26 | 0.018 | +0.0032 / +0.0015 | 1.22 | 0.165 | +0.0005 / +0.0016 |
| C table, plus the previous token | 1.30 | 0.012 | **+0.0058 / +0.0051** | 1.24 | 0.167 | +0.0016 / **+0.0031** |
| D A2 plus the preceding-context mean | 1.15 | −0.003 | −0.0093 / −0.0032 | 1.20 | 0.068 | −0.0140 / −0.0074 |
| E A2 plus T0's read r_t | 1.17 | −0.006 | −0.0078 / −0.0031 | 1.24 | 0.064 | −0.0109 / −0.0061 |
| F A2 plus T0's memory output f_t | — | — | — | 1.21 | 0.114 | −0.0129 / −0.0081 |

- **Coverage of the full key:** B 67%, C 33%; the rest backs off.
- **Noise ceiling:** split-half correlation of the (cur, cand, band) means, over 11,686 keys, is
  0.44 for F1 and 0.68 for F3.

**Against the fixed rules:**
- **No arm predicts useful routing.** None reaches 1.5× chance: the best is T0's own M0, at 1.39
  in F3. None beats T0 by 0.01 bits: the best is table C, at +0.0058 ranked and +0.0051
  replace-only in F1. These are exploratory, on the decision partition.
- **Capacity is not the bottleneck:** A2, at twice the width with 1,093 parameters, is no better
  than A1 (1.15 against 1.18, and 1.23 against 1.25) and routes worse.
- **Contextual state, as a bilinear feature, does not predict routing beyond the token pair.**
  D, E and F against A2 differ by at most 0.02 in top-1 × chance, below the 0.1 threshold, and
  route no better.
  - F3's memory state does raise the held-out R² (0.054 → 0.114), so it explains more of the
    values' magnitude, but it does not improve which candidate ranks first.
- **"Mostly target-specific" is not met** either: the noise ceiling is above 0.3. The per-key
  means are reliable (0.44 and 0.68), so stable context-level preferences exist. They are small
  against the per-position, target-specific variation, which is why no arm turns them into
  first-choice accuracy.

**What this adds:**
- **Lexical identity beats embeddings for this credit.** The token-level tables explain 2-3
  times the held-out variance of every bilinear arm in F3 (0.165 against ≤ 0.114), and they
  are the only arms whose routing does not degrade. The previous token helps (C over B in both
  arms).
- **Replace-only routing is at least as good as ranked routing for every arm that gains:**
  for B and C in F3, replace-only gains more. Reordering T0's own reads between weights is the
  damaging part.
- **The evidence for computational depth from this diagnostic is negative**, with a limit. The T0
  pass's states were tested only as linear (bilinear) features. A nonlinear use of the state
  was not tested: for example, keying on the memory's selected key at t, a discrete
  contextual state. A failure here is not a failure of contextual addressing in general.

**Next, a diagnostic (designed, not run):** D5b, discrete computational state as a table key.
- (memory key at t, candidate token, band), and (memory key at t, the memory key at the
  candidate's position, band), backing off to B, against C.
- It tests whether the memory's discrete state carries the context that the linear features
  could not use.

## T2 diagnostic D5b: discrete computational state as an addressing key (before any code)

**The question.** Does the memory's discrete state carry routing information that linear
features of the state could not use? The state is the key the frozen T0 pass selected.
- **Scope:** F3 at 10k (F1 has no memory). Same data, partitions, shrinkage (k = 5), tie rule,
  metrics and routing (ranked and replace-only) as D5. No confirmation set is read.
- **mk(p):** the memory's nearest key at position p in the T0 pass. It is available before the
  prediction at t for p ≤ t.
- **The candidate's state:** mk(j + 1), the memory key at the position where node j was the
  current node (j + 1 ≤ t − 1).

**Arms, as shrunk tables with backoff:**
- **G:** (mk(t), candidate token, band), backing off band → (candidate, band) → B → G. It is
  the current state plus the candidate's identity.
- **H:** (mk(t), mk(j + 1), band), backing off band → (mk(j + 1), band) → H. It is state against
  state, with no token identity.
- **Reference:** C, the previous-token table, D5's best routing arm.

**Reading (fixed now).** As D5:
- an arm predicts useful routing if its top-1 is at least 1.5× chance and its routing beats T0
  by at least 0.01 bits;
- discrete state adds information beyond tokens if G beats C by at least 0.1 in top-1 ×
  chance, or by at least 0.01 bits of routing gain.

A negative result rules out these two keys only. HMM roles, lexical plus embedding addressing,
pairwise ranking objectives and selective replacement remain untested.

## T2 diagnostic D5b: recorded outcome (F3 10k; dev 3000-4999; no confirmation set read)

| arm | key coverage | top-1 ×chance | Spearman | regret (nats) | R² held out | gain, ranked / replace-only |
|---|---:|---:|---:|---:|---:|---:|
| C (reference; reproduces D5 exactly) | 33% | 1.24 | 0.073 | 0.0884 | 0.167 | +0.0016 / +0.0031 |
| G (mk(t), candidate, band) | 64% | 1.26 | 0.086 | 0.0874 | 0.187 | +0.0013 / +0.0020 |
| H (mk(t), mk(j + 1), band) | 49% | 1.21 | 0.074 | 0.0895 | **0.198** | −0.0026 / −0.0016 |

**Against the fixed rules:**
- **Neither arm predicts useful routing:** top-1 is at most 1.26× chance, and no routing gain
  reaches 0.01.
- **Discrete state does not add routing information beyond tokens:** G over C is +0.02 in
  top-1 × chance (0.1 required), and routes no better.

**The pattern, now in three diagnostics** (D2, D5, D5b): richer information raises the
explained variance of the measured utility, but not the choice.
- The variance explained rises from 0.029 (M_p) to 0.054 (full-width), 0.114 (memory
  state, linear), 0.167 (token tables) and 0.198 (memory key against memory key).
- Top-1 stays at 1.2-1.4× chance throughout, and T0's own M0 remains the best ranker (1.39).
- **So the predictable part of the utility is mostly which candidates are generally good or
  bad, across many positions. The best candidate at a given position is mostly
  target-specific.** Fitting to utility magnitudes optimises the predictable part. Choosing
  the first-ranked node needs the rest.

**What is not yet separated:** whether these keys lack the information, or the estimates are
too sparse to use it (coverage 33-64%).

**Next, a diagnostic (designed, not run):** D5c, an information bound per key.
- For B, C, G and H, route dev 3000-4999 with per-key means computed on dev 3000-4999 itself.
  That is in-sample, so it is an upper bound for any router that uses only that key, with
  estimation error removed.
- If even that bound gains little, the key lacks the information, whatever the estimator.
- If it gains substantially, the information is there and sparsity is the limit, which would
  favour more data, smoothing, or pairwise ranking objectives.

## T2 diagnostic D5c: information against estimation, per key (before any code; the last of this series)

**The correction.** An in-sample per-key mean is not a mathematical upper bound for a router that
uses that key:
- it optimises estimated utility, not routing;
- it overfits rare keys.

So D5c reports in-sample, cross-fitted and frequency-resolved results, and compares two
objectives.

**Data.** The same-slot sweep on dev 3000-4999 only (F1 and F3 at 10k, shared checkpoints).
Folds are sentence parity. No fit-sentence data is used, and no confirmation set is read.

**Keys:** B, C, plus G and H for F3, with D5's backoff chains.

**Two objectives:**
- **u (utility ranking, as D5):** the slot-centred value per key. Routes are ranked and
  replace-only, through the engine.
- **g (the decision's own gain):** per key, the mean of log p(j in slot) − log p(T0). That is
  the realised gain of making that substitution.
  - Routing: at each position, the single (slot, node) with the highest estimated g, applied
    only if its estimate is positive. This is selective replacement, one change per position.
  - Its realised gain is read exactly from the sweep.

**Estimates:**
- in-sample with no shrinkage (k = 0);
- in-sample with k = 5;
- cross-fitted with k = 5 (means from the other fold).

**Reported:**
- routing gain in bits for each objective and estimate;
- for g, the realised gain and the number of positions changed, by the chosen key's
  frequency in the estimation data (1, 2-4, 5-19, 20 or more);
- the single-substitution oracle (D1) as the target-informed reference (F1 0.169, F3 0.156).

**Reading (fixed now):**
- **Information present, sparsity limiting:** cross-fitted g gains at least 0.01 bits, or the
  frequent keys (20 or more) carry a cross-fitted gain that grows with frequency.
- **Information absent from these keys:** cross-fitted g gains below 0.005, and frequent keys
  gain no more than rare ones.
- The in-sample k = 0 against cross-fitted gap measures overfitting. It is not evidence of
  information.

After D5c this line of routing diagnostics closes. The next work is reusable computational
operations learned against aggregate prediction loss, memory refinement, and a two-block
architecture.

## T2 diagnostic D5c: recorded outcome (dev 3000-4999 sweep only; no confirmation set read)

Gains are in bits against T0. **u** is utility ranking, as ranked / replace-only routes; **g** is
one selective replacement per position (positions changed in brackets).

| arm, key | in-sample k = 0: u | g | in-sample k = 5: u | g | **cross-fitted k = 5: u** | **g** |
|---|---|---:|---|---:|---|---:|
| F1 B | +0.174 / +0.159 | +0.076 | +0.151 / +0.141 | +0.069 | **+0.007 / +0.005** | **−0.013** (10,925) |
| F1 C | +0.212 / +0.193 | +0.111 | +0.190 / +0.175 | +0.102 | **+0.008 / +0.006** | **−0.011** (10,977) |
| F3 B | +0.124 / +0.118 | +0.059 | +0.104 / +0.098 | +0.052 | **−0.009 / −0.004** | **−0.016** (8,578) |
| F3 C | +0.158 / +0.151 | +0.091 | +0.138 / +0.132 | +0.082 | **−0.007 / −0.002** | **−0.016** (8,876) |
| F3 G | +0.139 / +0.131 | +0.076 | +0.126 / +0.119 | +0.071 | **−0.009 / −0.004** | **−0.022** (9,213) |
| F3 H | +0.152 / +0.145 | +0.088 | +0.126 / +0.120 | +0.076 | **−0.007 / −0.005** | **−0.020** (9,290) |

**g's realised gain, in bits, by how often the chosen key was seen in the estimation data:**

| arm, key | estimate | seen once | 2-4 | 5-19 | **20 or more** | unseen (backoff) |
|---|---|---:|---:|---:|---:|---:|
| F1 C | in-sample k = 0 | +0.005 | +0.090 | +0.013 | **+0.003** | — |
| F1 C | cross-fitted | +0.000 | +0.001 | +0.002 | **+0.002** | −0.016 |
| F3 C | in-sample k = 0 | +0.005 | +0.074 | +0.010 | **+0.001** | — |
| F3 C | cross-fitted | +0.000 | −0.001 | +0.001 | **+0.001** | −0.017 |
| F3 B | in-sample k = 0 | +0.003 | +0.045 | +0.012 | **+0.000** | — |
| F3 B | cross-fitted | −0.000 | −0.002 | −0.004 | **−0.005** | −0.006 |

All six key and arm combinations are in `docs/tables/t2bound-*-10k.txt`.

**Against the fixed rules: the information is absent from these keys.**
- Cross-fitted g is negative for every key on both arms (−0.011 to −0.022), well below 0.005.
- Frequent keys gain no more than rare ones.
- **Even in-sample, with no shrinkage**, keys seen 20 or more times give +0.000 to +0.003. The
  large in-sample gains (up to 0.21 bits, beyond the single-substitution oracle) come almost
  entirely from keys seen 2-4 times: they memorise the evaluation data's own targets.
- So with estimation error removed, a key's mean preference, where it is well estimated, does
  not identify beneficial substitutions. **This is not sparsity.** More data for these keys
  would not help.
- The cross-fitted losses come mostly from unseen keys, whose backed-off estimates pick
  harmful replacements.
- **The two objectives:** targeting the decision directly (g) is no better than ranking by
  utility (u) once cross-fitted. Both fail for the same reason.

## T2 routing diagnostics: closed (D1-D5c)

1. Target-informed routing headroom exists at matched slots: 0.21-0.23 bits (D1).
2. Neither update size (D4) nor interactions on the decomposable subset (D3) explain why it is
   not captured.
3. No information set tested predicts the useful substitution:
   - none reaches 1.5× chance (D2, D5, D5b);
   - the information sets were static embeddings at two widths, the preceding-context summary,
     the T0 pass's attention and memory states (linear), token identity with and without the
     previous token, and the memory's discrete state;
   - richer information explains more of the utility's variance (0.03 → 0.20) but not the
     choice.
4. **Removing estimation error does not change this for the token and memory keys (D5c):** the
   headroom is target-specific at every granularity tested.

**What this does not rule out:**
- learning *rules* against aggregate prediction loss (reusable operations kept only if they
  lower held-out loss), rather than predicting individual retrospective utilities;
- improving the memory;
- computational depth: a second block whose input is the first block's state, judged by its
  prediction, not by routing credit;
- multiple heads;
- cooperative learning.

None of these was tested here. **The next phase leaves frozen-block routing credit and starts
from these directions.**

## Correction to the D5c reading (after the per-decision means were examined)

**The D5c reading above is wrong for key C.** The frequency breakdown was read from the
aggregate bins only. The per-decision means (`mean_nats`, already recorded) show the
pre-registered "sparsity limiting" pattern for C.

**Cross-fitted g, the mean realised gain per decision (nats), by how often the chosen key was
seen:**

| arm, key | seen once | 2-4 | 5-19 | 20 or more | unseen (backoff) |
|---|---:|---:|---:|---:|---:|
| F1 C | +0.023 (74) | +0.014 (1,322) | +0.021 (1,238) | **+0.048** (666) | −0.034 (7,677) |
| F3 C | +0.077 (66) | −0.008 (1,209) | +0.014 (1,136) | **+0.023** (475) | −0.048 (5,990) |
| F1 B | +0.010 (77) | −0.009 (1,642) | +0.005 (2,066) | −0.032 (2,859) | −0.027 (4,281) |
| F3 B | −0.020 (79) | −0.018 (1,360) | −0.033 (1,841) | −0.043 (2,015) | −0.030 (3,283) |

The aggregate bins agree for F1 C: +0.0011, +0.0016 and +0.0019 bits across 2-4, 5-19 and 20+.
That rise was in the table above and was misread.

**Corrected reading:**
- **For C, the information is present and sparsity limits it.** Cross-fitted gains per decision
  are positive for keys seen 5 or more times and largest for the most frequent. The negative
  cross-fitted totals come from decisions on unseen keys, whose backed-off estimates are
  harmful.
  - Acting only on seen keys would give +0.0047 bits (F1) and +0.0014 (F3) at 10k. Both are
    below the 0.01 threshold, and both are computed after the fact, so they are exploratory.
- **For B, the "information absent" reading stands:** frequent keys lose.
- **Withdrawn:** "this is not sparsity" and "more data for these keys would not help".
  - The evidence supports this instead: at 10k, with these keys and estimators, routing gains
    are at most about 0.005 bits.
  - For the token-plus-previous-word key, the gain per decision grows with how often a key is
    seen, so whether more data helps remains open. It is not shown, and it is not ruled out.
- G and H were not re-examined here: their per-decision means are in `docs/tables/t2bound-F3-10k.txt`.

**The series conclusion, qualified.** The tested information sets and estimators did not support
generalisable selective routing at the tested scale. This is not a claim that the
information is mathematically absent, or that more data cannot help. The series stays closed
as a research direction: its best realisable gain at 10k is about 0.005 bits.

## Correction: T2r1's "fresh" confirmation set had been read before

- T2 revision 1 called dev 9000-10999 "unread by any experiment so far". **That is false.**
  - Dev 7000-10999 is confirm2, which the v3 plan records as read by earlier v2 experiments.
  - `transformer/train.py` scores its "held" figure on the whole of `data-ts/dev.txt`, so every
    transformer run since has included these rows, and dev 11000-13958, in an aggregate number.
- No FBLOCK-TRACE decision was taken on those rows. T2r1 failed on its decision partition, so
  its verdict is unchanged. But its confirmation reads (F1 −0.0022, F3 −0.0033) were on
  previously read data, and must not be described as fresh.
- **The D4 note that "the dev rows after 11000 have not been read" is also false**, for the
  same transformer reason.
- **From here,** a sealed confirmation set is built fresh, story-disjoint from every earlier
  split (see QLM-BLOCK-PARITY-001).
