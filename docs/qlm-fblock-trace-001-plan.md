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

## T2 revision 1 (PROPOSED, not run; awaits approval)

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
