# QLM-REPRESENTATION-001: learning value representations by walking the read graph

**Status:** drafted 2026-11-29. Revised before any run (revision 1, at the end, supersedes the
arms, stopping rule, qualification and stage C below). Real-data engineering feasibility work at 1k
preceded the freeze: graph build, objective timing, and two sweeps at λ = 1, with training loss
only. No dev or select number was computed from a learned table.

**Background:** BLOCK-PARITY-001's primary results (`docs/results/block-parity-001-primary.md`).
Retrieval is the dominant shortfall at scale.
- At 100k, F1's reads save 0.18 bits; attention saves 1.89.
- The F1 − ATT-4 endpoint gap is +0.84 bits.

One difference between the two is that attention learns what a read returns, while Q-LM reads the
raw input embedding. This experiment tests that one difference in isolation. Addressing and routes
stay frozen, so READ is separated from FIND and the closed routing-credit series is not reopened.

## The question per stage

- **REP-001A (1k):** can learned values improve prediction at 1k?
- **REP-001B (10k):** is that improvement reproduced at 10k?
- **REP-001C (1k and 10k):** does alternating value and readout optimisation improve it further?

## The model and what is learned

**Base checkpoints:** the qualified `ckpt/fblock-F1-1k` and `ckpt/fblock-F1-10k` (BLOCK-PARITY-001).
- d = 32, 8,527 rows, V1 = 8,526.
- Threshold routes: top 4 with s > 0, weight s/(Σs + 1).

**Frozen:**
- the embedding (base state and addressing);
- addressing and routes;
- in A and B, the readout W.

**Learned:** the value table V, the vectors that reads return.
- It starts at, and is anchored to, V0 = the embedding.
- Only rows read in the training sentences move. Every other row stays at V0.

**The objective** is in nats, summed over training positions:

    F(V) = Σ_t [lse(z_t) − z_t[y_t]] + λ ‖V − V0‖²,   z_t = b_t + (A V)_t W_R

It is jointly convex in V with W and routes frozen, and its minimiser is unique for λ > 0.

**The optimiser** is the graph walk (`qlm_block::repr`, engine branch `engine/repr-infra`).
- It sweeps over colour classes. The rows in a class share no consumer position, so they are
  optimised in parallel, and the result is exactly the sequential walk in class order.
- Each row is updated by row-wise L-BFGS over its consumers only, with memory 8, gradient
  tolerance 1e-6 and at most 30 steps.
- Line searches require strict decrease; a step without decrease is rejected.
- Sweeps continue until a sweep lowers F by less than 1e-7 relative, or after 40 sweeps.

**The joint reference:** at the chosen λ, whole-table L-BFGS (memory 20, gradient tolerance 1e-4,
at most 2,000 steps) from V0.
- The walk qualifies if its final F is within 1e-5 relative of the reference's F, or below it.
- If the walk fails, it is reported as unqualified and the reference's table is evaluated instead.
  The walk's failure is a finding.

## Data roles (fixed now)

- **Training:** `data-ts/train-N` (the model's own training sentences, N = 1,000 or 10,000).
- **Choices:** dev 0-999, the FBLOCK fit split that already serves the training side's early
  stopping. λ (A and B) and the number of alternation rounds (C) are chosen there, by bits per word.
- **Report:** the select split (dev 1000-2999, 25,865 tokens), the same as BLOCK-PARITY-001.
- **Sealed:** confirm5. It is not read.
- **Not read:** dev 3000+.

## Arms and controls

| arm | what | stage |
|---|---|---|
| K0 | F1 unchanged (V = V0) | A, B (select bits already known: 6.537 and 5.499) |
| R3 | learned V at the chosen λ (graph walk) | A, B |
| R3-ref | learned V by joint L-BFGS at the same λ | A, B (qualification) |
| K1 | permuted change: V0 + the learned changes ΔV permuted among the moved rows (seed 0) | A, B: is the gain token-specific? |
| K2 | readout refit with V0 (no value learning), same refit as C | C: is the gain from extra readout fitting? |
| R3C | alternation: values (λ fixed from A/B) then readout refit, repeated; warm starts; V0 stays the anchor | C |

**λ grid:** {0.01, 0.1, 1, 10, 100}.
- Each λ is optimised to convergence and scored on dev 0-999.
- The best is chosen; ties go to the larger λ.
- Only the chosen λ is scored on select.

**The readout refit** (C and K2):
- the full W ((2d + 1) × V1), by L-BFGS-B from the current W;
- the mean negative log-likelihood over the training positions (`qlm.linear_nll_grad`);
- at most 300 iterations, early stopping on dev 0-999 (best iterate kept), as FBLOCK's own fit;
- no penalty.

**Rounds in C:** values, then readout, is one round. Up to 3 rounds; the best round is chosen on
dev 0-999, and only that round is reported on select.

## Measurements

**On select (bits per word):**
- every arm, broken down by position, frequency and retrieval eligibility (the BLOCK-PARITY groups);
- paired differences against K0 (C: against R3 and K2), with 95% intervals from 10,000 bootstrap
  resamples of select-split stories.

**Optimisation:**
- training F before and after, per sweep;
- sweeps; row statuses (converged, stalled, at the step budget);
- the work counters (positions, products, updates);
- wall time;
- the walk-against-joint gap in F and in V;
- the moved rows, and ‖ΔV‖ by frequency band.

## Readings (fixed now)

A difference **counts** if its interval excludes 0 and its size is at least 0.05 bits. The models
are deterministic: there is no seed range.

- **A:** R3 − K0 counts, negative → learned values improve prediction at 1k.
  - If it does not count, the answer at 1k is no, at this anchor and these frozen parts.
  - In that case, B still runs. At 1k, overfitting may dominate.
- **B:** the same at 10k.
  - **Reproduced** if B counts with the same sign as A.
  - If A did not count and B does, it is reported as **appearing with data**.
- **Token specificity:** if K1 − K0 is at least half of R3 − K0 in the same direction, the gain is
  mainly a shared shift, not token-specific values.
- **C:** R3C − R3 counts, negative → alternation helps beyond values alone. R3C − K2 must also
  count, or the gain is readout fitting.
- **Context, not a verdict:** each R3 select number is set beside TF-ATT-4 at the same size (6.598
  and 5.202) and against the 100k endpoint gap.

## Not in scope

- F3, whose memory makes F non-convex; a later stage.
- Learned query or key tables.
- Contextual values.
- Prioritised walk orders; another anchor or penalty.
- Any change to routes.

## Engineering feasibility (before freezing; training loss only, not a result)

**1k:**
- 14,124 training positions, 35,133 reads, 1,075 rows read; the most-read row has 2,136
  consumers; 23 colour classes.
- The objective takes 0.48 s.
- The first smoke script buffered its output and was stopped without reporting.
- After consumer-block parallelism in the engine, a sweep at λ = 1 takes 85 s. Training bits per
  position, including the penalty: 4.00 at V0, 3.68 after sweep 1, 3.66 after sweep 2.

## Revision 1 (before any run; supersedes the arms, stopping, qualification and stage C above)

This revision follows review: a small feasibility experiment first, with fast feedback.

**REP-001A (1k only first):**
- **K0:** the existing F1.
- **R3-lam1 and R3-lam10:** graph walks at λ = 1 and λ = 10. The grid is now these two values.
- **K1:** the chosen walk's changes, permuted among the moved rows.
- **REF:** joint L-BFGS at the chosen λ.
  - It keeps its own identity and is never substituted for R3. A walk that fails qualification is
    reported as such.

**Stopping (fixed now):** up to 8 sweeps, stopping early when a sweep lowers F by less than 1e-5
relative.

**After every sweep:** the table is scored on dev 0-999 and on select.
- The trajectory is reported, including whether most of the gain comes early.
- λ is chosen on dev 0-999 at the final sweep; ties go to the larger λ.

**Qualification:**
- REF counts as converged if its status is Converged, or Stalled at the floating-point floor
  (gradient norm under 10 × the 1e-4 tolerance), within 1,500 steps.
- Only against a converged reference is "the walk reached the joint optimum" (|ΔF| ≤ 1e-5
  relative) or a measured gap claimed.
- Otherwise: "reference not converged, no optimum claim."

**Work:** includes the full-objective evaluations between sweeps, and the gradient projections
(the engine now counts them).

**Identity:** every learned table is saved with its sha256, base checkpoint, research and engine
revisions, λ, sweeps and training-set hash. It is not yet a full derived checkpoint; that comes
before any table is used beyond these diagnostics.

**Breakdowns** (position, frequency, retrieval eligibility) are reported for every contrast.

**Stage C is deferred.** When it runs, its order is values then readout. K2 gets the same number
of readout refits, with the same rule, as R3C.

**The CONTEXT-001 2×2** (`docs/qlm-context-001-protocol.md`) uses R3 at REP-001A's chosen λ. Its
readout refit after learned values is C's first round, in the corrected order.

## Conduct notes (during REP-001A at 1k)

- **The launch.** The first launch, at 19:09:40Z, failed before running, because the output
  directory did not exist. The second, at 19:09:46Z, is the only run, and its log shows completed
  sweeps.
- **Select scores seen mid-run.** Per-sweep select scores are logged as the run goes, and λ = 1's
  were seen while λ = 10 was still running. No choice depends on them: the arms, the λ values, the
  stopping rule and the choice rule (dev 0-999 only) were committed before launch.
  - For later runs, per-sweep select scores are written to the results file but not printed until
    the run ends.
- **A finding outside this protocol, for later controls.** CONTEXT-001 stage 2 showed that
  refitting the checkpoint's readout alone, with FBLOCK's rule, improves F1-1k from 6.5365 to
  6.4431 bits on select.
  - REP-001A compares arms that share the checkpoint's frozen readout, so its comparison is
    internally matched.
  - Any later comparison involving a readout refit needs a matched refit control: stage C's K2,
    and the 2×2.

## Revision 2: REP-001D, shared corrections over learned classes (drafted before REP-001A reports; runs after it and STRUCTURE-001)

**Why.** With independent token rows at 1k, the walk lowers training F but worsens held-out loss
(λ = 1: select +0.205). A stronger anchor reduces the damage without helping. Sharing learning
across tokens is the alternative: the principle behind the lexical classes that made S0 and S2
strong.

**What.** For a token j in learned class c(j): v_j = e_j + u_c(j).
- The classes are S0's own: `v2/core.learn`, 256 classes, learned from train-N only. Unseen words
  form one class; END and START get their own rows.
- Routes and readout stay frozen, so F is affine in U and convex, and the same graph walk learns U.
  The engine's `ReadGraph::build_mapped` aggregates reads by class, and keeps the model's own
  values as a fixed part of each read.

| arm | value | question |
|---|---|---|
| K0 | e_j | baseline |
| R6-lam1, R6-lam10 | e_j + u_c(j) (class system seed 1) | do shared class corrections generalise? |
| R6-perm | the same, at R6's chosen λ, over a random class map with the same class sizes | is it the learned classes, or any sharing? |
| R7 | R6 chosen, then δ_j at λ = 10, anchored at e_j + u_c(j) | do token corrections help on top? |
| R8 | e_j + Σ_s u^s_c_s(j) over the four class systems (seeds 1-4), one block pass each in seed order | do multiple class systems help? |

**Stopping, choices and reporting:**
- the stopping rule is as in revision 1 (8 sweeps, or 1e-5 relative);
- R6's λ is chosen on dev 0-999, ties to the larger;
- the readout stays frozen throughout, so the comparison is internally matched;
- select is printed only after every choice;
- breakdowns, story-bootstrap contrasts against K0, and R6 chosen − R6-perm are reported.

**Readings:**
- **Class-shared corrections help:** R6 chosen − K0 counts, negative.
- **The learned classes matter:** R6 chosen − R6-perm also counts, negative.
- R7 and R8 are read against R6 chosen.

**First at 1k.** It runs at 10k only if 1k shows a counting improvement, or a trajectory that is
still improving on dev 0-999 at the sweep limit.

### Revision 2a (on review, before any REP-001D run)

- **Core first:** R6 (λ = 1, 10) and R6-perm. R7 and R8 run only after the core reports.
- **Frequency-matched R6-perm:** class labels are permuted among words within training-frequency
  bins (floor log2 count). Every class keeps its size exactly and its frequency profile
  approximately.
- **Added contrasts:** R7 − R6 chosen, and R8 − R6 chosen.
- **Not to be over-read:** the four class systems in R8 differ by clustering seed, not by any
  learned relationship type.
