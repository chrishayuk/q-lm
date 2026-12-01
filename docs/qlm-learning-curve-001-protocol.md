# QLM-LEARNING-CURVE-001: why Q-LM gains less from more data (protocol)

**Status: FROZEN 2026-11-30T07:01:25Z**, after the advisor's review (section 6) and check 1, and before any stage-0 or
later run. Changes after this point are dated revisions.

**The question:** why does Q-LM learn more from little data than a transformer, but gain less from
additional data? The objective is the slope of the learning curve and the component responsible,
not parity at one size.

**Scope:**
- one block, one attention channel, the BC mechanism (ATTENTION-LEARN-003);
- no new attention mechanisms, no representation learning;
- confirm5 sealed; every choice on dev 0-999; report on select (dev 1000-2999).

## 1. Review of existing measurements

**What is already controlled:**
- **Vocabulary:** 8,525 words, the same file and hash at every size.
- **Nested data:** train-1k ⊂ train-10k ⊂ train-100k are prefixes of `data-ts/train.txt`
  (verified by hash). Q-LM reads `train.txt[:N]`; the transformer reads `train-N.txt`. So nested
  subsets at any N are available.
- **Evaluation:** the same dev and select sentences at every size.

### Reusable as they stand

| measurement | sizes | reusable as |
|---|---|---|
| TF-ATT-1, TF-ATT-4 (and TF-FULL-4), 3 seeds, 6,000 steps × 64, width 128 | 1k, 10k, 100k | the transformer reference ladder at a **fixed number of sentence presentations** (384,000 at every size). This is not matched compute, and not matched to Q-LM |
| TF-ATT-4, TF-FULL-4 at 24,000 steps (3 seeds) | 100k | the training-length sensitivity at 100k: ATT-4 gains 0.155 |
| transformer `.curve` files (bits every 250 steps) | all | loss against presentations, descriptive (scored on dev, not select) |
| BC-10k: 5.2574, d = 32, attention and readout fitted on all 10k | 10k | one clean point of a d = 32 ladder |
| BC-100k, B-100k, U-100k: fitted on 15k sentences | 100k | the N_fit = 15k cell at 100k representations, with frozen attention for stage 3 (`ckpt/fblock-F1-100k-att-learnBC`) |
| F3 15k → 40k readout: +0.126; CONTEXT-001 refits | 1k, 10k, 100k | evidence that Q-LM checkpoint readouts are budget-limited and not at their optimum |

### Confounded

| measurement | confound |
|---|---|
| **Q-LM original ladder (6.537, 5.499, 5.016)** | width 32 → 64 at the 10k → 100k step; readout on all N at 1k and 10k but 15k at 100k; checkpoint readouts short of their optimum (refits gain 0.093 at 1k, 0.020 at 10k) |
| **BC 10k → 100k gain (0.610)** | width 32 → 64; fitting 10k → 15k (not 100k); attention learned warm from different checkpoints |
| **Transformer 10k → 100k gain** | fixed presentations: about 43 epochs at 10k, 4.3 at 100k. At 100k it is undertrained (24k steps: +0.155 for ATT-4; ATT-1 untested). Its slope is, if anything, understated |
| **Holdback** | the transformer trains on 0.9N, Q-LM on N. The cost was measured at 0.017 (FULL-4, 100k), so this is disclosed, not corrected |
| **Compute** | the transformer's presentations are fixed across sizes; Q-LM's grow with N. Neither curve is at matched compute, and presentations are not compute |
| **Width** | Q-LM 32 or 64; the transformer 128 (TF-FULL-4 at width 64 exists: 7.736, 5.518, 4.320) |

### What the existing numbers already say (descriptive)

Bits gained per tenfold increase in data:

| model | 1k → 10k | 10k → 100k | ratio |
|---|---|---|---|
| Q-LM original | 1.038 | 0.483* | 0.47 |
| TF-ATT-1 | 1.864 | 0.938 | 0.50 |
| TF-ATT-4 | 1.396 | 1.026 | 0.73 |

\*Confounded as above.

**Q-LM's slope does not decay faster than the one-head transformer's.** It is about half as steep
at both steps. The deficit is in how much Q-LM gains per tenfold at every scale, not only beyond
10k. That points at something present from 1k, so the curve has to start at 1k.

## 2. Design

**Fixed throughout:**
- vocabulary;
- PPMI-SVD representations (`v6/embed.py`, as for the existing checkpoints): input embeddings,
  values (= input embeddings in F1), and addressing vectors eq1 (the first 16 dimensions,
  renormalised, then 1);
- the candidate set (every earlier word), one block, bands (1, 3, 7);
- BC learned from exactly uniform, with the alternating rule of ATTENTION-LEARN-001 to 003 and at
  most 3 rounds;
- the same early stopping and admissibility rules.

**Width is fixed within a ladder.** The primary ladder uses d = 64 (as at 100k). A d = 32 control
ladder matches the 10k results.
- Neither is the transformer's width, which is 128.
- So the comparison is between learning curves of two differently sized models, not of matched
  capacity.

**Every cell is fitted from scratch against its own representations.**
- PPMI-SVD representations built from different N are different coordinate systems.
- So attention starts from exactly uniform (relevance 0) and the readout from W = 0 in every cell.
- No learned parameter is transplanted between representations.
- **BC's first attention step uses its own cell's U readout**, itself fitted from W = 0, as in
  ATTENTION-SCALE-001. From W = 0 every logit is equal, and the readout gives attention no credit. The only exception is the
  supplementary cell of stage 3, which keeps the 100k representations its attention was learned
  on.

**One change from earlier experiments, declared now:** the readout starts from W = 0 at every size,
because the new sizes have no checkpoint readout to warm-start from.
- Readout fits therefore run up to 1,000 iterations, not 300. This is a fixed budget for all cells.
  Admissibility is unchanged: an iteration-cap stop is inadmissible.
- **Checks before stage 1** (the qualification). If any fails, stop and revise this protocol:
  1. **Native path:** one complete BC-100k round of ATTENTION-SCALE-001 (attention step, then
     readout step) re-run on the native attention-step path must reproduce the recorded numpy
     round: the same dev trajectory and chosen iteration, and the same readout result to 1e-4
     bits (`v6/native_round_check.py`).
     - **Passed** (2026-11-30): identical trajectory, chosen iteration 40, the same 76 training
       evaluations; parameters within 8.7e-10; readout dev 4.765732 both ways
       (`docs/tables/native-round-check-100k.json`).
     - **Measured total time:** the attention step 1,160 s → 233 s (5.0×); the full round 1,434 s →
       471 s (3.0×). The native readout fit (237 s) is now half of a round.
  2. **W = 0, uniform:** at 10k, d = 32, U from W = 0 must reproduce the warm-started U (5.3371)
     within 0.005.
  3. **W = 0, full BC:** at 10k, d = 32, the complete BC alternating trajectory from W = 0 (up to
     3 rounds) must be admissible and reproduce BC-10k (5.2574) within 0.005. Equal starting
     readouts do not guarantee equal alternating learning.
  - **Checks 2 and 3 FAILED (2026-11-30T07:16Z); stage 1 was not started**
    (`docs/tables/lcurve/check-10k-d32.{json,log}`).
    - The representations were identical to F1-10k's (gap 0), and native and numpy agreed to
      4e-14.
    - U from W = 0 scored 5.3916 (+0.055 against the warm start); BC scored 5.2110 (−0.046). Both
      were admissible.
    - **Cause:** every readout fit overfits (dev reaches a minimum, then rises). The unpenalised ML
      readout is regularised only by early stopping, so its result depends on the optimisation
      path from its start. At 10k the effect is about 0.05 bits, the size of the threshold.
    - BC − U itself moved: −0.180 here, against −0.080 in ATTENTION-LEARN-003.
    - BC's 5.2110 is **not a new result**: initialisation was not a registered choice, and
      choosing it by select would be selection on the report split.
    - A revision is needed before stage 1 (section 7).

**Notation:** N_rep is the sentences the representations are built from; N_att and N_ro are the
sentences the attention and readout are fitted on.

### Stage 0: preparation (minutes)

- Embeddings at d = 64 for N ∈ {1k, 2k, 5k, 10k, 20k, 40k}, and d = 32 for {2k, 5k, 20k, 40k}.
  100k exists at both widths.
- `train-N.txt` prefixes for the transformer.

### Stage 1: the matched Q-LM curve (primary)

- N ∈ {1k, 2k, 5k, 10k, 20k, 40k, 100k} with N_rep = N_att = N_ro = N, d = 64.
- Arms U (uniform plus readout) and BC at each N.
- BC − U at each N is the attention-learning contribution, as a function of data.

### Stage 2: transformer references

- TF-ATT-1 and TF-ATT-4 at 2k, 5k, 20k and 40k, 3 seeds, under the existing 6,000-step rule:
  24 runs, about 5 minutes each on MPS.
- **Training-length control:** TF-ATT-1 at 24,000 steps at 40k and 100k (3 seeds), and TF-ATT-4 at
  40k.
- The slope comparison reports both the fixed-step reference and the better of the two budgets,
  so that a transformer slope is not understated by undertraining.

### Stage 3: which component's gain decays (factorial at both tenfold steps, d = 64)

At each step, (lo, hi) = (1k, 10k) and (10k, 100k).

**Factors, each at lo or hi:**
- N_rep: the representations;
- N_att: the sentences of the attention steps;
- N_ro: the sentences of the readout steps.

The alternating rule is unchanged: attention steps are fitted on N_att and readout steps on N_ro,
up to 3 rounds. Every cell is fitted from scratch on its own representations.

**The full 2³ factorial at each step:** 8 cells, of which 2 (all lo, all hi) are stage-1 cells.

| cell (rep, att, ro) | isolates |
|---|---|
| hi, lo, lo | representations only |
| lo, hi, hi | fitting only |
| hi, lo, hi | readout data, with better representations |
| hi, hi, lo | attention data, with better representations |
| lo, hi, lo and lo, lo, hi | attention or readout data alone |

**Estimated:** each factor's main effect and the interactions. A positive representation × fitting
interaction means better representations need more fitting data to pay off: the cooperative effect.

**Order:**
- the 1k → 10k step first (cheap);
- at 10k → 100k: (hi, lo, hi), (hi, hi, lo), (lo, hi, hi), (hi, lo, lo), then the rest.

**Supplementary, not a factorial cell:**
- BC-100k's attention, fitted on 15k with the 100k representations, is frozen with the readout
  refitted on 100k sentences.
- It reports how much of last night's 4.6474 was the readout's data limit.

### Stage 4: width control (d = 32)

- Stage-1 cells at 1k and 100k; 10k exists as BC-10k, and is re-run under the W = 0 rule for
  consistency.
- This gives the width × size interaction at the two ends.

### Deferred (not in this protocol)

These either need new mechanisms or depend on what this protocol finds:
- separating values from addressing vectors;
- refining representations against prediction;
- an end-to-end-matched compute curve.

## 3. Measurements

- **Select bits per word** for every cell, with the BLOCK-PARITY-001 breakdowns (position band,
  frequency, retrieval eligibility).
- **Story-bootstrap 95% intervals** for every contrast between adjacent sizes and every
  factorial contrast.
- **Slopes:**
  - bits gained per doubling of N, between adjacent sizes;
  - per tenfold, at 1k → 10k and 10k → 100k;
  - the same for the transformer references, on the seed mean with the seed range.
- **Four separate axes**, never merged:
  1. unique observations: training sentences and tokens;
  2. total token presentations:
     - Q-LM: positions processed, summed over every loss evaluation, plus the embedding count pass;
     - the transformer: steps × batch × tokens;
  3. cumulative wall-clock time;
  4. CPU time (process user and system) and estimated arithmetic (FLOPs).

  A model that needs fewer observations but presents them many times is not, for that reason,
  cheaper to train.
- **Marginal improvement:**
  - per additional 1,000 sentences;
  - per additional CPU-second: Q-LM's cumulative CPU time to fit, including embeddings;
  - per additional analytic FLOP, for both models (the transformer at 6 × parameters × tokens
    presented, plus attention; Q-LM counted from its matrix products and evaluations).
  - The transformer's MPS seconds are recorded but not equated with CPU seconds.
- **Per-cell cost:** wall clock, evaluations and positions per second for each attention step and
  readout fit, and peak memory.
- **Representation pressure** (a diagnostic only, not evidence that refining representations would
  improve prediction or generalisation): the norm of the readout's gradient with
  respect to the input embedding and the read, per position, at each N. It shows how much the
  frozen representations "want" to move, without moving them.

**Execution:**
- **Native Rust:**
  - the attention-step vocabulary forward pass and credit (`linear_nll_grad_input`, validated
    2026-11-30: parity 1.3e-14, 5.4× faster);
  - readout fitting;
  - select scoring (cross-checked against numpy at 1e-6 per arm).
- **numpy:** the attention scores and the attention-parameter gradient (the reference).
- **Recorded per run:** engine revision, module path, sha256 and backends, as in
  ATTENTION-SCALE-001.
- **Runner:** `v6/lcurve.py`, one cell per invocation.
  - The cell asserts that its rebuilt representations equal the qualified checkpoint's where one
    exists (1k and 10k at d = 32; 100k at d = 64).
  - It checks native against numpy at its first evaluation.
  - It scores each arm through the engine from a checkpoint (`ckpt/lcurve/`).
  - Embeddings: `v6/embed.py --svd-only` (unchanged SVD output, with its cost recorded).
- **Timing integrity:** transformer runs never overlap a timed Q-LM cell, so wall-clock and CPU
  measurements are not shared.
- **Operational:** per-cell state, atomic writes and resume. Each stage has a wall-clock budget,
  with deadline stops recorded as incomplete.

## 4. Readings (pre-registered)

1. **The slope gap:** whether BC's gain per tenfold (stage 1) is below the transformer's at both
   steps, against both transformer budgets. Descriptive, with intervals on the Q-LM differences.
2. **Undertraining or capacity:** whether stage 1 at 100k (N_fit = 100k) improves on the 15k-fitted
   4.6474 by a counted margin (interval excluding 0 and size ≥ 0.05).
   - If it does, and the gain-per-doubling from 40k to 100k is not smaller than from 20k to 40k,
     the 100k shortfall was (partly) undertraining.
   - If it plateaus, the fixed representations or the mechanism limit it.
3. **The decaying component** (stage 3): which of representations, attention fitting and readout
   fitting accounts for the larger share of the drop in gain from the first step to the second. A
   share is read only if its contrast counts at the step where it is larger.
4. **The cooperative effect:** whether the representation × fitting interaction is positive at
   either step.

**A plateau is not read as a capacity limit** unless optimisation and regularisation are checked at
that cell:
- every fit admissible, with no binding iteration budget;
- a fourth round, run as a control;
- the readout with an L2 penalty chosen on dev 0-999. The ML readout has no penalty and relies on
  early stopping.

Without these checks, a plateau is reported as unexplained.

**Single-head parity at 100k** (BC ≤ 4.472 with N_fit = 100k) is recorded, but it is a by-product,
not the objective.

## 5. Cost (estimated; measured per cell as it runs)

**Q-LM, using the native attention step:**
- the 100k matched cell is about 3 to 4 CPU-hours (pairs at 100k: about 8.5M; readout fits on 1.33M
  positions);
- 40k: about 1.5 hours; the cells from 1k to 20k: about 1.5 hours together;
- stage 3: about 6 hours;
- stage 4: about 4 hours.

The total is about 16 CPU-hours, run serially (each fit uses every core). Peak memory is about
20 GB at 100k.

**Transformers:** about 4 hours on MPS, which can run alongside the Q-LM fits.

**Order, if the budget is cut:** stage 0, then stage 1 (the 100k cell last), then stage 2, then
stage 3 at 10k → 100k, then stage 3 at 1k → 10k, then stage 4.

## 6. Decisions (advisor review, 2026-11-30)

1. **Primary width:** 64; 32 is the control. Both are distinct from the transformer's 128.
2. **Transformer training:** 6,000 steps is the reference; extended training is a sensitivity
   control. Fixed presentations are not described as matched compute.
3. **W = 0 readout start:** approved, subject to the three checks before stage 1.
4. **The factorial:** the primary factorial uses consistent lo and hi budgets for all three
   factors. The 15k-fitted BC-100k is supplementary only.
5. **No parameter transplant** across representations.
6. **Representation pressure** is a diagnostic only.
7. **No plateau is read as capacity** without the optimisation and regularisation checks.

## 7. Revision needed (open, 2026-11-30)

The readout rule must be made independent of its starting point before a learning curve over N
can mean anything. An early-stopping point that depends on the path cannot be compared across
sizes.

**Proposed:** replace the early-stopped ML readout with an L2-penalised ML readout fitted to
convergence. Its objective is strictly convex, so the optimum is unique and independent of the
start.
- λ is chosen on dev 0-999 from a fixed grid at each N.
- The penalty applies to the weights, not the bias row.

**Qualification for the revision:** at 10k, d = 32, U from W = 0 and from the warm start must reach
the same dev and select within 1e-3 at the chosen λ. BC's alternating steps would then use the
penalised readout throughout.

**Consequence for earlier results:** every ATTENTION-* contrast used early-stopped readouts with a
shared warm start rule, so each one was matched within its experiment. Their sizes, however, are
now known to depend on that rule at the 0.05-bit level. This qualifies ATTENTION-LEARN-001 to 003
and ATTENTION-SCALE-001, without reversing their directions.

### 7.1 Advisor decision (2026-11-30): revision approved, with amendments

Approved: the L2-penalised readout, fitted to convergence, before any learning-curve run. The failed
qualification is a finding. Every existing result is kept. The exploratory BC 5.2110 is not
promoted.

The advisor's requirements:
- **Objective:** mean NLL plus an L2 weight penalty.
- **Bias identifiability:** use a zero-mean bias constraint, or regularise the bias separately. Do
  not claim strict convexity with unrestricted, unpenalised biases.
- **λ:** a fixed logarithmic grid, initially 1e-6 to 1, chosen only on dev 0-999.
- **Fitting:** to numerical convergence, not dev early stopping. Register objective and gradient
  criteria; a fit that hits the iteration cap is incomplete.
- **Readout qualification:** fit from zero and from the warm start, and compare:
  - the objective;
  - the predicted distributions;
  - dev loss;
  - the parameters, after resolving the gauge.
- **The full BC alternating process is qualified separately:** a unique readout optimum does not
  make the coupled attention-and-readout process unique.
- **A uniform-only repeated-refit control,** to separate attention gains from extra readout
  optimisation.
- **Fixed-λ and dev-selected-λ comparisons** on the learning curve, where practical.
- **Native Rust** for the penalised objective and gradient, with finite-difference and reference
  parity tests.
- **Cost:** confirm5 stays sealed, and total learning cost includes the λ search.

### 7.2 Finding while implementing: an unpenalised bias has no finite optimum here

For a class c with no training occurrences, the bias gradient of the mean NLL is mean_n p_nc > 0 at
every point. The objective therefore has no stationary point: it decreases forever as b_c → −∞.
- A zero-mean constraint does not fix this. It removes the softmax's additive gauge, but not the
  divergence: the unseen classes fall and the seen classes rise to keep the mean at zero.
- "Numerical convergence" would then stop where mean p_c falls below the gradient tolerance. So the
  fitted unseen-word probabilities would be set by the tolerance, which is the same kind of
  arbitrariness that early stopping had.

The vocabulary (8,526 classes) is fixed at 100k, so the problem is large at small N:

| N | classes unseen in training | dev 0-999 tokens with an unseen target | select |
|---|---|---|---|
| 1k | 7,305 | 6.9% | 8.1% |
| 2k | 6,657 | 4.8% | 5.4% |
| 5k | 5,642 | 3.3% | 2.9% |
| 10k | 4,737 | 1.8% | 1.45% |
| 20k | 3,984 | 0.92% | 0.80% |
| 40k | 2,828 | 0.44% | 0.33% |
| 100k | 1,229 | 0.09% | 0.14% |

**How much the unseen words cost now (10k, select).**
- Each unseen-target token costs about 21.4 bits.
- Together, they add **0.31 bits** to the 10k select mean, 6% of the loss.
- Their cost is essentially the same under every start: BC warm 0.3105, BC zero 0.3085, U zero
  0.3085. So **the initialisation effect in checks 2-3 is in seen words**, not unseen ones.
- The warm start (FBLOCK's Gaussian readout, then early-stopped ML) leaves weight columns of norm
  about 1,870 for words never seen in training, against about 43 from zero. Early stopping keeps
  whatever the start put there.
- At 1k, unseen targets are 8% of select. How the readout treats unseen words is therefore part of
  the learning curve's shape, and must be one registered rule for all N.

**Decision needed (advisor): how the bias row is regularised.** The native kernel supports all of
the following options: `qlm.linear_nll_grad_l2(X, y, W, lam_w, lam_b)`.

- **(a) One λ for all parameters** (λ_b = λ_w): standard multinomial ridge.
  - The one grid is unchanged. The minimiser exists, is unique, and has zero-mean bias
    automatically (summing the stationarity condition over classes gives λ Σ b = 0).
  - **Confound:** the bias penalty pulls every class towards uniform. At the larger λ that small N
    may choose, this also smooths the unigram, so weight shrinkage and unigram smoothing are tied
    to one number.
- **(b) A separate fixed λ_b, the same at every N** (for example 1e-6).
  - Weight shrinkage is cleanly separated. But λ_b sets the probability mass on unseen words
    (at equilibrium, mean p_c = λ_b |b_c|) without any data choosing it. At 1k, that mass governs
    8% of the tokens.
- **(c) λ_b chosen on dev too,** as a second grid axis (or coordinate-wise: λ_w first, then λ_b at
  the chosen λ_w).
  - Both are data-chosen. This costs about twice the λ search of (a).

**Recommendation: (c), coordinate-wise.** The unseen-word mass is a quantity the data should
choose at each N, as λ_w is. Mixing it into λ_w (a) or fixing it arbitrarily (b) would put an
unexamined smoothing choice into the learning curve. In every option, the bias penalty also gives
zero mean at the optimum, so the zero-mean requirement is met without a separate constraint.

### 7.3 Registered fitting rule (pending the 7.2 decision)

**Objective:** f(W) = (1/n) Σ −log p(y | x) + (λ_w/2)‖W[:D]‖² + (λ_b/2)‖W[D]‖² (nats), with
λ_w > 0 and λ_b > 0. It is strictly convex and coercive, so its minimiser exists and is unique.

**Optimiser:** L-BFGS-B (maxcor 20), gtol 1e-7, ftol 1e-14, maxiter 5000.
- A fit is **complete** only if it stops for convergence and its final ‖∇f‖∞ ≤ 1e-5.
- Otherwise it is **incomplete**: the iteration cap, a line-search failure with a larger gradient,
  or the deadline.
- Dev is evaluated only to choose λ, never to stop a fit.

**λ grid:** λ_w ∈ {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1}, and λ_b on the same grid under (c).
- Each λ is fitted starting from the solution at the next larger λ, which is valid because each
  optimum is unique; the qualification below tests this.
- Choose by dev 0-999 bits. A tie within 1e-4 goes to the larger λ. If the chosen λ is at an end
  of the grid, extend the grid by one decade in that direction, and record that the grid was
  extended.

**Readout qualification (10k, d = 32, uniform attention, at the chosen λ):** fits from W = 0 and
from the warm start must both be complete and agree on:
- the objective, within 1e-9 relative;
- dev 0-999 and select bits, within 1e-4;
- the mean KL divergence between their predictive distributions on dev 0-999, within 1e-5 bits;
- the parameters, max |ΔW| / max |W| ≤ 1e-3 (no gauge remains once the bias is penalised).

If any comparison fails, stop and report.

**BC alternating-process qualification (10k, d = 32), separate from the above:**
- Run BC from uniform attention twice: once with the first readout from W = 0, once from the warm
  start, both under the penalised readout and the chosen λ.
- Compare the chosen-round dev and select (registered tolerance 0.005 bits, the noise floor
  already used in check 2-3), the learned attention parameters, and the number of rounds.
- If they disagree beyond 0.005, the coupled process is path-dependent. That is reported as a
  finding, and the learning curve then fixes one registered start (W = 0) for every N and arm.

**Uniform repeated-refit control (10k):** U's readout is refitted the same number of times as BC
has rounds, with attention held uniform. With a unique readout optimum each refit should change
nothing. The control checks this, and confirms that BC − U does not include extra readout
optimisation.

**Learning-curve reporting:** at every N, report both:
- **dev-selected λ:** the primary result;
- **fixed λ:** the value chosen at 10k, used at every N, as the control that separates learning
  from changes in regularisation.

**Cost** is recorded per fit (wall, CPU, evaluations, positions presented). The λ search is counted
in each cell's total learning cost.

**Engine** (qlm-engine-track): `linear::nll_grad_l2` and `qlm.linear_nll_grad_l2`.
- It is tested against a naive implementation (1e-13) and finite differences (1e-8), including the
  bias row.
- At zero penalty it reduces exactly to the unpenalised kernel, and it is deterministic.
- A numpy reference parity check on real 10k states is part of the qualification run.

### 7.4 Advisor decision: option (c), and the registered search (2026-11-30, before any qualification run)

**Decision:** option (c). Weight and bias penalties are both strictly positive, and both are chosen
on dev 0-999. The finding that an unrestricted unseen-class bias has no finite optimum is accepted.
This supersedes the 7.2 options and completes 7.3.

**Search** (`v6/pread.py`):
- **Grid:** {1, 1e-1, …, 1e-6} on each axis.
- **Order:** each sweep runs in descending λ, and each fit warm-starts from the fit at the next
  larger λ in the same sweep. Each optimum is unique, so the start affects only time, not the
  result; the qualification tests this.
- **Sweep 1:** λ_w over the grid at the registered initial **λ_b = 1e-4**.
- **Sweep 2:** λ_b over the grid at the chosen λ_w.
- **Sweep 3:** λ_w over the grid again at the chosen λ_b (the interaction check). Its choice is
  final, and any change from sweep 1 is reported.
- **Choice:** only complete fits may be chosen. Choose by dev 0-999 bits; a tie within 1e-4 goes to
  the larger λ.
- **Extensions:** if the choice is at a grid end, extend that axis by one decade. At most two
  extensions per axis and direction. A choice still at the end after that is reported as such.
- **Budget:** at most 60 fits per cell, plus the cell's deadline. If the search exhausts the budget,
  the cell is incomplete.
- **Not guaranteed optimal:** coordinate-wise selection is not claimed to find the global optimum
  over (λ_w, λ_b). A full 2-D grid is used only if the coordinate search proves unstable, which the
  qualification below checks.
- **Cost:** every fit's wall time, CPU time, evaluations and positions presented are summed into
  the cell's cost.

**Use in BC and U (frozen):**
- At each N, (λ_w, λ_b) is chosen once, on U's states (uniform attention).
- The same pair is used for U's readout and for every readout step of BC's alternating rounds. It
  is never re-chosen per round or per arm.
- This keeps BC − U a comparison at one regularisation. The attention step's objective is unchanged:
  the penalty does not depend on the attention parameters.
- Every readout fit, in every arm, starts from W = 0, except where the qualification registers
  otherwise.

**Qualifications at 10k, d = 32** (`v6/ro_qual.py`), replacing the BC item of 7.3:
1. **Reference parity:** the native penalised objective and gradient against a numpy implementation
   on the real 10k states, at the chosen pair (relative 1e-10 for the objective, 1e-8 for the
   gradient).
2. **Readout start-independence** (the 7.3 criteria), at the chosen pair. Starts:
   - W = 0;
   - the warm start, `ckpt/fblock-F1-10k`'s readout (FBLOCK's Gaussian start, then early-stopped
     ML), which is the start of checks 2-3.
3. **Uniform repeated refit:** U's readout is refitted 3 times in a row, each from the previous
   solution. Select must change by ≤ 1e-4 and the objective by ≤ 1e-9 relative.
4. **BC coupled-process qualification.** With a unique readout optimum, BC's readout start cannot
   matter, which makes the 7.3 BC item vacuous. What remains path-dependent is the **attention
   step**, which still stops early on dev. BC is therefore run twice, both with penalised readouts
   at the chosen pair:
   - from uniform attention (p = 0);
   - from a registered perturbation of the learned entries: N(0, 0.1²), seed 1.

   It passes if the chosen-round dev and select agree within 0.005 bits. The chosen rounds and the
   learned parameters are reported. A failure is reported as a finding (the coupled process is
   path-dependent); the curve then fixes p = 0 as the registered start for every N.
5. **Coordinate-search stability:**
   - the search is run from W = 0 at sweep starts;
   - its chosen pair's dev is compared with the neighbouring grid points of a 3 × 3 block around
     it.
   
   If a neighbour beats it by more than 1e-4 dev bits, the coordinate search is unstable and the
   full grid is used.

**Learning-curve diagnostics**, for Q-LM and the transformer on identical token populations. Each is
reported on select at every N:
1. Overall bits.
2. **Seen-target and unseen-target bits:** "unseen" means a target class with no occurrence in that
   cell's readout-training sentences. Both their means and their contributions to the overall mean
   are reported.
3. **The fixed common set:** select tokens whose target occurs in the first 1,000 training sentences
   (the smallest corpus). It is the same token population at every N and for every model.
4. **Mean probability mass on unseen classes,** Σ over unseen c of p_c, averaged over select
   positions.
5. **A smoothed unigram baseline at every N:** a Lidstone p(c) = (n_c + a) / (n + aV), with a chosen
   on dev 0-999 from {1e-3, 3e-3, …, 10}, scored on the same populations.

The transformer must be scored per token on the same select tokens and the same 8,526-class
vocabulary, and its unseen and common sets are defined from the same sentences. That is verified in
stage 2 before any comparison.

**Conduct note:** one timing probe was run before this registration: two fits at 10k, at
(λ_w, λ_b) = (1e-3, 1e-4) and (1e-5, 1e-4), from W = 0, with dev printed. It measured iterations
and time only. It chose nothing, and its dev values are not used.
- **Probe result:** both fits were complete.
  - (1e-3, 1e-4): 120 iterations, 165 s, dev 6.894.
  - (1e-5, 1e-4): 380 iterations, 705 s, dev 5.408.
  - Small λ is the slow end. The whole qualification is estimated at 5-6 hours on 12 cores.

**Readout starts inside the qualification:**
- The search, the W = 0 fit and the block fits start as registered above.
- BC's readout steps start from the previous round's W, and the repeated refits from the
  previous solution. That is valid only because the start-independence qualification (2) runs
  first: the runner stops if it fails.
- The same rule then applies to the learning curve, where U fits from W = 0 and later readout steps
  start from the previous solution.

**Preserved:** checks 2-3 (failed), their tables and their checkpoints are kept unchanged. The BC
5.2110 is not promoted.

### 7.5 Amendment: the 10k qualification as it will run (2026-12-01, before any qualification run)

**Status:** FROZEN at this commit, at the advisor's instruction ("prepare and freeze the 10k
qualification protocol"). It amends 7.4 and does not replace it: everything in 7.4 holds unless it is
changed here. It is not yet authorised to run (no multi-hour runs this morning).

**Why amend:**
- The overnight exploration (`docs/results/overnight-2026-12-01.md`, EXPLORATORY) fitted penalised
  readouts at 10k. It consulted dev 0-999 and read select for λ_w ∈ {1e-5, 3e-6, 1e-6} and λ_b ∈ {1e-5,
  1e-6}, and its λ_w choice was at its grid edge.
- The 4-head transformer comparison has since been read against every seed
  (`docs/tables/explore/tf-seed-compare.json`).

**Conduct, stated in advance:**
- The qualification's choices are made by the registered 7.4 search. No overnight value is used as a
  choice or a start.
- 10k select is therefore **not blind**: it has been read for closely related configurations. The
  qualification establishes that the rule is well defined, reproducible and start-independent. Its
  select numbers are descriptive, and only confirm5 (sealed) is a blind test.

**Changes to 7.4:**
1. **The fit:**
   - Every untied penalised fit uses the exact √m collapsed fit: `pread.fit_pre` (center and scale off,
     √m on), or its native twin `pread.fit_native` (engine `linear_grouped_nll_grad_l2`, rescale on).
     They use the same coordinates and objective, and the parity check below compares them.
   - It is the same objective in a change of variables, so 7.4's criteria are unchanged.
   - Completeness is judged on the full, ungrouped objective (‖∇f‖∞ ≤ 1e-5).
   - Check 1 (reference parity) is run for this kernel.
2. **The grid below 1e-6 is 7.4's extension rule, made explicit:**
   - if λ_w is chosen at 1e-6, sweeps extend to 1e-7 and then 1e-8 (at most two extensions);
   - the same for λ_b;
   - a choice still at 1e-8 is reported as at the edge.
   - With the overnight trend, an extension is expected. It is not a reason to stop.
3. **BC:**
   - up to 3 alternating rounds from p = 0, the round chosen on dev among admissible rounds, round 0
     included;
   - attention step: L2 λ_M = 1e-2 on M, λ_q = 1e-3 on qb, L-BFGS-B to convergence. These are the
     overnight 1k values, fixed in advance and not tuned at 10k.
   - The 7.4 perturbation run (seed 1) is unchanged.
4. **B (distance only)** is added: the same rounds with only the band biases learned. It gives
   BC − B (content) and B − U (distance), as sequential contrasts, not a unique decomposition.
5. **No per-block readout penalty:**
   - The overnight read-block penalty is exploratory: it helped at 1k and hurt at 3× at 10k.
   - The qualified readout uses one λ_w on all weight rows.
6. **Transformer comparison:**
   - TF-ATT-1 and TF-ATT-4 at 10k, seeds 1-3, on the 25,865 select tokens. Reported per seed, as a
     seed mean, and against the seed range.
   - Uses BLOCK-PARITY-001's frozen story bootstrap and its counting rule: the interval excludes 0,
     |size| ≥ 0.05, beyond the seed range.
   - **Wording rule:**
     - if the interval against the seed mean spans 0 and the difference is inside the seed range, the
       result is called "comparable", never "ahead", "parity" or "equivalent";
     - "better" or "worse" requires the counting rule.
   - Retrieval-eligible and not-eligible tokens are reported separately. Retrieval-eligible prediction
     is not described as identity copying.
7. **Tied readout: a registered secondary.** It is not part of pass or fail.
   - The objective: f = mean NLL + λ_w/2 ‖W_C‖² + λ_t/2 ‖W_R − β Eᵀ‖² + λ_b/2 ‖b‖², with β free.
   - Fitted exactly with `pread.fit_tied_grouped`. Classes unseen in the readout's training rows
     that have identical prior columns are merged, as an exact reduction.
   - On the qualified BC's attention:
     - λ_t ∈ {1, 3} × λ_w, chosen on dev 0-999;
     - controls at the chosen λ_t: untied (β = 0, the same λ_t) and a shuffled prior (columns
       permuted among seen words, `np.random.default_rng(4)`);
     - reported overall and on retrieval-eligible tokens.

**Pass and fail:** as 7.4. If any of checks 1-5 fails, that is reported as a finding, and the 10k
penalised result stays exploratory.

**Outputs:**
- `docs/tables/lcurve/qual-10k-d32.json` (stages written atomically, resumable from
  `runs/lcurve/qual-10k-d32/`);
- `docs/results/learning-curve-001-qual-10k.md`.
- The 2026-11-30 partial run (stopped at the advisor's instruction, before any stage completed) is
  superseded and kept.

**Estimated cost** (from the overnight timings: 700-1,080 s per small-λ fit, 1 s per iteration):
- search: about 25 fits, 3-4 h;
- checks 2, 3 and 5: about 12 fits, 2-3 h;
- BC and B, with 3 rounds and the perturbation run: 2-3 h;
- the tied secondary: 4 fits, about 1 h with the grouped fit.
- **Total: about 8-11 h on 12 cores.** Run in stages with checkpoints, overnight or in agreed blocks.

#### 7.5.1 Addendum (2026-12-01 07:55Z, before any qualification run): starts, and the parity criterion

**Starts (check 2):**
- Run in the exact collapsed coordinates from three compatible starts, as in the 1k exploration
  (`explore_starts.py`):
  - θ = 0;
  - small random N(0, 0.01²), seed 1;
  - the converged solution plus 0.5 × its standard deviation of perturbation, seed 2.
- Each is compared with the θ = 0 fit by the 7.3 criteria, on the full objective.
- `ckpt/fblock-F1-10k`'s early-stopped readout is dropped as a start:
  - its unseen-class columns differ, so it is not a point of the collapsed problem;
  - at 1k such a start stopped L-BFGS on a line search, which is not a property of the objective.
- Repeated refits (check 3) and the block (check 5) use the same exact fit, warm-started from the
  chosen solution. The optimum is unique, so the start affects only time.

**Comparison with TF-ATT-4: the criterion stated in advance.**
- The margin is δ = 0.05 bits, the programme's existing research threshold (BLOCK-PARITY-001). It
  was fixed before this analysis, not chosen for it.
- The difference is d = Q-LM − the TF-ATT-4 seed mean, on select, with the frozen story bootstrap.
- **Non-inferior** if the upper 95% bound of d is below +δ, against the seed mean AND against each
  of the 3 seeds separately. This covers seed variation, which the bootstrap over a fixed seed mean
  does not.
- **Equivalent** if the 90% interval of d (TOST at 5%) lies within [−δ, +δ] against the seed mean
  and each seed.
- **Better** only under BLOCK-PARITY-001's counting rule.
- Otherwise the result is "comparable" or "worse", as the intervals say.
- **Caveat, stated in advance:** select has already been read for related 10k configurations
  (overnight exploration and `tf-seed-compare.json`). So these are criteria on a non-blind split.
  Only confirm5 can make them blind.

**Run tag:** `qual-10k-d32-r2` (`v6/ro_qual2.py`). The 2026-11-30 partial run `qual-10k-d32` is kept
and superseded.

### 7.6 Amendment: the 100k qualification (2026-12-01, before any qualification run)

**Status:** FROZEN at this commit, after the research session's review. It is not run today. It amends 7.4, 7.5 and 7.5.1 for
N = 100k: everything there holds unless it is changed here. It is the 100k qualification that
NAME-RECALL-003's prerequisite 1 waits for.

**Configuration qualified (m15):** d = 64; the representation on 100k; attention learned on the 15k
fitting subset; **the readout fitted on the same 15k subset**. This is today's run's configuration,
and it is the primary 100k comparison.
- Full-100k readout fitting is measured separately (below) and is not part of pass or fail.
- With 15k readout rows, the √m collapse is partial: words seen in the 100k representation corpus
  but absent from the 15k readout rows have distinct non-zero priors and stay explicit in the tied
  fit. The untied fit still merges every unseen class.
- Readout-seen names for NAME-RECALL-003 are counted in these 15k rows.

**Conduct, stated in advance:**
- Today's exploratory 100k run (`v6/day100k.py`, m15, EXPLORATORY) consulted dev 0-999 at λ_b = 1e-5:
  λ_w 1e-5 → 5.0989, 1e-6 → 4.8523, 3e-7 → 4.8746; and it read select (penalised U 4.7613, against
  the historical early-stopped U refit3 at 4.7547).
- So 100k dev and select are **not blind** for this configuration. The qualification establishes that
  the rule is well defined, complete and start-independent at 100k; its select numbers are
  descriptive. Only confirm5 (sealed) is a blind test.
- Today's run also fitted arms BCh and Bh (the historical round-3 attention under the penalised
  readout). They are exploratory precedents, like the λ path, and are not used by 7.6.
- The path below is registered now, before any qualification fit, and is followed mechanically.
- Its λ_b start is 1e-5, not 7.4's 1e-4, because 1e-5 was the 10k exploratory choice. 1e-4 is
  still tested in sweep 2.

**Why a shorter path:** measured per-fit cost at 100k (10 threads, loaded machine) is about 1 h at
λ_w = 1e-6 (963 iterations, 3,482 s) and 1.7 h at 3e-7 (1,483 iterations, 6,079 s). A full 7.4-style
search is 10 hours or more before any check. So the search is a registered half-decade path with a
stopping rule, and it relies on the observed shape (dev falls, then rises, as λ_w decreases).

**Search (replaces 7.4's search at 100k):**
- **Sweep 1, λ_w** at λ_b = 1e-5, descending over {1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7,
  3e-8}, each fit warm-started from the previous one.
  - **Stopping rule:** stop after the first complete fit whose dev 0-999 is worse than the best so
    far by more than 1e-4 bits. The best so far is then the choice.
  - Ties within 1e-4 go to the larger λ.
  - **Edge rule:** if the best so far is the last point fitted, the sweep continues one more step
    beyond it before choosing. If the path reaches 3e-8 without stopping, the choice is reported as
    at the edge.
  - An incomplete fit counts as "not worse": it does not stop the sweep, it is reported, and it
    cannot be chosen. A fit that fails to converge cannot end the sweep.
- **Sweep 2, λ_b** at the chosen λ_w over {1e-4, 1e-5, 1e-6} (1e-5 already fitted in sweep 1), each
  warm-started from the sweep-1 solution. If 1e-6 is chosen, extend once to 1e-7.
- **Sweep 3 (only if λ_b changes):** refit the two half-decade λ_w neighbours of the choice at the new
  λ_b. If either beats the choice by more than 1e-4, move to it and repeat once. A second move is
  reported as instability.
- **Budget:** at most 16 fits, plus the cell's deadline.
- **Reuse of today's fits:** today's exploratory solutions (λ_b = 1e-5; λ_w 1e-5, 1e-6, 3e-7) may
  be used as **warm starts** for the same λ, because each optimum is unique (7.4) and start
  independence is checked below. Every value used for a choice comes from a fit run under this
  amendment and judged complete under it.
- **Optimiser and completeness:** as 7.5 (exact √m collapsed fit, native `pread.fit_grouped_native`)
  and 7.5.1: complete only if it stops for convergence and ‖∇f‖∞ ≤ 1e-5 on the **full, ungrouped**
  objective.
- **Per-row preconditioning** (`precond="row"`) changes only the coordinates. It may be used only if
  the 10k untied measurement shows it reaching the unscaled fit's optimum (objective within 1e-9, the
  same completion criterion), as in `v6/check_precond.py`. If it is used, every fit record carries
  `precond`, and parity check 1 is run with it.

**Checks at the chosen pair (replace 7.4's checks 1-5 at 100k):**
1. **Reference parity:** native objective and gradient against numpy on the real 100k (m15) states,
   as 7.4 check 1 (one evaluation each, minutes).
2. **Start independence (7.5.1's compatible starts), reduced to two:**
   - θ = 0 (the cold fit);
   - the converged solution plus 0.5 × its standard deviation of perturbation, seed 2.

   They are compared with the search's warm-started solution by the 7.3 criteria on the full
   objective. The small random start (seed 1) is dropped at 100k for cost; at 1k and 10k it agreed
   with θ = 0 (recorded there).
3. **Repeated refit:** 3 refits from the chosen solution (warm, expected to take few iterations), as
   7.4 check 3.
4. **Coordinate stability:** comes from the search itself. The half-decade λ_w neighbours (sweep 1 or
   3) and the λ_b neighbours (sweep 2) must not beat the choice by more than 1e-4 dev bits.
   - Diagonal neighbours are not fitted at 100k; that is a stated limit.
5. **BC and B:** as 7.5 item 3-4 (up to 3 alternating rounds from p = 0, λ_M = 1e-2, λ_q = 1e-3, the
   round chosen on dev, round 0 included), at the chosen pair. 7.6 re-learns attention itself.
   Readout steps warm-start from the previous round's W, which check 2 permits.
   - Round 0 is uniform attention (p = 0), as at 10k, so the same rule holds at every N.
   - The historical round-3 attention (BC-100k, and B's) is refitted under the chosen pair and
     recomputed inside 7.6 as a **descriptive reference arm** (BCh, Bh). It is not round 0 of the
     registered chain and is not used for any choice.
   - The 7.4 perturbation run (seed 1) is **not** repeated at 100k; if it fails at 10k, the 100k BC
     is reported with that caveat.

**Transformer comparison:** as 7.5 item 6 and 7.5.1 (δ = 0.05, per seed and against the seed mean;
"comparable" unless the criteria are met; retrieval-eligible tokens reported separately and never
described as identity copying), on the 100k select tokens.
- **References, fixed in advance:** the per-token select dumps for 100k, seeds 1-3:
  - TF-ATT-1: `data-ts/llama-L1-nomlp-H1-sel-100000-s{1,2,3}.tok.npy` (totals 4.4739, 4.4956,
    4.4455; mean 4.4717, range 0.050);
  - TF-ATT-4: `data-ts/llama-L1-nomlp-sel-100000-s{1,2,3}.tok.npy` (totals 4.1843, 4.1800,
    4.1645; mean 4.1763, range 0.020).
  - Three seeds of each exist, so 7.5.1's per-seed criteria apply in full.
  - The TF-ATT-4 24k-step seeds (`llama-L1-nomlp-st24000-…`) are a secondary reference only, and
    no criterion is applied against them.
- Each dump is checked to score the same select tokens on the same vocabulary before any
  comparison.

**Fixed-λ control (7.3):** the 10k-qualified pair, applied at 100k with U and BC, once the 10k
qualification (paused) has chosen it. Until then this control is reported as pending.

**Tied readout (registered secondary, as 7.5 item 7):** on the qualified untied BC-100k attention,
λ_t ∈ {1, 3} × λ_w chosen on dev; controls untied (β = 0, the same λ_t; the tie term replaces the
read block's L2 penalty) and shuffled (`np.random.default_rng(4)` over the 15k readout-seen words).
These are the three readouts NAME-RECALL-003 uses.

**Full-100k readout fitting (separate, descriptive):** U and the qualified BC attention, with the
readout fitted on all 100k sentences at the chosen pair (no new search), and at the fixed-λ pair when
available. Cost, completeness and dev/select are reported beside m15. Not part of pass or fail, and
no λ is chosen on it.

**Pass and fail:** as 7.4. If any check fails, that is reported as a finding and the 100k penalised
result stays exploratory.

**Estimated cost** (machine-dependent, measured at 10 threads under contention: load about 24 on
16 cores):
- search: large-λ fits (1e-4 to 1e-5) take under 20 min warm down the path; 1e-6 took 58 min warm
  and 3e-7 took 101 min. About 5-8 h for a typical stop;
- checks 2-3: the cold θ = 0 fit at the chosen pair about 1.5-2 h, the perturbed start similar,
  plus warm refits: about 3-4 h;
- BC and B: each round is one attention step plus one readout fit, about 1.2-1.5 h, so 3 rounds ×
  2 arms is about 8 h, plus the BCh and Bh reference refits;
- tied secondary: 4 grouped fits, about 3-5 h (partial collapse makes these larger than at 10k);
- full-100k readout: not estimated until one fit is timed; run last.
- **Total: about 16-24 h before the full-100k arm** (machine-dependent). Run in stages with checkpoints; the search and
  checks 1-3 come first, and nothing later runs if they fail.

**Outputs:** `docs/tables/lcurve/qual-100k-m15.json` (resumable from `runs/lcurve/qual-100k-m15/`);
`docs/results/learning-curve-001-qual-100k.md`. Today's `day100k` results are kept unchanged and
labelled exploratory.

#### 7.6.1 Addendum (2026-12-01, before any 100k qualification run): per-row preconditioning

**Measurements** (4 threads, cold from zero, λ_w = 1e-6, λ_b = 1e-5):
- 10k untied BC readout (`v6/check_precond.py`, `docs/tables/precond-check.json`): unscaled 1,020
  iterations and 3,119 s; scaled 939 iterations and 3,087 s. Same optimum (W within 9.4e-5
  relative), and the scaled fit's objective is lower by 1.25e-9.
- 1k: scaling costs iterations (U 627 against 329; cooperative tied BC 577 against 429).
- 10k tied BC readout (λ_t = 1e-6; qlm `bench/tied_precond.py`): unscaled 1,648 iterations, scaled
  1,001 (−39%), with the same optimum.

**Changes to 7.6:**
1. **The untied 100k search, its checks, and BC and B do not use preconditioning.** The gain is
   marginal there (−8% at 10k).
2. **Preconditioning may be used only for the tied secondary readouts** (tied, untied-same-penalty
   and shuffled, the NAME-RECALL-003 readouts). It is then used for all three of them, and recorded
   in every fit record.
3. **Agreement criterion, made precise:** both fits must be complete under 7.5.1 (‖∇f‖∞ ≤ 1e-5 on
   the full objective), and their objectives must agree within 1e-9 **relative**, as in 7.3, or the
   scaled fit's objective must be lower.
   - The 10k untied difference (1.25e-9 absolute on 3.3237, 3.8e-10 relative) passes.
   - So does the 10k tied spread (1.2e-9 absolute on 3.3216).
