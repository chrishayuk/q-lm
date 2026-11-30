# QLM-LEARNING-CURVE-001: why Q-LM gains less from more data (protocol)

**Status: DRAFT for review (2026-11-30). Not frozen; nothing has been launched.** It is frozen by a
commit that changes this line, before any stage-1 run.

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
| TF-ATT-1, TF-ATT-4 (and TF-FULL-4), 3 seeds, 6,000 steps × 64 | 1k, 10k, 100k | the transformer reference ladder **at fixed training compute** (384,000 presentations at every size) |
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
| **Compute** | the transformer's budget is fixed across sizes; Q-LM's grows with N. Neither curve is at matched compute |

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

**One change from earlier experiments, declared now:** the readout starts from W = 0 at every size,
because the new sizes have no checkpoint readout to warm-start from.
- Readout fits therefore run up to 1,000 iterations, not 300. This is a fixed budget for all cells.
  Admissibility is unchanged: an iteration-cap stop is inadmissible.
- **Check before stage 1:** at 10k, d = 32, U from W = 0 must reproduce the warm-started U
  (5.3371) within 0.005. If it does not, stop and revise this protocol.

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

For each step (1k → 10k and 10k → 100k), with lo and hi the two sizes:

| cell | N_rep | N_att | N_ro | what it isolates |
|---|---|---|---|---|
| diagonal (stage 1) | lo, hi | = N_rep | = N_rep | the total gain |
| R | hi | lo | lo | representations only |
| F | lo | hi | hi | fitting only (attention and readout) |
| A: readout only | hi | lo, attention frozen | hi | the readout's data limit |
| B: attention only | hi | hi | lo | the attention's data limit |

Readings, all descriptive:
- the gain from representations, from fitting, and their interaction (the total minus the two
  single-factor gains);
- a positive interaction means better representations need more fitting data to pay off: the
  cooperative effect;
- at 10k → 100k, A uses the existing BC-100k attention (fitted on 15k), so its lo is 15k there.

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
- **Marginal improvement:**
  - per additional 1,000 sentences;
  - per additional CPU-second: Q-LM's cumulative CPU time to fit, including embeddings;
  - per additional analytic FLOP, for both models (the transformer at 6 × parameters × tokens
    presented, plus attention; Q-LM counted from its matrix products and evaluations).
  - The transformer's MPS seconds are recorded but not equated with CPU seconds.
- **Per-cell cost:** wall clock, evaluations and positions per second for each attention step and
  readout fit, and peak memory.
- **Representation pressure** (descriptive, no learning): the norm of the readout's gradient with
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

## 6. Open decisions for review

1. **Primary width:** d = 64, matching 100k and the transformer comparison, with d = 32 as the
   control. The alternative is d = 32 primary, matching every result at 10k.
2. **The transformer budget rule:** keep 6,000 steps as primary (comparable with the registry) and
   use 24,000 steps as the slope control. The alternative is training every transformer to
   holdback convergence.
3. **The W = 0 readout start,** with 1,000 iterations, is the one rule change from earlier
   experiments. It is checked at 10k before stage 1.
