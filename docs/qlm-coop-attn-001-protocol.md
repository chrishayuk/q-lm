# COOP-ATTN-001: cooperative attention learning against the H1+K4 state

**Status: 10k diagnostic registered (2026-12-03), before any of its arms were run. 100k authorised and running (see below).** Before that, the 100k workload was not
authorised. It needs the user's approval after the 10k diagnostic has been run and read.

## Question

The 100k attention in use (BCh) was learned against the base state [e; r], with its readout. Since then:

- the state has gained H1 (the contextual current-word role);
- the read has gained K4 (the attended static role);
- the readout has seen 2× more sentences.

K4 changes what attention retrieves. Each read now carries role information as well as lexical embeddings. Does
re-learning the addressing against the improved state, crediting **both** read pathways, recover further
prediction? And does that need the K4 pathway's credit, or would r-only credit do as well?

## Mechanism (unchanged) and the learning procedure (new)

**The state:**

- x = [e(cur); r; H1; K4], and logits = x W[:-1] + W[-1].
- r = Σ_j a_j e(k_j).
- K4 = ((Σ_j a_j T[k_j]) P − μ) · s.
- T is the static table: the token's mean HMM forward posterior over the readout's occurrences.
- a = softmax over the earlier words of the bilinear score (M, the band biases, and the query-band terms).

**Local attention credit through the frozen readout** (the permitted chain rule across one frozen stage):

- dL/da_j = g_r · e(k_j) + g_K4 · (s T[k_j] P).
- So the read's value is the augmented vector v_j = [e(k_j); s T[k_j] P]. The softmax Jacobian and the parameter
  gradient are `lcurve.py`'s `attn_grad`, with v_j in place of e(k_j).
- μ and s are frozen at the base attention's constants on the readout split. They are part of the parameterisation:
  the readout's bias and rows absorb any drift.

**What is learned:**

- The attention step learns M and qb by L-BFGS-B, with the band biases fixed (`lcurve.py`'s MASK_BC). It stops early
  on dev 0-999 bits: dev every 10 iterations, best kept, patience 30, at most 200 iterations.
- The readout step is the exact penalised grouped fit: λ_w 1e-6, 10× on the role rows, and λ_b 1e-5, as fitted for
  the candidate.
- They alternate.

This is not end-to-end backpropagation. Each step optimises one stage with the other frozen.

## Checks already run (2026-12-03, `v6/coop_attn.py check`; `docs/tables/explore/coop-attn-10k.json`)

- **Parity:** the numpy state reproduces the 10k H1@10+K4@10 fit's per-token select bits to 1.3e-14. Its read
  equals the native `AttentionStep` read to 2.2e-16.
- **Finite differences:** on 300 training sentences, at a perturbed attention, along 6 random directions with h = 1e-5:
  - the both-pathway gradient matches to a relative error of at most 3.0e-7;
  - r-only credit is off by 25-85%.
- **The K4 share:**
  - At the perturbed point, the K4 pathway is 28% of the gradient's norm.
  - At the base attention, the gradient norm is 0.057 with both pathways and 0.051 with r-only credit, at cosine 0.987.
  - So the K4 credit is a real, but not dominant, share of the signal.

## The 10k diagnostic (`v6/coop_attn.py run`)

Cell: 10k representation, attention and readout, d 32. The base is the 10k BC attention (`t10-BC-p`) and the
converged H1@10+K4@10 readout.

| arm | what | control for |
|---|---|---|
| A0 | base attention, base readout | the existing model; also the readout-only refit control (its readout is the converged exact fit at this attention, so a refit returns it) |
| F | attention step against the frozen base readout, both pathways | attention refit with frozen readout |
| Fr | the same with r-only credit | does the K4 pathway's credit matter? |
| FR | F's attention + readout refit | one cooperative round |
| C | cooperative rounds 2-3 after FR, each kept only if dev improves by at least 1e-4 | full cooperative refitting |

- **Choices:** every choice and stopping decision is made on dev 0-999.
- **Select:** read once at the end, for all arms together, with a paired story bootstrap (10,000 resamples) against A0.
- **Bounds:** about 1-2 h on 2-4 cores. It is not started while the 100k 30k-readout fit is running.

## 100k: authorised and running (2026-12-03)

- **Authorisation:** the user approved the 100k workload after the 10k diagnostic had been read ("okay go",
  2026-12-03). The same approval covered merging engine PR #22.
- **Engine:** PR #22 is merged (qlm main 12c9add). The canonical build was rebuilt and is bit-identical to b6fd59d on
  `tools/engine_parity.py` at 10k and 100k. The three CLI md5s and the graph, HMM and block parity tests are unchanged.
- **Cell:** `COOPCELL=100k v6/coop_attn.py`.
  - The attention step trains on the 15k attention split, as lcurve.py does. It runs through
    `qlm.AttentionStep(..., values=VAL)`.
  - The readout refits use the 30k readout split, with the role rows at 3× and LR 3e-6.
  - Every other rule is as at 10k.
- **Check** (`docs/tables/explore/coop-attn-100k.json`, before any arm):
  - select reproduces the recorded 4.4209 to 1.3e-14 through numpy, and to 1.1e-14 through the engine;
  - the engine's gradient equals numpy's to 8e-15, both pathways and r-only, at p0 and at a perturbed point;
  - finite differences on 300 training sentences: the both-pathway gradient matches to 6.0e-7; r-only credit is off by
    10% to 2,600%;
  - the K4 share of the gradient at the perturbed point is 45%;
  - at the base attention, on the full attention split, the cosine between both-pathway and r-only credit is 0.990.
- **Bounds** (`runs/explore/day4-coop100k.sh`):
  - readout refits stop at an 11 h deadline, and an incomplete refit is recorded as incomplete;
  - the process is killed at 11.5 h;
  - 8 threads, nice 5;
  - the run is resumable arm by arm.

## Toward 100k (the plan as written before authorisation)

- **The arms:** the same, on the 100k candidate (the converged 30k-readout H1@3+K4@3) and its BCh attention.
- **Engine first:** the engine path is primary. `qlm-block::fit::attention` (`AttnStep`) reads values from the
  addressing embedding, so it cannot express the augmented value. It needs a separate value table (rows × d_v), and
  parity against `v6/coop_attn.py`'s gradient, before the 100k run.
- **Estimated cost:**
  - each attention step: about 1 h;
  - each 30k readout refit: 2-4 h, warm-started;
  - three rounds: 6-10 h.
- **Approval:** a multi-hour workload needs the user's explicit approval.

## 100k result (2026-12-03, `docs/tables/explore/coop-attn-100k.json`; EXPLORATORY)

The run ran from 14:48Z to 17:15Z, 2.5 h, and every arm finished complete. Select was read once, at 17:14:59Z. It is
not blind.

| arm | dev 0-999 | select | select − A0 [95% story bootstrap] | how it stopped |
|---|---|---|---|---|
| A0 base (BCh + converged 30k readout) | 4.4653 | 4.4209 | — | W sha256 2cd65700…, BCh p 0432a1b3… |
| R readout-only refit | 4.4653 | 4.4209 | 0 | 0 iterations; grad max 9.8e-8 (≤ 1e-5): the base readout is converged |
| F attention step, frozen readout, both pathways | 4.4613 | 4.4156 | −0.0053 [−0.0094, −0.0013] | early stopping, best at iteration 140 |
| Fronly the same, r-only credit | 4.4653 | 4.4209 | 0 | line search fails at iteration 0 (ABNORMAL); dev 4.4674 at iteration 10 |
| **FR** F's attention + readout refit | **4.4568** | **4.4106** | **−0.0103 [−0.0136, −0.0071]** | 785 iterations, converged (grad max 9.2e-8) |
| C cooperative rounds | 4.4568 | 4.4106 | as FR | round 2 not kept (see below) |

**C, round by round:**

- Round 1 is FR: dev 4.4653 → 4.4568.
- Round 2's attention step against FR's readout gets worse on dev from the first check: 4.4568 → 4.4607 at iteration
  10, then 4.4605 and 4.4610. It stopped early, keeping iteration 0. Its readout refit therefore had nothing to do
  (0 iterations).
- So cooperative learning did not continue past one round.

**Reading** (against the advisor's three questions):

- **Does both-pathway credit matter? (F vs Fronly)** Yes, as at 10k. Credit through the embedding read alone cannot
  move the attention: the line search fails at once. With both pathways, F improves dev by 0.004, and its select
  interval excludes 0 (at 10k it did not).
- **Does attention learning add value beyond extra readout fitting? (FR vs R)** Yes. The readout alone is already
  converged (R = A0 exactly). Refitting it after the attention step gains −0.010 on select. That is about half the
  10k gain (−0.020).
- **Does repeated cooperation keep improving? (C vs FR)** No. One round recovers the mismatch between the old
  attention and the role-enriched read. A second round finds no attention direction that improves dev.
  - At this procedure (L-BFGS on M and qb, band biases fixed, early stopping on dev), the gain is a one-off
    re-alignment, not a continuing cooperative trajectory.

**Implied sentence-level contrast** (arithmetic only; no new interval was computed):

- Means are additive on the identical select tokens. So FR against TF-ATT-1-S is about −0.051 − 0.010 = −0.061 bits
  (seed mean), and against TF-ATT-4-S about +0.235.
- Both stay on a non-blind split. FR is a dev-chosen candidate for COMPARE-001's Q1. It is not a finding.
