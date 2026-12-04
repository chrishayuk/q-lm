# QLM-TRANSFORM-001 stage 1: 10k screens on the frozen FR (PROTOCOL)

**Status: REGISTERED (2026-12-03), before any stage-1 arm was run.**

- The user approved stage 1 at 10k with amendments (the advisor's review of the stage 0 report, pasted by the user
  on 2026-12-03). This text incorporates those amendments.
- The commit that registers it is recorded in `docs/results/transform-001-stage1.md` when that file is created.
- Changes after registration are dated amendments at the end. Nothing above them is edited.

**Fixed for the whole stage:**
- Design: `docs/qlm-transform-001-design.md`. Stage 0: `docs/results/transform-001-stage0.md`.
- FR stays frozen. COMPARE-001 stays draft and confirm5 sealed.
- One block, one attention channel. No neural FFN, random-feature layer, hand-coded grammar, distillation or
  end-to-end backpropagation.
- **No 100k fitting without separate approval.**

## Cell and base

- **10k:** d 32, the 10k HMM (K = 257 states), the 10k readout split (`e.train[:10000]`, 140,582 positions), dev 0-999
  (14,199 tokens) for every choice, and select (dev 1000-2999, 25,865 tokens) for the reading.
- **C0** is FR (`runs/explore/coop10k-FR-{p,W}.npy`): dev 4.993886, select 5.0130. Its attention, normalisers and
  readout are frozen in every arm. Only the transformation, and in part B the readout, are learned.

## Part A: M0, the direct statistical correction (run first; no readout fitting)

**Mechanism.** It is executable as a predictor, and it is the stage 0 diagnostic promoted to a candidate:

- For a causal context key k (computed from the current prefix only), the readout split gives:
  - c(k, y), the target counts;
  - m(k, y), the sum of FR's predicted probabilities.
- The prediction is P'(y | prefix) ∝ P_FR(y | prefix) · Π_j ((c_j(k_j, y) + β_j) / (m_j(k_j, y) + β_j))^{w_j}.
- An unseen key contributes ratio 1.
- The tables are frozen training-split statistics. (β_j, w_j) are the only coefficients chosen on dev.

**Keys:**

- **M2:** (s, rs). s is the current word's top HMM state; rs is the top state of the attended static role
  Σ_j a_j T[k_j].
- **M1b:** the k-means cluster of the read-only state [r; K4]. Lloyd, 25 iterations, k-means++ seeding (rng 0), on
  60,000 readout-split positions with standardised columns. The cluster count is chosen on dev from {1024, 2048}.
- **M1a** (comparison): the same on the full state [e; r; H1; K4].

**Arms:**

| arm | correction keys |
|---|---|
| C0 | none |
| M0-M2 | M2 |
| M0-M1b | M1b |
| **M0-M2+M1b** | M2 and M1b (the primary combination) |
| M0-M1a | M1a |
| M0-M2+M1a | M2 and M1a |
| CC-M2 | M2's table built with rs permuted among readout-split positions sharing s |
| CC-M1b | M1b's table built with cluster assignments permuted among readout-split positions sharing the current word |
| CC-M2+M1b | both control tables |
| CC-M1a | as CC-M1b, for M1a |

**Controls are causal and computable in free generation.** The permutation is applied **only when the training table
is built**. At prediction and generation time, every arm and control looks up its table with the true causal key of
the current prefix. So a control has the same key space, the same table size and the same lookup cost, but the
key-to-target relation is broken in its table.

**Grid** (absolute values):
- β ∈ {0.25, 0.5, 1, 2, 4} (pseudo-counts);
- w ∈ {0.25, 0.5, 0.75, 1.0} per key;
- for combinations, the joint grid over (β_1, β_2, w_1, w_2).

**Choices and reporting:**

- **Dev, cross-fitted for reporting.** Every coefficient (β and w of every key, and the cluster count) is chosen on one
  half of dev 0-999 (stories by parity of the story id) and scored on the other, both ways. No coefficient is shared
  across folds. This corrects stage 0's shared-β leak in the combinations.
- **The final coefficients** are chosen on the whole of dev 0-999, then frozen.
- **Select is read once,** for all part-A arms together, with the frozen coefficients.

**Generation.** The strongest prediction arm that passes its criteria (below), with its control and C0, is run through
the 10k generation path. If no arm passes, M0-M2+M1b is run anyway, as the primary combination.

## Part B: fitted features in the penalised readout (after part A)

- Every arm refits the whole penalised readout from FR's readout as the start, with FR's rule:
  - base rows λ 1e-6;
  - role rows (H1, K4) λ 1e-5;
  - bias λ_b 1e-5;
  - `complete` required: L-BFGS convergence with grad max ≤ 1e-5.
- **The new columns' penalty is absolute,** chosen on dev from λ_new ∈ {1e-7, 1e-6, 1e-5, 1e-4}. The same grid
  applies to every arm and its control.

| arm | added columns | control |
|---|---|---|
| CR | none (readout-only refit; expected to return FR) | — |
| **F-M2** | indicators of (s, rs) pairs with readout-split count ≥ n_min, n_min ∈ {20, 50, 200} chosen on dev | **CC-F-M2:** rs permuted within s in the training features. At test time the true keys are used, so the control is computable causally |
| **F-M1b** | the memory read of M1b's centroids: the nearest `soft` centroids, weights exp(−(d_k − d_0)/τ) normalised (`qlm-block` `memory.rs` semantics), values = each centroid's mean readout-split residual (one-hot target minus FR's prediction) projected to d by the SVD of the residual table; soft ∈ {4, 16}, τ chosen on dev | **CC-F-M1b:** the values built from assignments permuted within the current word |
| **F-M2+M1b** | both | **CC-F-M2+M1b:** both controls |
| F-M1a | as F-M1b on the full state | CC-F-M1a |

Order: F-M2, F-M1b and F-M2+M1b with their controls first; F-M1a and its control as budget allows. Any arm that is
not run is listed as not run, never silently omitted.

## Criteria (registered now)

**Prediction** (select; paired story bootstrap, 10,000 resamples, rng 0). An arm **counts** only if all of these hold:

1. the 95% interval of (arm − C0) lies entirely below 0;
2. the 95% interval of (arm − its control) lies entirely below 0;
3. on novel bigrams, arm − C0 is ≤ +0.02 bits (point estimate).

Populations are reported for every arm: retrieval-eligible, not eligible, novel bigrams, frequency bands, positions
≤ 4 and > 4.

**Generation** (co-primary; paired over prompts, common random numbers, bootstrap over prompts, 10,000, rng 0).
The practical margins are fixed now:

| measure | good direction | practical margin |
|---|---|---|
| J1 bits per token (sentence judge) | lower | 0.03 |
| pronoun agreement | higher | 0.02 |
| name recall | higher | 0.02 |
| sentences with a repeated bigram | lower | 0.01 |
| ST coherence gain | higher | 0.02 |
| `tools/gen_breaks.py` break rate | lower | 0.01 |

Verdicts:

- **Improves:** J1's 95% interval lies entirely in the good direction, its point estimate is at least the practical
  margin, and no measure is "degraded".
- **Degraded:** any measure's 95% interval lies entirely in the bad direction, with a point estimate beyond its
  margin.
- **Otherwise unchanged.**
- An arm that counts on prediction but is degraded in generation is reported as a negative for this stage.

## 10k generation path (built and qualified before any generation reading)

**Model.** FR at 10k, with every feature recomputed from the current prefix:
- the HMM forward pass for H1;
- the attention read r and K4 under FR's attention;
- the M0 keys.

**Qualification.** The path's per-token log-probabilities over the select sentences must reproduce FR's recorded
per-token select bits to 1e-9. This uses the recorded file and is not a new consultation of any arm.

**Protocol:**
- GEN-BIND's prompts: 121 select stories, 2-sentence prompts, 3 generated sentences, cap 40, 8 samples, T = 1, and its
  common-random-number seeds. These select prompts are a repeated consultation, acknowledged. They are not used for
  any choice.
- Generation runs with and without the story cache. At 10k there are no dev-fitted cache betas, so the 100k ones are
  **transferred** (as `v6/gen_model.py` did), labelled as such, and identical for every arm.

**Blinded samples.** 20 prompts × (C0 + each generated arm), sample 0. Arm labels are replaced by random codes, and the
key is kept in a separate file that is not opened before the reading is written.

## Capacity and cost (reported for every arm)

- **Tables** (c and m for M0; dense float32 size and the count of entries whose log-ratio differs from 0 by more than
  0.01).
- **Centroids**, cluster assignments and memory values.
- **Added readout parameters,** and the readout's total.
- **Fit or build wall time.**
- **Inference cost per token:** the added operations, and the measured µs per token of the numpy prototype.
- **Total capacity:** the sum of the above, beside FR's own parameter count.

## Conduct

- Sequential, bounded jobs (perl alarm), at most 6 threads, nice 5, coordinated with the compute session.
- Part A, then the generation path and part-A generation, then part B.
- Select is read once for part A and once for part B. Any rerun after a reading is reported as a further
  consultation.
- Negative and incomplete arms are kept.
- Stage 2 and the 100k stage need their own registration, and 100k needs the user's approval.

## Amendment 1 (2026-12-04, after part A, before any part-B fit)

Part A is done (`docs/results/transform-001-stage1.md`). Part B, as first written, is replaced as follows, for three
reasons.

**1. Cost.**
- The (s, rs) indicator columns number 1,081 at n_min 20, 459 at 50 and 97 at 200 (readout-split counts).
- A 10k refit over 8,526 classes takes about 36 min at 129 columns (FR's own refit: 836 iterations, 2,161 s).
- At 1,000+ columns, one fit would take many hours. Indicators are kept only at **n_min 200** (97 columns,
  35% position coverage), as a secondary arm, F-M2ind.

**2. Target leakage.**
- Features derived from target statistics on the same split the readout is fitted on would leak each position's own
  target.
- So every part-B feature built from M0 tables uses **out-of-fold tables on the readout split**: two folds by sentence
  index parity. Each fold's features come from the table built on the other fold.
- Dev, select and generation use the table built on the whole readout split.

**3. The question part A raised:** does a low-dimensional projection, learned by the readout, keep what the direct
correction found?

**Features** (per key type):
- the key's M0 log-ratio row, log((c + β) / (m + β)), at the β chosen in part A for that key;
- projected onto the top 32 right singular vectors of the full-split log-ratio table, with rows weighted by the square
  root of the key count;
- the result, z(k), has 32 columns; an unseen key gives 0;
- columns are scaled to the base state's mean RMS, as H1 and K4 are.

The memory read is the hard assignment (as M0). The soft top-k read is deferred.

**Part-B arms:**
- CR;
- F-M2, CC-F-M2;
- F-M1b, CC-F-M1b;
- F-M2+M1b, CC-F-M2+M1b;
- F-M1a, CC-F-M1a;
- F-M2ind, CC-F-M2ind (as budget allows; any arm not run is listed as not run).

Controls take z from their permuted-at-build tables and are looked up with the true key.

**Penalty:**
- λ_new ∈ {1e-7, 1e-6, 1e-5, 1e-4} is absolute: lam_rows in `pread.fit_grouped_native`, f = NLL + Σ lam/2 |W_r|².
- It is chosen on dev by a **block-only fit**: FR's logits frozen as an offset, only the new rows fitted on the full
  readout split, warm-started down the grid.
- Then one full readout refit per arm at the chosen λ_new, from [W_FR; 0]. The base rows keep FR's penalties.
- `complete` is required. An incomplete fit is reported as incomplete and does not count.

The prediction criteria and the select reading (once, for all part-B arms) are unchanged.

**Generation:** the best counting part-B arm, its control, and C0, as in part A. It is also compared with M0-M2+M1b on
the same prompts, a paired descriptive contrast.

**Cost:** per arm, the added readout parameters (32 or 64 × 8,526), the key-to-z tables (keys × 32), the fit time and
the inference µs per token. These sit beside M0's dense tables.
