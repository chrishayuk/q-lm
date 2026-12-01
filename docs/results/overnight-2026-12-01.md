# Overnight autonomous research, 2026-12-01 (00:34Z to 04:34Z): morning report

**Finished:** every run completed by about 03:50Z. Nothing is running.

**Status: EXPLORATORY.**
- Every choice was made on dev 0-999. Select (dev 1000-2999) is reported for reading only; confirm5 is sealed.
- Nothing here is a qualified finding. Subgroup intervals are 95% story bootstraps.

**Setup:**
- Width 32, one block, one attention channel.
- Every 1k readout is the penalised rule (λ_w = λ_b = 1e-5, an exact √m collapsed fit, independent of its
  start). Repeated refits change nothing under it, so every contrast here is refit-matched.

**Tables:** `docs/tables/explore/*.json`. **Code:** `v6/explore_*.py`, `v6/pread.py`, `v6/xdiag.py`.

## 1. Executive summary

1. **How the readout is regularised mattered more than any new representation.** All of the night's
   gains came from regularisation. With a stronger penalty on the read block than on the current-word
   block, learned attention's matched gain at 1k grows from −0.011 to −0.022 at fixed attention.
   Re-learning attention against that readout ("cooperative" alternation) brings BC − U to
   **−0.035 [−0.043, −0.026]**, with novel bigrams at −0.063.
   - **Correction (advisor review, 2026-12-01):** the untied cooperative BC is *worse* than U on
     retrieval-eligible tokens (+0.031). Its gain is on novel bigrams and the common set. Only the tied
     cooperative variant improves every measured subgroup (item 2).
2. **Soft weight tying is a real identity mechanism, but neutral overall.** It pulls the read block
   towards βEᵀ. On retrieval-eligible tokens it gains **−0.054 (U) and −0.073 (BC) against an untied
   fit with the same penalty**, and −0.055 and −0.075 against a shuffled prior. So the aligned identity
   is what helps. Overall it trades about +0.002 to +0.007 elsewhere.
   - Tied cooperative BC is the first model better than U in every subgroup measured.
   - On dev, untied is marginally preferred.
3. **Unshared representation learning memorises at 1k.** Free per-word offsets to the addressing
   vectors, input vectors or values never helped. Wider addressing didn't help either.
4. **Learned read gating and read normalisation don't help.**
   - Gates that scale the whole read sidestep the readout's L2 penalty (mean gate about 1.48) and
     overfit.
   - Mean-normalised gates lose to no gate.
   - Normalising the read discards information the readout uses.
5. **At 10k, learned attention under the penalised readout is clearly real and large enough to count.**
   - Penalised U scores select 5.2464, against 5.3371 for the early-stopped U, and it beats the
     early-stopped BC (5.2574).
   - Penalised BC (one round) scores **5.1936**. BC − U is **−0.053 [−0.061, −0.045]**, which counts,
     and every subgroup improves.
   - That is below TF-ATT-4's 5.202, which is descriptive only: exploratory, with readout penalties
     chosen on dev and λ_w at the grid edge.
   - **Correction:** 5.202 is TF-ATT-4's 3-seed mean (seeds 5.228, 5.180, 5.198; range 0.047), not one
     run. Against the seed mean, BC − TF-ATT-4 is **−0.008 [−0.037, +0.018]**: statistically level, not
     ahead. BC beats seed 1, loses to seed 2 (+0.013) and ties seed 3 (section 10).
   - Under the same penalised rule, the matched attention gain grows with data: about −0.01 at 1k,
     −0.053 at 10k.
   - The 1k read-block penalty does **not** carry over: at 10k, 3 × λ_w on the read block is +0.016
     worse.
   - **Distance carries most of the matched gain at 10k** (B − U −0.049, about 92%). Content adds −0.004,
     concentrated on recall (−0.013).
   - Tying keeps its recall-specific effect at 10k: retrieval −0.013, overall neutral.

## 2. Transformer capability checklist (updated)

| capability | Q-LM status after tonight |
|---|---|
| learned attention scores | real at 100k (refit-matched −0.107); about −0.01 at 1k under a uniform penalty, −0.035 with a block-penalised readout and cooperative alternation |
| predictive readout | penalised, converged and start-independent; per-block penalties matter (new) |
| learned input embeddings | per-word: overfits (R5, R5u); shared nonlinear correction: not useful (SI) |
| learned queries and keys | wider addressing (R1): no gain; per-word offsets (R3): no gain or no convergence |
| learned values | per-word (R4): overfits; shared nonlinear correction (SV): dev −0.011, select about 0 |
| weight tying (read ↔ output) | **a real identity effect on recall**, neutral overall; controls passed |
| selective contextual integration | learned gates: negative (4 forms) |
| normalisation | read normalisation: harmful |
| cooperative learning | attention learned against the block-penalised readout: small extra gain (−0.002 against fixed attention) |
| nonlinear transformation, depth | not tested (out of scope) |

## 3. Experiments and results (1k)

### 3.1 REPRESENTATION-LEARN-001 (`repr-1k.json`)

Attention and offsets alternate with the readout; the penalty on offsets is λ_r.

| arm | best result | at weaker penalties |
|---|---|---|
| R0, today's 17-dimensional addressing | select 6.2634 (−0.009 against U) | — |
| R1, full-width addressing (33 dimensions) | 6.2657 (−0.007, n.s.) | — |
| R3, per-word addressing offsets | 6.2651 at 1e-2 | no admissible round (did not converge) |
| R5, per-word input offsets | −0.005 at 1e-1 | **+0.047 (1e-2), +0.20 (1e-3)** |
| R5u, the same with attention uniform | +0.005 at 1e-1 | +0.055 (1e-2) |
| R4, per-word value offsets | −0.006 at 1e-1 | +0.038 (1e-2) |

- **R2,** a learned addressing projection, was not run: it is a rank-limited reparameterisation of R1.
- **Training against dev:** R5 at 1e-3 improved training loss by 0.66 bits while dev rose 0.17. Novel
  bigrams went from 10.23 to 11.47 bits.

### 3.2 Soft tying and its controls (`tie-1k.json`, `tie-ctrl-1k.json`)

**Selection on dev:** λ_t = 1e-5 for U (β 2.24); λ_t = 3e-5 for BC (β 2.05).

| at the chosen λ_t | U | BC |
|---|---|---|
| tied − untied with the same read-block penalty: overall | +0.002 | +0.002 |
| tied − untied with the same read-block penalty: retrieval-eligible | **−0.054 [−0.065, −0.045]** | **−0.073 [−0.088, −0.061]** |
| tied − shuffled prior: retrieval-eligible | **−0.055 [−0.066, −0.046]** | **−0.075 [−0.090, −0.062]** |
| shuffled prior's β | 0.95 | 0.54 |

### 3.3 Read integration (`integrate-1k.json`)

Each contrast is against the raw [e; read] under the same attention.

| variant | U | BC |
|---|---|---|
| N1: read normalised | +0.095 | +0.107 |
| N2: read norm as a feature | +0.013 (retrieval −0.029) | +0.014 (retrieval −0.026) |
| G1: query gate | +0.069 | +0.090 |
| G2: context gate | +0.065 | +0.083 |
| G1n: mean-normalised query gate | no gate wins on dev | no gate wins on dev |
| G2n: mean-normalised context gate | no gate wins on dev | no gate wins on dev (5.9387 against 5.9379) |

### 3.4 Block penalties and cooperative learning (`blockpen-1k.json`, `coop-1k.json`, `combo-1k.json`)

**Penalty choices on dev:**
- U: uniform (λ_C = λ_R = 1e-5).
- BC: λ_C = 1e-5, λ_R = 3e-5. Against BC with a uniform penalty, that's −0.022 [−0.032, −0.011] overall,
  and every subgroup improves (novel bigrams −0.050).

**Cooperative BC** (attention re-learned against that readout, round 1, dev 5.9310, select 6.2377):

| BC (cooperative) against | overall | novel bigrams | common set | retrieval-eligible |
|---|---|---|---|---|
| U | −0.035 | −0.063 | −0.031 | +0.031 (worse) |
| fixed-attention block penalty | −0.002 | | | |

**With tying added:**
- Tied − untied: retrieval −0.067, others +0.007.
- Tied − U: overall −0.032, retrieval −0.036, not eligible −0.032, novel bigrams −0.063, common −0.031.
- Dev prefers untied by 0.0009.

### 3.5 Shared nonlinear corrections (`shared-1k.json`)

The correction is e + A·relu(Pe): P is fixed and random (64 × 32), A is learned.
- **SV (values) on cooperative BC:** dev −0.011 at λ_A 1e-2, select −0.0005 (n.s.). At λ_A 1e-3, no
  correction wins on dev.
- **SI (inputs):** no correction wins on dev.
- **U arms:** *(see json)*

## 4. 10k (`tie-10k.json`, `blockpen-10k.json`, `b-10k.json`)

**Readout penalties at 10k (dev, uniform attention):**

| λ_w (λ_b = 1e-5) | dev |
|---|---|
| 1e-5 | 5.3697 |
| 3e-6 | 5.2541 |
| **1e-6** | **5.2378** (chosen; at the grid edge) |

λ_b = 1e-6 gave 5.2426, so **λ_b = 1e-5** stays. Fits took 700-1,100 s each under load.

| 10k, select | bits | against |
|---|---|---|
| early-stopped U (ATTENTION-LEARN-003) | 5.3371 | |
| early-stopped BC (ATTENTION-LEARN-003) | 5.2574 | |
| **penalised U** | **5.2464** | −0.091 against early-stopped U |
| **penalised BC**, one round (λ_M 1e-2, λ_q 1e-3) | **5.1936** | **BC − U −0.053 [−0.061, −0.045], counts** |
| penalised BC, read block 3 × λ_w | 5.2099 | +0.016 against BC with the uniform penalty |
| penalised B (distance only), one round | 5.1979 | B − U −0.049 [−0.056, −0.041]; **BC − B −0.0043 [−0.0054, −0.0032]** (retrieval −0.013) |
| penalised BC, soft-tied (λ_t = λ_w, β 2.70) | 5.1942 | tied − untied: overall +0.0006 (n.s.); **retrieval −0.013 [−0.019, −0.008]** |
| penalised BC, soft-tied (λ_t = 3 × λ_w, β 2.50) | 5.2093 | +0.016 against untied (the stronger read-block penalty again) |
| TF-ATT-1 / TF-ATT-4 (6k steps, 3-seed means; corrected) | 5.410 / 5.202 | BC − TF-ATT-4 −0.008 [−0.037, +0.018]; level (section 10) |

BC − U by subgroup:

| retrieval-eligible | not eligible | novel bigrams | common set |
|---|---|---|---|
| −0.033 | −0.054 | −0.039 | −0.051 |

## 5. Best configuration and checkpoints

**1k:** cooperative BC with the block-penalised readout. Select 6.2377 (dev 5.9310); BC − U is −0.035.
- `ckpt/explore-1k-BCcoop` (untied).
- `ckpt/explore-1k-BCcoop-tied` (the tied variant: select 6.2399, better than U in every subgroup).
- Both reproduce through the engine, with a per-token gap of 1.1e-12 (`v6/derive_overnight.py`).

**10k:** penalised BC, one round, uniform penalty (λ_w 1e-6, λ_b 1e-5). Select 5.1936.
- **Checkpoint `ckpt/explore-10k-BC-pen`:** derived from `ckpt/fblock-F1-10k` (identical representations).
  The engine reproduces select 5.193625, with a per-token gap of 7.3e-13.

## 6. Negative results and weakened hypotheses

- **"Attention lacks addressing capacity":** weakened at 1k (R1, R3).
- **"Free representation learning will close the gap":** weakened. Per-word refinement memorises at
  every place tried (inputs, values, addressing), consistent with REPRESENTATION-001A.
- **"The model needs to learn when to use context":** not supported in these forms. Every gate lost to no
  gate.
- **"Normalisation helps":** the read norm carries information.

## 7. Engine

- **Merged into qlm main (PR #5):** the native grouped penalised readout (√m), streamed attention
  forward and gradient (bounded memory), and the penalised kernel.
- **Pending your approval:** a local qb doc-comment fix (85f760f).
- **Changed tonight:** `pread.fit_pre` now takes per-row penalties.
- The tied objective, with its prior, is still numpy over the full vocabulary. Tying breaks the
  interchangeability of unseen classes, so the collapse doesn't apply.

## 8. Remaining limitations

- Everything is at 1k, apart from section 4: one size, exploratory, chosen on dev.
- The 1k gains are 0.02-0.035 bits, under the 0.05 research threshold. They are reproducible within
  the 1k setup, with intervals excluding 0.
- No generation measure was taken tonight.

## 9. Recommended next experiments

1. **Qualify the 10k result** (registered, overnight-sized):
   - extend the λ_w grid below 1e-6;
   - run the start-independence and refit controls at 10k;
   - run BC with up to 3 rounds;
   - add B at 10k for the content-versus-distance split;
   - then score the qualified model against TF-ATT-1 and TF-ATT-4, with all three transformer seeds.
2. **The matched learning curve (LEARNING-CURVE-001) under the penalised rule.** Attention's matched gain
   now grows from about 0.01 (1k) to 0.053 (10k). The curve is the question: does the gap to the
   transformer stop widening when the readout is learned properly?
3. **Tying at 10k and 100k** for recall, measured on name recall (NAME-RECALL) and story context. Its
   effect is on recall, not on the overall mean.
4. **Read-block penalty:** treat it as a per-N hyperparameter. It helps at 1k and hurts at 3× at 10k.
5. **Methodology** (`v6/explore_devsel.py`, `devsel-1k.json`): across 45 of tonight's 1k configurations, dev
   0-999 and select differences correlate at r = 0.98, and their signs agree 93% of the time.
   - Every dev gain of at least 0.015 bits also improved select (11 of 11), at about half the size.
   - Dev gains under 0.015 carried over only 3 times in 5.
   - **Correction (advisor review):** this is an exploratory observation, not a selection rule. The 45
     configurations are related (shared attention, nested penalties), so they are not independent
     tests, and both splits have been consulted repeatedly tonight. 0.015 was read off the same data
     it describes; it would need a fresh set of configurations to be tested as a rule.
6. **Engine:** a native kernel for the tied objective with a prior (it can't use the class collapse).

## 10. Addendum (2026-12-01, after the advisor review): against every transformer seed

READING ONLY: no fitting. Script `v6/tf_seed_compare.py`; table `docs/tables/explore/tf-seed-compare.json`.
Select split, BLOCK-PARITY-001's frozen story bootstrap. The parity counting rule (interval excludes 0,
size ≥ 0.05, beyond the seed range) is applied descriptively.

| size | Q-LM arm | select | − TF-ATT-4 mean | − TF-ATT-1 mean | retrieval-eligible − TF-ATT-4 |
|---|---|---|---|---|---|
| 1k | BC cooperative | 6.2377 | **−0.361 [−0.400, −0.325]**, counts | −1.036, counts | −0.873 |
| 1k | BC cooperative, tied | 6.2399 | −0.358, counts | −1.034, counts | −0.940 |
| 10k | U penalised | 5.2464 | +0.044 [+0.015, +0.073] | −0.163, counts | −0.165 |
| 10k | B penalised | 5.1979 | −0.004 [−0.033, +0.023] | −0.212, counts | −0.186 |
| 10k | BC penalised | 5.1936 | **−0.008 [−0.037, +0.018]**, level | −0.216, counts | −0.199 [−0.333, −0.071] |
| 10k | BC penalised, tied | 5.1942 | −0.008 [−0.037, +0.019], level | −0.215, counts | −0.212 |

**Transformer seeds:**
- TF-ATT-4: 1k 6.569, 6.541, 6.685 (range 0.144); 10k 5.228, 5.180, 5.198 (range 0.047).
- TF-ATT-1: 1k 7.302, 7.292, 7.227; 10k 5.468, 5.422, 5.339 (range 0.129).

**Readings:**
- **10k is parity with TF-ATT-4, not a lead.** The interval spans 0, and the difference is a sixth of
  the seed range. Per seed: −0.034 [−0.067, −0.002], +0.013 (n.s.), −0.004 (n.s.).
- **1k is a counted lead** over both transformer references, by the parity rule.
- **TF-ATT-1 is beaten at both sizes**, beyond its seed range.
- **Q-LM is better on retrieval-eligible tokens at 10k** (−0.20 against TF-ATT-4, interval excluding 0).
  These are only 1,511 of 25,865 tokens, so they move the total by about −0.012. On the other 24,354
  tokens Q-LM and TF-ATT-4 are level (+0.003). Within-sentence recall is not where Q-LM trails at 10k.
- The distance-only B is already level with TF-ATT-4 (−0.004).
- All Q-LM arms are exploratory and were chosen on dev; the transformers were not tuned per size. This
  is a reading, not the registered qualification.

