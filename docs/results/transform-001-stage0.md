# QLM-TRANSFORM-001 stage 0: diagnostics on the frozen FR (2026-12-03; EXPLORATORY, dev only)

**Status.** Stage 0 of `docs/qlm-transform-001-design.md`, approved by the advisor's review of 2026-12-03 ("Approve
TRANSFORM-001 Stage 0 diagnostics"). No model was fitted, apart from the block-only M4 information probe (section 4),
whose corrections are discarded. Only the readout split and dev 0-999 were used. **Select and confirm5 were not read.**
Nothing here is registered or promoted.

- Scripts: `v6/transform_diag.py` (sections 1-3), `v6/transform_m4probe.py` (section 4).
- Tables: `docs/tables/explore/transform-diag-{10k,100k}.json`, `docs/tables/explore/transform-m4probe-10k.json`.
- Logs: `runs/explore/tdiag/`.
- Base: FR at each scale, i.e. COOP-ATTN-001's attention plus readout refit.
  - 10k: `runs/explore/coop10k-FR-{p,W}.npy`.
  - 100k: `runs/explore/coop100k-FR-{p,W}.npy`, the qualified checkpoint's parameters.
  - The scripts' numpy state reproduces the recorded FR dev bits: 4.993886 at 10k and 4.456764 at 100k, both within
    1e-14.

## 1. Where FR's dev loss sits

Dev 0-999: 14,199 tokens. "Share" is the population's share of FR's total dev bits.

| population | tokens (10k / 100k) | FR bits 10k | FR bits 100k | share of loss 100k |
|---|---|---|---|---|
| all | 14,199 | 4.994 | 4.457 | 1.000 |
| retrieval-eligible (target earlier in the sentence) | 879 | 3.763 | 3.330 | 0.046 |
| not eligible | 13,320 | 5.075 | 4.531 | 0.954 |
| novel bigram ((current word, target) unseen in the readout split) | 1,715 / 1,195 | 10.738 | 10.251 | 0.194 |
| target top 50 | 7,480 / 7,545 | 3.030 | 2.700 | 0.322 |
| target 51-500 | 4,082 / 4,054 | 6.725 | 6.128 | 0.393 |
| target rarer (seen) | 1,382 / 1,522 | 11.572 | 10.909 | 0.262 |
| target unseen in the readout split | 255 / 78 | 18.652 | 18.215 | 0.022 |
| position ≤ 4 | 4,991 | 5.066 | 4.625 | 0.365 |
| position > 4 | 9,208 | 4.955 | 4.365 | 0.635 |

The loss is not where retrieval is: retrieval-eligible tokens carry under 5% of it. About 65% sits on mid-frequency and
rare targets. Novel bigrams are 8% of tokens but 19% of the loss at 100k.

## 2. Residual headroom by context key: held-out, smoothed, cross-fitted

**Method** (`v6/transform_diag.py` docstring):

- For a discrete causal key k, count on the readout split what happened, c(k, y), and what FR expected, m(k, y), the
  sum of FR's predicted probabilities.
- The corrected predictor is P' ∝ P_FR · ((c + β)/(m + β))^w. It backs off to FR as the counts thin out.
- (β, w) is chosen on one half of dev 0-999 (stories by parity of story id) and scored on the other half, both ways
  round. Every token is scored by parameters chosen without it.
- **This is a held-out cross-entropy diagnostic. It is not an upper bound, nor a lower bound,** on what a fitted
  mechanism with that key would achieve. It measures how much the key's context says that FR's state does not
  already use, after smoothing.

Bits minus FR (negative is better), with 95% story-bootstrap intervals. "Novel" is the novel-bigram population and
"rare" is the rarer-seen targets.

| key | mechanism | 10k: all [95%] | 100k: all [95%] | 100k elig. | 100k novel | 100k rare | dev keys (100k) |
|---|---|---|---|---|---|---|---|
| **attention-free** | | | | | | | |
| w (current word) | lexical | −0.057 [−0.064, −0.050] | −0.048 [−0.054, −0.041] | −0.058 | **+0.330** | −0.087 | 1,154 |
| s (current word's top HMM state) | M3's class | −0.022 [−0.026, −0.018] | −0.035 [−0.041, −0.029] | −0.050 | +0.135 | −0.099 | 249 |
| f (top state of the forecast h A) | M4 (discrete) | −0.012 [−0.015, −0.009] | −0.020 [−0.024, −0.016] | −0.019 | +0.074 | −0.085 | 87 |
| s × f | | −0.025 [−0.029, −0.020] | −0.039 [−0.045, −0.034] | −0.050 | +0.126 | −0.101 | 433 |
| k-means 1024 on [e; H1] | M1 without attention (F2-like) | −0.047 [−0.053, −0.041] | −0.051 [−0.058, −0.045] | −0.072 | +0.229 | −0.098 | 799 |
| **after attention** | | | | | | | |
| rs (top state of the attended role Σ a_j T[k_j]) | | −0.031 [−0.036, −0.026] | −0.028 [−0.034, −0.023] | −0.016 | **−0.014** | −0.077 | 230 |
| **s × rs** | **M2's key** | **−0.076 [−0.084, −0.068]** | **−0.090 [−0.100, −0.080]** | −0.094 | +0.014 | −0.136 | 3,448 |
| w × rs | lexicalised M2 | −0.089 [−0.100, −0.079] | −0.101 [−0.111, −0.090] | −0.125 | +0.083 | −0.127 | 4,820 |
| k-means 1024 on [e; r] | F3's key | −0.075 [−0.083, −0.067] | −0.082 [−0.090, −0.073] | −0.097 | +0.058 | −0.143 | 933 |
| **k-means 1024 on [e; r; H1; K4]** | **M1** | **−0.079 [−0.087, −0.071]** | **−0.084 [−0.092, −0.075]** | −0.113 | +0.048 | −0.143 | 935 |
| k-means 1024 on [r; K4] | M1, read only | −0.072 [−0.081, −0.063] | −0.074 [−0.082, −0.066] | −0.044 | **−0.055** | −0.096 | 888 |
| k-means 256 on [e; r; H1; K4] | M1, coarser | −0.042 [−0.047, −0.038] | −0.040 [−0.046, −0.034] | −0.060 | +0.042 | −0.089 | 254 |
| **capacity controls (causal)** | | | | | | | |
| CC: s × rs, rs permuted among positions with the same s | M2's CC | −0.006 [−0.008, −0.003] | −0.006 [−0.008, −0.003] | −0.015 | +0.012 | 0.000 | 3,448 |
| CC: k-means-full assignments permuted among positions with the same current word | M1's CC | −0.010 [−0.012, −0.008] | −0.010 [−0.014, −0.006] | −0.013 | +0.027 | −0.022 | 935 |

The two halves chose the same (β, w) for almost every key: β = 0.5 with w = 0.75, or β = 2 with w = 1.
**β = 0.5 is the edge of the grid**, so the smallest-β keys may be slightly understated.

## 3. Readings

1. **Combinations carry information that FR's log-linear readout does not use, and the controls show it is the
   combination.**
   - M2's key s × rs (current role × attended role) is worth −0.090 at 100k; its capacity control is worth −0.006.
     Neither part alone comes close: s gives −0.035 and rs −0.028.
   - M1's full-state memory key is worth −0.084; its control is worth −0.010.
   - The headroom grows from 10k to 100k for s × rs (−0.076 → −0.090), and less for the memory keys.
2. **Role enrichment adds little to the memory key.** k-means on the full state beats F3's [e; r] key by only 0.002
   overall (100k) and 0.016 on retrieval-eligible tokens. The roles' contribution to the state is already used by the
   readout. **Cluster granularity matters more:** 1024 centroids give −0.084, and 256 give −0.040. 1024 is the top
   of the range tried.
3. **The current word's identity buys loss and costs generalisation.** Every key containing the current word (or e)
   makes novel bigrams worse:
   - w: +0.330;
   - k-means on [e; H1]: +0.229;
   - w × rs: +0.083;
   - k-means-full: +0.048.

   Keys built only from what was read (rs; k-means on [r; K4]) improve novel bigrams (−0.014, −0.055) and keep most of
   the overall headroom (k-means on [r; K4]: −0.074). This is lesson 3 of the survey (e ⊙ r traded novel bigrams for
   retrieval), now measured on the key rather than found afterwards.
4. **With and without attention are different responsibilities** (amendment 5).
   - The best attention-free keys give about −0.05: k-means on [e; H1] −0.051; the lexical key −0.048, mostly
     memorisation.
   - The keys using the read give −0.07 to −0.10.
   - This mirrors F2 vs F3 (0.020 vs 0.139), on a stronger base.
5. **The forecast (M4) as a discrete key adds little to the current state:** s × f −0.039 against s −0.035. The
   continuous probe (section 4) tests whether h A P carries more than the dropped SVD directions.
6. **Where the headroom falls:** mostly on mid and rare targets (rare: −0.14) and on positions > 4, not on retrieval.
   Retrieval-eligible tokens gain −0.09 to −0.12, but they are under 5% of the loss.

These numbers overlap. They are not additive, and no combination was measured.

## 4. M4 information probe (10k; block-only correction to the frozen FR)

PENDING (running at the time of writing; filled in below when it finishes).

## 5. Recommended stage-1 screen order (10k; protocol to be registered before any fit)

1. **M2, sparse role conjunctions on s × rs**, with:
   - the permuted-within-s CC;
   - a novel-bigram-safe variant (read-state conjunctions only).
   It has the largest compact, non-lexical headroom (−0.076 / −0.090), it grows with scale, its CC is near zero, and
   its novel-bigram cost is small (+0.014 at 100k). It is the most direct test of "derive new evidence from
   combinations".
2. **M1, the state-keyed memory**, in two key variants:
   - the full state (the advisor's priority; the best overall);
   - the read-only key [r; K4], which keeps generalisation and is the one to prefer if novel bigrams are protected.
   Both use 1024 centroids, with 2048 as a dev-chosen option since granularity mattered. F3's [e; r] key is the
   historical reference.
3. **M3, conditional readout:** classes s × rs, not s alone (s alone has only −0.035 headroom). This overlaps M2, so
   it runs after M2 with the parameter accounting of amendment 2.
4. **M4:** depends on section 4. On the discrete evidence it is last.

Before stage 1, two cheap diagnostics are still worth running:
- the M1 + M2 combination (does s × rs add to the memory?);
- the same table with β down to 0.1.
