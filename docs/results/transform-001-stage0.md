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

These numbers overlap, so they are not additive. Section 3b measures combinations directly.

## 3b. Follow-up pass at 100k: lower β, 2048 centroids, combinations (`TD_EXTRA=1`; `transform-diag-100k-extra.json`)

- **β grid:** with β down to 0.1, every key still chose β = 0.5, or 2 for k-means on [r; K4]. The β = 0.5 edge of the
  first grid did not understate the headroom.
- **Granularity keeps paying:** 2048 centroids on the full state give −0.106 [−0.117, −0.095], against −0.084 with
  1024 and −0.040 with 256. The novel-bigram cost is unchanged (+0.049).
- **Combinations:** P' ∝ P_FR ρ1^w1 ρ2^w2. Each ρ uses its key's β as chosen on dev half 0, and (w1, w2) is
  cross-fitted on the halves. So there is a little leakage on half 0 through β: both halves chose the same β for these
  keys.

| combination (100k) | all [95%] | elig. | novel | rare | top 50 | 51-500 |
|---|---|---|---|---|---|---|
| s × rs alone | −0.090 [−0.100, −0.080] | −0.094 | +0.014 | −0.136 | | |
| k-means-1024 full alone | −0.084 [−0.092, −0.075] | −0.113 | +0.048 | −0.143 | | |
| s × rs + k-means-1024 full | −0.121 [−0.133, −0.109] | −0.142 | +0.043 | −0.193 | −0.108 | −0.149 |
| **s × rs + k-means-1024 [r; K4]** | **−0.129 [−0.142, −0.115]** | −0.108 | **−0.015** | −0.187 | −0.108 | −0.180 |
| s × rs + k-means-2048 full | −0.138 [−0.151, −0.124] | −0.148 | +0.052 | −0.216 | −0.125 | −0.169 |
| k-means-1024 full + w | −0.104 [−0.115, −0.092] | −0.138 | +0.275 | −0.186 | −0.089 | −0.129 |

- **M1 and M2 are complementary:** together they are worth 0.03-0.05 more than either alone.
- **The best novel-bigram-safe combination** is the conjunction s × rs plus a memory keyed only on what was read
  ([r; K4]): −0.129, with novel bigrams slightly better than FR.
- Adding the lexical key w to the memory buys 0.020 and costs +0.275 on novel bigrams. That is memorisation, and it is
  not recommended.
- For scale: the transformer FFN's contribution after four-head attention at 100k is 0.222 bits (one-head: 0.50).
  These held-out residual corrections reach about 0.13-0.14 on top of FR without fitting anything. They are
  diagnostics on dev, not models.

## 4. M4 information probe (10k; block-only correction to the frozen FR)

**Method** (`v6/transform_m4probe.py`):

- One block Z at a time is standardised and added as a log-linear correction to the frozen FR:
  P' ∝ P_FR · exp(Z B).
- B (columns × 8,526) is fitted on 60,000 random readout-split positions by L-BFGS with an L2 penalty λ ∈ {0.1, 0.03,
  0.01, 0.003}, warm-started down the grid. Every fit converged.
- λ is cross-fitted on the two dev halves.

This is a **block-only probe**. It measures the information a block adds beyond what FR already uses, through a frozen
readout. It is not a joint refit.

The HMM has **K = 257 states** (the "-50" in the file names is not the state count), so H1 keeps 32 of its 256 SVD
directions.

A first run with λ ∈ {1e-4, 1e-3} on 30,000 positions overfitted: both settings were worse than FR on dev. It was
stopped after its first block, and its log is kept (`runs/explore/tdiag/m4probe-10k-run1-lam-too-small.log`).

| block (10k) | columns | dev minus FR [95%] | novel bigrams | pos ≤ 4 | pos > 4 |
|---|---|---|---|---|---|
| M4 = h A P (the proposed forecast) | 32 | −0.0003 [−0.0018, +0.0012] | +0.035 | −0.007 | +0.003 |
| M4-CC = h Ã P (A's rows permuted: a shuffled transition) | 32 | −0.0023 [−0.0039, −0.0007] | +0.015 | −0.002 | −0.002 |
| wider-H1 = the 224 SVD directions P drops | 224 | −0.0101 [−0.0141, −0.0058] | +0.074 | −0.009 | −0.011 |
| full posterior h | 257 | −0.0061 [−0.0114, −0.0005] | +0.107 | −0.010 | −0.004 |
| full forecast h A | 257 | −0.0038 [−0.0066, −0.0009] | +0.065 | −0.006 | −0.003 |

**Reading:**
- **The forecast carries no information beyond FR that a shuffled transition matrix does not.** M4's interval
  includes 0, and the shuffled control does slightly better.
- What linear maps of h add at all (up to −0.010) comes from the SVD directions that P discards (wider-H1). It is
  bought with worse novel bigrams in every case.
- So, on this probe, M4 would be **recovery of projection loss, not grammatical anticipation**: the question the
  advisor asked to separate.
- The whole linear-in-h family is worth ≤ 0.01. Compare the discrete conjunction keys of section 2 (−0.08 to −0.09
  at 10k). The headroom is in combinations, not in further linear views of the posterior.
- **Caveat:** this was measured at 10k only, with a block-only frozen readout and a subsample. It is not run at 100k.

## 5. Recommended stage-1 screen order (10k; the protocol is registered before any fit)

1. **M2, sparse role conjunctions: (current HMM state s) × (top state of the attended role rs).**
   - It has the largest compact, non-lexical headroom: −0.076 at 10k and −0.090 at 100k. It grows with scale.
   - Its capacity control is near zero (−0.006).
   - Its novel-bigram cost is small (+0.014).
   - It is the most direct test of "derive new evidence from combinations".
   - Fitted as indicator (or PPMI-SVD-projected) columns in the penalised readout, with the λ for the new rows chosen
     on dev.
2. **M1, state-keyed statistical memory**, run **with M2 as well as alone** (section 3b: they are complementary). Key
   variants:
   - (a) the full state [e; r; H1; K4], the advisor's priority. It is the best overall but has a novel-bigram cost.
   - (b) the read-only key [r; K4]. It is novel-bigram-safe, and the best combination with M2 (−0.129 at 100k).
   - Centroids: 1024 and 2048, chosen on dev (2048 was better: −0.106 vs −0.084).
   - F3's [e; r] key is the historical reference.
3. **M3, conditional readout on s × rs classes** (not s alone: −0.035). It overlaps M2, so it runs after it, with
   amendment 2's parameter, storage and effective-capacity accounting.
4. **M4: dropped from the screen.** On the probe, its information is no more than a shuffled-transition control's,
   and the small linear-in-h gain is projection recovery. If anything is kept, a wider H1 (more SVD directions) is the
   cheaper test, but the probe puts its ceiling near 0.01 with a novel-bigram cost, so it is not recommended either.

**Generalisation guard for every screen:** the lexical key (current word identity) and any key containing e cost
novel bigrams; up to +0.33 at 100k. Each screen reports novel bigrams as a gate, as the design requires. Where a
lexical and a read-only variant are close overall, the read-only variant is preferred.

**What stage 1 still needs before it runs:**
- the registered protocol, with the generation acceptance criteria (amendment 7);
- the blinded-samples procedure (amendment 8);
- the cost accounting (amendment 9).

Each 10k screen is a penalised readout refit with added columns, roughly 0.5-1 h on 4-6 cores. No 100k work without
approval.
