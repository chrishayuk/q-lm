# QLM-TRANSFORM-001 stage 1 (10k): results (EXPLORATORY)

**Protocol.** `docs/qlm-transform-001-stage1-protocol.md`, registered at commit **f8c41cc** before any stage-1 arm ran.
FR is frozen. One block, one attention channel. confirm5 is sealed, and COMPARE-001 is still draft.

- **Part A** (M0, direct statistical correction): **done.** Select was read once, at 2026-12-03T23:53:10Z.
- **Part B** (fitted features in the readout): not yet run.

## Part A: M0, the direct statistical correction

**Mechanism** (`v6/transform_m0.py`):

- P'(y | prefix) ∝ P_FR(y | prefix) · Π_j ((c_j + β_j)/(m_j + β_j))^{w_j}.
- c_j(k, y) are target counts under key k on the readout split. m_j(k, y) is the sum of FR's predicted probabilities
  over the same positions.
- The tables are frozen training statistics. Only (β, w) and the cluster count are chosen on dev.
- No readout is refitted.

**Run record:**
- The first run stopped on a bug in the capacity accounting (`KeyError` on a control's centroid name), before select.
  Its deterministic searches were reused, and the rerun read select once (log `runs/explore/tdiag/m0-10k-run2.log`;
  the first run's JSON is kept as `runs/explore/tdiag/transform-m0-10k-run1.json`).
- C0 reproduces FR's dev bits (4.993886) and recorded select bits (5.013018) within 1e-8.

### Prediction (bits per word relative to C0; paired story bootstrap, 10,000 resamples, rng 0)

| arm | dev, fully cross-fitted | select | select − C0 [95%] | select − control [95%] | elig. | novel bigrams | rare | counts? |
|---|---|---|---|---|---|---|---|---|
| C0 (FR) | — | 5.0130 | — | — | | | | |
| M0-M2 | −0.076 [−0.085, −0.068] | 4.9401 | −0.073 [−0.081, −0.065] | −0.069 [−0.077, −0.062] | −0.081 | **+0.046** | −0.050 | no: fails the novel-bigram gate |
| **M0-M1b** (read-only memory) | −0.076 [−0.085, −0.067] | 4.9367 | **−0.076 [−0.084, −0.069]** | −0.077 [−0.085, −0.070] | −0.062 | **−0.050** | −0.054 | **yes** |
| **M0-M2+M1b** (primary) | −0.120 [−0.131, −0.108] | **4.8934** | **−0.120 [−0.130, −0.109]** | **−0.117 [−0.127, −0.107]** | −0.123 | **−0.008** | −0.096 | **yes** |
| M0-M1a (full-state memory) | −0.092 [−0.101, −0.083] | 4.9215 | −0.092 [−0.101, −0.082] | −0.085 [−0.094, −0.075] | −0.087 | +0.022 | −0.057 | no: novel bigrams +0.022 > +0.02 |
| M0-M2+M1a | −0.114 [−0.125, −0.103] | 4.9018 | −0.111 [−0.123, −0.099] | (no combined control registered) | −0.123 | +0.043 | −0.061 | — |
| CC-M2 | −0.005 | 5.0095 | −0.004 [−0.005, −0.002] | | | +0.011 | | control |
| CC-M1b | +0.001 | 5.0137 | +0.001 [+0.000, +0.001] | | | −0.000 | | control |
| CC-M2+M1b | −0.004 | 5.0102 | −0.003 [−0.005, −0.001] | | | +0.011 | | control |
| CC-M1a | −0.009 | 5.0060 | −0.007 [−0.009, −0.005] | | | +0.019 | | control |

**Final coefficients (all of dev):**
- M0-M2+M1b: M2 at β 0.25, w 0.5; M1b with 2048 clusters at β 2, w 1.0.
- Every single-key arm chose w = 1.0, the top of the registered grid, and 2048 clusters, the top of the cluster range.
  Both edges may understate the single-key arms.

**Readings:**
1. **The primary combination counts.** −0.120 on select against C0 and −0.117 against its capacity control. Novel
   bigrams improve slightly. The fully cross-fitted dev number (no coefficient shared across folds) matches select:
   −0.120. So stage 0's shared-β leak did not inflate the diagnostic.
2. **The read-only memory generalises; the conjunction alone does not, at 10k.**
   - M1b improves novel bigrams by −0.050.
   - M2 alone costs +0.046 on novel bigrams; at 100k in stage 0 it cost +0.014.
   - Combined, M1b's generalisation offsets M2's cost.
3. **The controls are near zero**, between −0.007 and +0.001. The capacity controls are causal: tables built from
   permuted training keys and looked up with the true key, so they are computable in generation.
4. **Full-state memory** (M1a) gains more overall than M1b (−0.092 against −0.076), but it costs novel bigrams. As at
   100k, the current-word identity buys loss at the cost of generalisation.

### Capacity and cost (M0-M2+M1b)

| quantity | value |
|---|---|
| keys | M2: 12,952 (s, rs) pairs seen in the readout split; M1b: 2,048 centroids over 64 standardised columns |
| dense tables (c and m, float32) | 976 MB (128 M values per table set: 15,000 keys × 8,526 classes) |
| entries with \|w log ratio\| > 0.01 | **1.41 M**. A sparse store of the correction is about FR's readout size (1.10 M parameters) |
| centroids | 0.5 MB |
| table build | single pass over the readout split; tables for every arm in ~40 s |
| inference | key computation reuses the state (argmax of two posteriors; nearest of 2,048 centroids), then one row added per key and a renormalisation: **~20 µs per token** (numpy) |

The dense table is large. The informative part is sparse and about the size of the readout, but no sparse store has
been built or measured yet.

### Generation (co-primary; `v6/transform_gen.py`, scored by `v6/gen_bind_score.py` and `tools/gen_breaks.py`)

**10k generation path, qualified** (`docs/stories/transform-001/qualification.json`):
- per-token select bits equal the numpy FR to 1.1e-14, and the recorded mean;
- incremental (prefix-by-prefix) log-probabilities equal batch ones to 7e-15, for C0, M0-M2+M1b and CC-M2+M1b.

**Settings:** GEN-BIND's 121 select prompts (a repeated consultation, acknowledged), 3 sentences, 8 samples, T = 1,
common random numbers.
- "none" is the model alone.
- "cache" is the saturating story cache with the 100k H1@10 dev betas, **transferred** (no 10k fit exists), identical
  for every arm.

Paired over prompts against C0 under the same memory (bootstrap, 10,000, rng 0):

| measure (registered margin) | M0-M2+M1b, none | control, none | M0-M2+M1b, cache | control, cache |
|---|---|---|---|---|
| **J1 bits per token** (0.03) | **−0.217 [−0.293, −0.143]** | +0.008 [−0.067, +0.084] | **−0.248 [−0.323, −0.177]** | −0.027 [−0.098, +0.043] |
| pronoun agreement (0.02) | +0.007 [−0.027, +0.042] | −0.007 | +0.013 [−0.022, +0.048] | −0.011 |
| name recall (0.02) | +0.002 [−0.006, +0.009] | +0.005 | +0.002 [−0.007, +0.011] | −0.000 |
| repeated bigram (0.01) | −0.008 [−0.018, +0.001] | +0.009 | −0.001 [−0.011, +0.009] | +0.000 |
| ST coherence gain (0.02) | −0.003 [−0.029, +0.024] | −0.012 | −0.001 [−0.027, +0.026] | −0.005 |
| break rate at 12 bits (0.01) | **−0.010 [−0.015, −0.005]** | +0.001 [−0.004, +0.007] | **−0.010 [−0.015, −0.005]** | −0.002 [−0.007, +0.003] |
| *(not registered)* name intrusion | +0.010 [−0.010, +0.030] | −0.002 | **+0.021 [+0.005, +0.037]** | +0.004 |
| *(not registered)* ST bits in story | −0.067 [−0.141, +0.006] | +0.036 | −0.092 [−0.158, −0.030] | −0.017 |

**Verdict** (registered rule):
- **Improves**, in both memory settings.
- J1's interval lies entirely in the good direction, at 7-8× the practical margin, and the control does not move.
- No registered measure is degraded.

**Not registered, reported anyway:**
- With the cache, M0 adds name intrusions (+0.021, names absent from the prompt).
- Sentence breaks fall in familiar contexts (0.154 → 0.138, T = 12, none) but not in novel ones (0.193 → 0.197).
- The gain is in assembling locally familiar material, not in novel composition.
- Story-level coherence (ST coherence gain) is unchanged.

**Blinded samples:**
- 20 prompts × (C0, M0-M2+M1b, CC-M2+M1b), sample 0, codes shuffled per story:
  `docs/stories/transform-001/blind-samples-{none,cache}.txt`.
- Keys are in separate files: `blind-samples-key-{none,cache}.json`.
- The judge's own blind set: `judge-blind-*.txt`.
- No reading of the samples has been written yet.

**Scale caveat:** generations at 10k are poor in absolute terms (J1 6.2 against the human 3.7). These are paired
differences at 10k only.

## Part B

Not run. See the protocol amendment that follows this results file.
