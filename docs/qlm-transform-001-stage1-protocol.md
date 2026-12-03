# QLM-TRANSFORM-001 stage 1: 10k screens of M2 and M1 on the frozen FR (PROTOCOL DRAFT)

**Status: DRAFT (2026-12-03). Not registered. No arm has been fitted.** It is registered, with its commit hash written
here, only after the user has read the stage 0 report (`docs/results/transform-001-stage0.md`) and approved the
screens. Design: `docs/qlm-transform-001-design.md`, including its amendments. confirm5 stays sealed.

## Cell and base

- **10k:** d 32, the 10k HMM (K = 257), and the 10k readout split.
- **Base C0:** FR (`runs/explore/coop10k-FR-{p,W}.npy`, dev 4.9939). Its attention is frozen in every arm.
- Every arm refits the **whole** penalised readout. The rule matches FR's own fit: λ_w 1e-6, role rows ×10,
  λ_b 1e-5, `complete` required (grad max ≤ 1e-5).
- **The new columns' penalty** is chosen on dev 0-999 from {1e-7, 1e-6, 1e-5, 1e-4} × the base rate, per arm, with
  the same grid for each arm and its control.

## Arms

| id | added columns | what it tests |
|---|---|---|
| C0 | none (FR as is) | the base |
| CR | none, readout refit with the same rule (expected to return FR) | readout-only control |
| **M2** | indicators of (s, rs) pairs: s is the current word's top HMM state, rs the top state of Σ a_j T[k_j]. Pairs are kept if their readout-split count is ≥ n_min, with n_min chosen on dev from {20, 50, 200}. Variant M2p: the pairs projected to 32 columns by the SVD of their PPMI with the target | conjunctions of current and attended role |
| M2-CC | the same, with rs permuted among positions with the same s (same counts, wrong pairing; causal) | capacity control |
| **M1a** | statistical memory keyed on the full state [e; r; H1; K4]: k-means (1024 or 2048, chosen on dev) on the readout split. The read is F3's memory (`qlm-block` `memory.rs`): the nearest `soft` keys, weights exp(−(d_k − d_0)/τ) normalised, output f = Σ w v_k, entering the readout as new columns. The values are built as F3 built them, and the construction is restated in the registered text. Variant M1r: the value of each centroid is the mean readout-split residual (one-hot target minus FR's prediction), projected to d. soft and τ are chosen on dev | M1, the advisor's priority |
| **M1b** | the same keyed on the read only, [r; K4] | M1, the novel-bigram-safe key |
| M1-CC | M1a with the centroid assignments permuted among positions with the same current word | capacity control |
| M2+M1b | both blocks | the complementarity of section 3b |

M3 (conditional readout on s × rs classes) and M5/M6 are not in this stage. M4 is dropped (stage 0, section 4).

## Measures and acceptance (registered with the protocol)

**Prediction:**
- dev 0-999 bits;
- select bits, read **once** for all arms together, with the paired story bootstrap (10,000, rng 0);
- contrasts against C0 and against the arm's CC.

**Populations** (each must be reported): retrieval-eligible, novel bigrams, frequency bands, positions ≤ 4 and > 4.

**A prediction gain counts only if all of these hold:**
- the select interval against C0 excludes 0;
- the interval against the arm's CC also excludes 0;
- novel bigrams do not get worse by more than +0.02 (the point estimate).

**Generation (co-primary).** Run on C0 and on each arm that passes on prediction.

A 10k generation path does not exist yet. `v6/gen_model.py` is 100k-only, so building it is part of this stage, with
parity against the fit's per-token bits first.

- **Settings:** 2-sentence prompts, 3 generated sentences, 8 samples, T = 1, common random numbers.
- **Prompt sets:**
  - for any choice: **dev 0-999 stories**;
  - for the reading: GEN-BIND's 121 select prompts, read once alongside select prediction.
- **Measures:**
  - J1 bits per token;
  - pronoun agreement;
  - name recall;
  - sentences with a repeated bigram;
  - ST coherence gain;
  - `tools/gen_breaks.py` sentence breaks.
- **Paired contrasts:** arm − C0 on each measure, with a paired bootstrap over prompts (10,000, rng 0).
- **Verdicts:**
  - **improves:** the interval excludes 0 in the good direction for J1, and no other measure is worse with its
    interval excluding 0;
  - **worse:** any measure is worse with its interval excluding 0;
  - **otherwise unchanged.**
- An arm that gains on prediction and is "worse" on generation is reported as a negative for this stage.

**Blinded samples** (amendment 8):
- 20 prompts × (C0 + each arm), one sample each, at the same seed;
- arm labels replaced by random codes;
- the key is kept in a separate file (`docs/stories/transform-001/blind-key.json`) that is not opened before the reading
  is written.

**Cost** (amendment 9). Per arm:
- added parameters;
- storage (MB);
- fit wall time;
- inference cost per token (the added operations, and measured µs per token on the numpy prototype).

## Conduct

- One arm at a time, 4-6 threads, nice 5, every job bounded.
- Each arm is about 0.5-1 h, so the stage is about 6-8 h in total. It runs in pieces, never overlapping the peer's
  heavy jobs.
- Select is read once at the end; any rerun after that is reported as a second consultation.
- Negative and incomplete arms are kept.
- Stage 2 (combination and generation at 10k) and stage 3 (100k) need their own registration, and the user's approval
  for 100k.
