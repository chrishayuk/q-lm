# QLM-ROLE-001: contextual occurrence roles in the embedding-native block

**Status:** frozen 2026-11-29, before any run.

**Background:**
- `docs/qlm-structure-001-background.md`: the grammar learner doesn't scale to TinyStories; the S1
  HMM roles are the cheap per-occurrence structural state.
- REP-001A: static per-token values don't generalise.

**The question.** F1 reads a representation of a *word*. Does giving it a representation of the
*word in its current context* (a causal HMM role) improve prediction, beyond what a static
representation of the same word gives?

## The structural state (causal, no future information)

- **The HMM:** `data-ts/hmm-10000-50.npz`.
  - 257 states: 256 initialised from v2's class model, seed 1, plus an end state.
  - 50 Baum-Welch iterations on the first 10,000 training sentences. That is the same data, and
    the same budget, as `ckpt/fblock-F1-10k`, which also takes the first 10,000 sentences of
    `data-ts/train.txt`.
  - It is used as trained, and never refitted here.
- **Role of an occurrence:** the forward-filtered posterior over states after reading the prefix
  up to and including that token (`v5/hmm.py` `forward`).
  - It never uses a later token, so it is causal.
- **Projection (fixed now, not tuned):** posteriors are mapped to 32 dimensions by P = (U S)[:, :32]
  - from the SVD of the column-centred matrix log(A E);
  - each row of log(A E) is a state's next-token log-distribution;
  - P is computed from the HMM alone.
  - This keeps the readout refit affordable: 64 + 32 or 64 + 64 inputs, against 64 + 257.

## Arms (at position t, predicting token t; the current node is token t − 1)

Every arm is the F1 state [e(cur); read] plus extra inputs. Each gets the same readout refit.

| arm | extra inputs | question |
|---|---|---|
| K0 | none | the matched refit baseline |
| K1 | the projected one-hot of cur's static class (the HMM's initial state for it) | static class |
| K2 | the projected *token-average* role of cur (its posterior averaged over training occurrences) | static token information from the HMM |
| H1 | the projected causal role of the current occurrence | contextual role |
| H1-shuf | H1 with roles permuted among occurrences of the same token type, separately in each split (seed 0) | does the correct context assignment matter? |
| K3 | K2, plus the read-weighted token-average roles of the read nodes | static control for H2 and H3 |
| H2 | the read-weighted causal roles of the read occurrences, Σ α · role(node) | roles of what is read |
| H3 | H1 + H2 | both |

- At t = 0 (START), the current-node role inputs are zero.
- Words never seen in training have a zero token-average role.

**The readout refit:**
- FBLOCK's ML rule, from the checkpoint's W, with zero rows for the new inputs;
- L-BFGS-B, at most 300 iterations, maxcor 20;
- dev 0-999 checked every 10 iterations, the best kept, stopping after 30 without improvement;
- no penalty;
- trained on train-10000's positions.

Routes and the embedding are the checkpoint's.

## Data roles

- Training: train-10000.
- Every choice and the early stopping: dev 0-999.
- Report: select (dev 1000-2999, 25,865 tokens).
- confirm5 sealed.

## Readings

A difference counts if its 95% story-bootstrap interval excludes 0 and its size is at least 0.05
bits.
- **Contextual roles help beyond static token information:** H1 − K2 counts (negative).
- **The context assignment matters:** H1 − H1-shuf counts (negative).
- **Roles of read occurrences help beyond static:** H2 − K3 counts (negative). H3 − K3 is reported
  too.
- Also reported:
  - every arm minus K0;
  - breakdowns by position, frequency and retrieval eligibility;
  - the refit records.

**Scale:** 10k first. Run at 100k (`data-ts/hmm-100000-50.npz`) only if 10k shows H1 − K2 or H2 − K3
counting.

**Not in scope:**
- role-informed addressing (the next experiment, if roles help);
- held-out-vocabulary tests, which need an emission back-off;
- refitting the HMM;
- F3.

## Revision 1 (on review, 19:55Z; the first launch was stopped during data preparation, before any fit)

- **Added K4:** the read-weighted token-average roles of the read nodes only (32 inputs). It is the
  dimension-matched static control for H2. The reading for H2 becomes **H2 − K4**. H3 − K3 is
  already matched.
- **Added contrasts:** H3 − H1 and H3 − H2 (do the two cooperate?).
- **H1-shuf** permutes roles across occurrences within each split. It is a retrospective
  diagnostic of contextual specificity, not a causal, deployable baseline, and is reported as such.
- **Select scoring is chunked** (2,000 positions at a time).
- **Conditional follow-up, fixed now:** if every reading is negative, the full 257-dimensional
  posterior replaces the 32-dimensional projection for H1, H2 and K2, K4, before the mechanism is
  rejected. The projection keeps 70.9% of the energy, and energy is not predictive information.
