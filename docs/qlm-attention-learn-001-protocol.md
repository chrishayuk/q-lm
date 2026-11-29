# QLM-ATTENTION-LEARN-001: can attention be learned against predictive utility?

**Status:** frozen 2026-11-29 ~22:00Z, before any run.

**Background:** ATTENTION-GAP-001 (`docs/results/attention-gap-001.md`). At 10k on select, with
matched readout refits:
- dense softmax over Q-LM's own relevance scores at 2τ0 scores 5.3376;
- **uniform attention** over every earlier word scores **5.3371**.

Q-LM's relevance (M, band biases) was fitted against an embedding-residual proxy, and adds nothing
over plain averaging.

**The question:** can the relevance parameters, learned directly against next-word prediction,
make attention beat uniform aggregation? No end-to-end backpropagation is used, and everything
else is fixed: embeddings, value table, candidate set (every earlier word), the single block, and
the representation width.

## The mechanism: local credit through one operation, alternated with the readout

**The model.** The read is r_t = Σ_j α_tj v_j, with α_t = softmax_j(s_tj) and
s_tj = q_t M k_j + bb[band(t − 1 − j)].
- q is the current node's addressing vector, and k_j the candidate's (both the checkpoint's eq1).
- v_j is the value row (the embedding).
- The temperature is absorbed into (M, bb).
- The logits are z_t = c_t + r_t W_R, where c_t is the current-word block and the bias.

**Step A, attention:** with the readout W frozen, minimise the training cross-entropy over (M, bb),
293 parameters. The gradient is local to the attention operation:
- dL/dr_t = W_R (p_t − e_{y_t});
- a_tj = (dL/dr_t) · v_j, the predictive utility of reading candidate j;
- dL/ds_tj = α_tj (a_tj − Σ_k α_tk a_tk);
- dL/dM = Σ (dL/ds_tj) q_t k_jᵀ, and dL/dbb[b] = Σ over band b of dL/ds_tj.

The optimiser is L-BFGS-B, with at most 200 iterations. dev 0-999 is checked every 10 iterations,
the best is kept, and the fit stops after 30 without improvement: FBLOCK's own rule.

**Step B, readout:** refit W under the new attention, with FBLOCK's ML rule, from the current W.

**Rounds:** A then B is one round, for at most 3 rounds. The best round is chosen on dev 0-999, and
only that round is scored on select.

Neither step optimises the other component's parameters. Attention never sees a gradient through
more than its own operation and the frozen linear readout.

## Arms (10k; candidate set = every earlier word)

| arm | attention | readout | role |
|---|---|---|---|
| U | uniform | refit (as in ATTENTION-GAP-001 E) | **the control** |
| S | dense softmax, checkpoint relevance, τ = 2τ0 | refit | the current best |
| **L-S** | learned, starting from S's (M/τ, bb/τ) | alternating, from S's W | does predictive learning improve the fitted relevance? |
| **L-U** | learned from M = 0, bb = 0 (exactly uniform), from U's W | alternating | can useful addressing be learned from scratch? |

S and U's readouts come from immutable derived checkpoints:
- S: `ckpt/fblock-F1-10k-att-soft2t`;
- U: `ckpt/fblock-F1-10k-att-uniform`, derived first, and required to reproduce E-uniform's
  recorded scores.

## Readings

A difference counts if its 95% story-bootstrap interval excludes 0 and its size is at least 0.05.
- **Learned addressing beats uniform:** L-S − U or L-U − U counts (negative). This is the
  milestone.
- **Also reported:**
  - L-S − S;
  - the attention statistics on select (entropy, effective reads, largest weight, by band) for
    every arm;
  - the learned band biases;
  - the training and dev trajectories by round;
  - every fit's outcome category (early stopping, convergence, budget, numerical failure). An arm
    whose step A or B ends in budget exhaustion or numerical failure is reported as such and is
    not read.
- **If neither counts:** learning (M, bb) against prediction, at this capacity (17-dimensional
  addressing vectors, 4 bands), cannot beat averaging. That points to addressing capacity and
  content-dependent position as the next experiment.

**Not in scope:** changing the addressing vectors, the values, or the candidate set; multiple
channels; 100k. confirm5 stays sealed.

**Note (before any learning run):** U's checkpoint `ckpt/fblock-F1-10k-att-uniform` scores 5.337068
on select. ATTENTION-GAP-001's E-uniform recorded 5.337069, with a per-token gap of up to 7.8e-6.
- The cause is summation order, not semantics. E-uniform's explicit Python routes and the engine's
  native uniform weighting give states identical to 1.7e-16, and L-BFGS amplifies that difference
  in the refit's path.
- U's control scores are the checkpoint's own, 5.337068.

**Clarifications** (on review, during the run; no fitted select result exists yet):
- **Strict admissibility.** An arm is read only if *every* step up to its chosen round ended by
  early stopping or convergence. Rounds chain, so an inadmissible step contaminates later rounds.
  The script's own choice skips inadmissible rounds; the strict rule overrides it, and is applied
  by `v6/attnlearn_stats.py`.
- **Attention statistics** are computed for every arm (U, S, L-S, L-U) over the whole select
  split, by position band (`v6/attnlearn_stats.py`). The script's in-run statistic (positions
  10+, first 500 sentences) is superseded.
- **A round that does not improve dev 0-999** is a development plateau, not mathematical
  convergence.
