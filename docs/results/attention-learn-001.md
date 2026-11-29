# QLM-ATTENTION-LEARN-001: attention learned against prediction beats uniform aggregation (10k)

**Protocol:** `docs/qlm-attention-learn-001-protocol.md`, including its clarifications.

**Setup:**
- F1-10k: embeddings, value table, candidate set (every earlier word), single block and width all
  fixed;
- only the relevance (M, 17 × 17, and 4 band biases: 293 parameters) and the readout are learned;
- every choice on dev 0-999; report on select (dev 1000-2999, 25,865 tokens), a development
  result; confirm5 sealed.

**Tables:**
- `docs/tables/attnlearn-10k.{json,log}`;
- `docs/tables/attnlearn-10k-stats.{json,log}`.

**Checkpoint:** `ckpt/fblock-F1-10k-att-learnU`. It reloads to reproduce L-U's select scores
exactly (per-token gap 0).

## The learning mechanism

Alternating local credit:
1. **Attention step:** with the readout frozen, L-BFGS on the training cross-entropy over (M, bb).
   The gradient passes through the softmax read only:
   - dL/dr_t = W_R (p_t − y_t);
   - per-candidate utility a_tj = (dL/dr_t) · v_j;
   - dL/ds_tj = α_tj (a_tj − Σ_k α_tk a_tk).
2. **Readout step:** FBLOCK's ML refit under the new attention.

Up to 3 rounds; early stopping on dev 0-999 in every step.

**Checks:**
- the gradient matches finite differences to about 1e-8 relative;
- the numpy attention reproduces the engine at the start (5.320950 both ways);
- the final select scores are computed by the Rust engine running the learned relevance natively,
  and equal the numpy model's to 1e-6.

This is a shallow differentiable composition trained by alternating local steps. It is not
end-to-end backpropagation, and it is not gradient-free. Everything ran on CPU.

## Result

| arm | dev 0-999 (by round) | chosen round | select |
|---|---|---|---|
| U: uniform (control) | 5.3334 | — | **5.3371** |
| S: dense softmax, fitted relevance, 2τ0 | 5.3209 | — | 5.3376 |
| **L-S:** learned from S | 5.2651 / 5.2585 / 5.2585 | 2 | **5.2756** |
| **L-U:** learned from uniform (M = 0, bb = 0) | 5.2725 / 5.2612 / 5.2555 | 3 | **5.2659** |

| contrast | diff [95% story bootstrap] | counts | 0-1 | 2-4 | 5-9 | 10+ |
|---|---|---|---|---|---|---|
| **L-U − U** | **−0.0711 [−0.0829, −0.0595]** | **yes** | −0.028 | −0.046 | −0.081 | −0.104 |
| **L-S − U** | **−0.0615 [−0.0747, −0.0485]** | **yes** | −0.030 | −0.037 | −0.066 | −0.093 |
| L-S − S | −0.0620 [−0.0722, −0.0524] | yes | −0.020 | −0.035 | −0.070 | −0.097 |

**Fits:** every attention and readout step of both arms ended by early stopping, so both arms are
readable under the strict rule. Round 3's attention steps did not improve dev 0-999, a development
plateau.

## What the learned attention does (select, `v6/attnlearn_stats.py`)

| arm | effective reads at 10+ (of 13.2) | largest weight at 10+ | entropy at 10+ |
|---|---|---|---|
| U | 13.23 | 0.08 | 3.66 bits |
| S | 11.81 | 0.17 | 3.48 bits |
| L-S | 7.11 | 0.38 | 2.74 bits |
| L-U | 8.54 | 0.30 | 3.03 bits |

For reference, the one-head transformer at 10+ has an entropy of 2.96 bits over its candidates.

**Learned band biases** (distance ≤1, ≤3, ≤7, more):
- L-S: +1.35, +0.32, −0.33, −1.68;
- L-U: +1.20, +0.44, −0.19, −1.45.

Both learn a strong recency gradient.

**Two independently started functions converge** (descriptive):
- top-1 agreement is 0.81-0.84 in every band;
- the Jensen-Shannon divergence between their attention is 0.022-0.026 bits;
- corr(M) = +0.83 and corr(bb, centred) = +0.998;
- their per-token gains over uniform correlate at +0.90.

## Readings

1. **Learned addressing beats uniform aggregation.** Both arms count, at −0.071 and −0.062. This
   is the protocol's milestone: relevance learned against predictive utility does what the
   embedding-residual relevance could not.
2. **Useful addressing can be learned from scratch.** L-U, from exactly uniform, is at least as
   good as L-S, which started from the fitted relevance. The original relevance gives no useful
   head start.
3. **The gain grows with distance** (−0.03 at 0-1, −0.10 at 10+). That is where every earlier
   experiment found Q-LM weakest.
4. **Learned attention is selective,** at about 7-9 effective reads among 13 at 10+. It is close
   to the one-head transformer's spread, and far from uniform. The objective, not the capacity,
   was what limited the addressing: the same 293 parameters, learned differently.
5. **The learned function is stable across initialisations.** It is a property of the objective
   and data, not of the start.

## Against the targets (10k, select, development)

| model | bits per word |
|---|---|
| Q-LM, original damped attention (matched refit) | 5.4790 |
| TF-ATT-1, one head (3-seed mean) | 5.410 |
| Q-LM uniform | 5.3371 |
| **Q-LM learned attention (L-U)** | **5.2659** |
| TF-ATT-4, four heads | 5.202 |

From the original Q-LM to L-U is 0.213 bits. That closes 77% of the original 0.277 gap to the
4-head reference, with one channel and 293 attention parameters.

## Caveats

- **Development results:** select only. Confirmation, 100k, and more transformer seeds are
  outstanding.
- **The rounds:** the round choice and every early stop use dev 0-999.
- **The value table, candidate set and addressing vectors (eq1) are fixed.** Learning those is
  untested.
