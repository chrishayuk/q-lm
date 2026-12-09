# QLM-NAME-RECALL-E5: within-sentence contextual keys (video 2, E5)

**Status:** FROZEN 2026-12-09, before any E5 model is fitted or evaluated. The owner's go for E5 was given directly in
qlm-d8's session on 2026-12-09.

**Question:** if earlier words get a contextual key (the previous word's identity), does a one-block fr-like model
recall *which* name came after "named"?

## Pre-check (before freezing, on the published checkpoints; `v6/e5_ceiling.py`, `v6/e5_copy_need.py`)

This is the routing ceiling: attention forced onto the earlier name X (NAME-RECALL-002's A2), with the current values
and readout. No key can do better than this.

| | S as fitted (A0) | S with perfect routing (A2) | X is the top name, A0 | X is the top name, A2 |
|---|---|---|---|---|
| bc | +0.028 [−0.078, +0.137] | +0.437 [+0.004, +0.905] (= NAME-RECALL-002) | 2.2% | 5.6% |
| fr | +0.017 [−0.101, +0.138] | +0.491 [+0.193, +0.808] | 1.9% | **0%** |

- On fr, with all attention on X, X still trails the best other name by a median **3.31 logits** (p75 4.90).
- fr's own attention on X has a median weight of 0.027.
- Two things are missing:
  1. **routing:** the key, the subject of E5;
  2. **identity decoding:** the static value read through the readout does not make the read name win.
- **Registered prediction:** keys alone (E5-K) can raise S but **cannot** pass the swap criterion. This is stated before
  any fit.

## Arms

- **fr:** published (baseline). **bc:** published (baseline).
- **E5-K (keys):**
  - Within-sentence key of earlier position j = [static addressing vector of w_j ; c_j], where c_j is the previous word's
    static vector through a learned rank-r projection C (r = 8). The query side gains the matching block Qc.
  - C and Qc are fitted with fr's local attention fit, through the frozen readout, alternating with the readout refit.
    The other fr parameters start from fr.
  - The previous-word feature is supplied by construction. The block learns to use it. Say exactly that.
- **E5-KC (keys + copy), only with the owner's separate approval:**
  - E5-K plus an attention-weighted copy term: logit(w) += β · Σ_j a_j [w_j = w], with β fitted (one scalar per
    query-word class, at most 8).
  - It is the within-sentence analogue of the story memory's content cache.

## Fitting data

The TinyStories training sentences fr was fitted on (the same count). The 54 names appear only as they occur naturally.
**No NAME-RECALL frame is fitted on.** Early stopping and λ on the dev split (0–999).

## Measures (unchanged from NAME-RECALL-001)

54 names (STORY-CONTEXT-001's lexicon minus the, mr, blue) × frames F1–F5. For each name, frames are averaged.

- **S** = read(N) − mean over the other names of read(N'). For E5-KC, the copy term counts as part of the read.
- **Swap** = the share of the 54 names that are the top name by full logit in ≥ 3 of 5 frames.
- **Cost:** bits/token on TinyStories validation lines 0–999 (dev), against fr.

## Gate (PASS needs all three)

1. Mean S is above fr's: paired over names, the 95% bootstrap interval (10,000 resamples, seed 0) of S(arm) − S(fr)
   excludes 0.
2. Swap ≥ 50% of the 54 names (fr: 1.9%).
3. Report the cost. Over +0.02 bits/token is recorded as a cost, not a fail.

**Confirmation:** the sealed frames C1–C5 of NAME-RECALL-002, run **once**, after the arm is chosen on F1–F5.

**Outputs:** `runs/e5/`, `docs/results/name-recall-e5.md`. The result is reported whatever it is.
