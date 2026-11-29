# QLM-ATTENTION-LEARN-003: query-dependent band attention

**Status:** frozen 2026-11-29, committed 23:46:37Z, before any run. The first launch failed at setup on an unpacking error, before any fit.

**Background:** ATTENTION-LEARN-002 (`docs/results/attention-learn-002.md`).
- At 10k on select, four learned distance biases (P) score 5.2766, recovering 85% of the
  learned-attention gain over uniform.
- Content relevance adds a real but small −0.011 beyond them (CP = 5.2659).
- Position-only attention can be executed exactly at a constant cost per token.

**The question:** does making each band's preference depend on the current word,
s_tj = q_t · qb[band(j)], improve on fixed distance weighting? If so, how much of the
content-and-position model does it recover, without per-word content scoring?

## The mechanism (as ATTENTION-LEARN-001 and 002)

The engine's relevance is s = q M k + bb[band] + q · qb[band] (engine 8b48d03: qb is 4 × 17,
optional, absent in every fitted checkpoint).
- **B (68 parameters):** learns only qb. eq1's last component is a constant 1, so qb includes a plain
  per-band bias and **B nests P exactly**.
- Every score in B is shared by all the words of a band, so B can be executed from per-band value
  sums: constant cost per token.

Everything else is as before:
- candidates: every earlier word;
- dense softmax with the temperature absorbed;
- embeddings, values and eq1 fixed;
- alternating attention and readout steps, up to 3 rounds chosen on dev 0-999;
- early stopping on dev 0-999 in every step, and strict admissibility;
- every arm starts from exactly uniform (all relevance parameters 0), with the uniform checkpoint's
  readout;
- final select scores computed by the engine, cross-checked against the numpy model.

| arm | learned | parameters | per-token attention cost in context length |
|---|---|---|---|
| U | none (reused) | 0 | O(1) |
| P | bb (reused from ATTENTION-LEARN-002) | 4 | O(1) |
| **B** | qb | 68 | O(1) |
| **BC** | qb + M | 357 | O(n) |
| CP | M + bb (ATTENTION-LEARN-001's L-U, reused) | 293 | O(n) |

## Readings

A difference counts if its 95% story-bootstrap interval excludes 0 and its size is at least 0.05.
- **B − P:** does query-dependent distance weighting beat fixed distance weighting?
- **B − U:** reported for completeness.
- **CP − B:** what per-word content scoring adds over the constant-cost B. Whether B is non-inferior is decided by the rule
  below.
- **BC − B:** does individual content addressing add beyond query-dependent bands?
- **BC − CP:** do query-dependent bands add beyond content and fixed bands?
- **Also reported:**
  - every contrast by position band;
  - attention statistics for B and BC;
  - B's learned qb: its norm per band, and the part on eq1's constant component (the plain bias)
    against the query-dependent part.

**Afterwards, only if B is competitive** (CP − B does not count): the engine's band-aggregate
execution path.
- Parity against the per-node path on long synthetic sequences (10k-100k tokens), with compensated
  summation for the distant band and the maximum deviation reported.
- Measured per-token attention time across context lengths, and attention-state memory reported
  separately from token history.

**Not in scope:** learned decay, output gating (next, in that order), eq1 capacity, multiple
channels, 100k. confirm5 stays sealed.

**Non-inferiority rule** (on review, during the run; before any select result exists):
- "B is the cheaper equivalent of CP within the threshold" is claimed only if CP − B's 95% interval
  lies entirely above −0.05, so that B is at most 0.05 worse.
- CP − B merely not counting is not non-inferiority.
- **Passing shows that B is acceptably close to CP in prediction. It does not show that the two
  are interchangeable in every respect.**
- **The Python interface:** `relevance()` returns (M, bb) as before (engine fix, after this run
  started), and qb comes from `relevance_qb()`. This script's three-value unpacking is updated after
  the run. The running process is unaffected.
