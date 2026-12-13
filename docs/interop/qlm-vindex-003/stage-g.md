# QLM-VINDEX-003, stage G: DEL1N cut at its slots (3c)

**Frozen 2026-12-13 07:58, before the program or native reference is written.** The owner approved it at about 07:47.
Stage F's program plus DEL1N's slot stage, against native `ComposedSession` at `e955b97` with `[exact_log_linear, mask_evidence, slots]` and DEL1N's own settings.

**The mechanism, as read at e955b97** (`slots/{mod,session,read}.rs`, `compose/{rules,stage}.rs`, `sections/slots.rs`):
- **Store:** key → slot class → (value, time). A write overwrites. The clock advances once per committed span.
- **Push:** first the hit (the token is among the current read's weights), giving read_key = the context before the token. Then the context of the last 2 tokens. Then the span, ended by END.
- **Commit at END:** `writes` / `subject` / `focus` (the carry) / `condition` from the rules (label 21, question 23, 7 pronouns, topic).
  - Forward writes go to subject × slot_of[w] for the span's values other than the subject. Later writes in the span win.
  - Then reverse links: each addressable value o gets o × slot_of[subject] ← subject.
  - `last` becomes the subject.
- **Read weights:** the focus keys (the span's focus, or the carry when that is empty). recency^(newest - time) for each held slot.
  - A second hop is weighted rho·a·recency^(age in the second key), without the first key.
  - Weights combine by maximum. The focus keys are removed. consume is false.
- **Learned mix:**
  - λ comes from the fitted table, else (hit + a) / (n + a + b).
  - P(class | key, condition), falling back to the condition-free row.
  - p_state ∝ w · (c + 1/64) / (tot + 1), with beta 0.
  - q = (1 - λ) p + λ p_state, then ln(max(·, 1e-300)). With no weights the distribution is unchanged.
- **After a hit:** a continuation mix μ = N / (N + post_k) · (max/N)².

**Representation.** Existing operations, plus one new generic one: `write_at(region, rows, values, conflict)` (larql-program, research/vindex-003). It replaces rows of a fixed region at integer indices.
- Every index is checked before any row changes. An index out of range refuses the step, and so does a duplicate under `refuse`.
- Rows are written in order, so under `last` the later write wins. No rows means no change.
- Later reads in the step see the new rows.
- The store is two fixed regions of V·64 cells, value and time; time 0 means empty.
- Nothing slot-specific enters the form. Rules, masks and tables are operands, and lookups are the exact memory's equality scan.

| gate | passes if |
|---|---|
| G0 | `write_at`'s own tests pass (order, last wins, refuse, bounds before change, no rows, admission, identity), with larql-program's other tests unchanged |
| G1 | every position: the same choice as native, and every log-probability within 1e-12 of it |
| G2 | imported twice: the same container and the same output bytes |
| G3 | each control fails G1: (a) `write_at` with `refuse` in place of `last` (the span's same-class values collide, so the step is refused or differs); (b) no reverse links; (c) no second hop (rho 0); (d) the condition ignored (always the condition-free row) |

Reported: the slot stage's effect over stage F's native values; time; whether native's graph read path agrees.
**Qualification covers the final distribution only.** The native trace records only the composed scores, so the slot memory's contents are not compared value by value.
Not covered: spelling (3d) and the numeric read.

**Predictions:** G0 and G1 pass. If G1 fails, the likely places are the rules' edge cases (the label lookahead, pronouns before any subject) and the summation order of the class totals.
**Bounds:** 2 threads, 6 GB, 30 minutes for each job. The window ends 09:50. If G1 has not run by 09:35, stop and record the state.

## Amendment 1 (08:26, before any stage G result)
The owner extended the window to 10:15; Delivery relayed it at about 08:18. The stop time moves from 09:35 to 10:00. Gates, controls and bounds per job are unchanged.
