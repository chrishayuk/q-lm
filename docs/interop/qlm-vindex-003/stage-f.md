# QLM-VINDEX-003, stage F: DEL1N cut at its mask evidence (3b)

**Frozen 2026-12-13, 04:54, before anything here is implemented or run.** Stage E's program with the next stage of DEL1N added.

**The stage** (`qlm-block/src/mix.rs` `MaskTerm::apply` and `compose/evidence.rs`, at `e955b97`): until the end token has been pushed, the distribution is unchanged.
After it, `l + g_unseen` where the mask holds and the token has not been pushed, `l + g_seen` where it holds and has, `l` elsewhere; then `out - logsumexp(out)`.
"Pushed" counts every token of the document, the end token included. Settings are the checkpoint's own: `mixture.mask_terms[0]` (`after_end` 8525, `g_seen`
0.11915560374863188, `g_unseen` -1.7703531018843903) and the array `mixture_mask_0` (8,526 values, u1), written as i64 and cast to f64 in the program.

**Authority:** native `ComposedSession`, as in stage E, with stages `[exact_log_linear, mask_evidence]` (`after_segments` 1), array read path.
**Inputs:** `exact_inputs.json`.

**How the branch is written:** `active * renormalised + (1 - active) * unchanged`, with `active` the pushed-flag of the end token. With `active` 0 or 1 and finite values this is
exactly one of the two. The terms are `m (1 - s) g_unseen + m s g_seen`, which for `m`, `s` in {0, 1} is exactly the native case analysis.

| gate | passes if |
|---|---|
| F1 | every position: the choice identical, every log-probability within 1e-12 |
| F2 | imported twice: the same container and output bytes |
| F3 | each control fails F1: `g_seen` and `g_unseen` exchanged; active from the start; "pushed" ignored (every token treated as unseen) |

**Predictions.** F1 to F3 pass with no new operation. One-hot of the pushed token uses `group`.

**Bounds** as stage E. Not finished by 05:45: recorded as unfinished.
