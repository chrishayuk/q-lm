# QLM-VINDEX-003, stage E (DRAFT, not frozen): DEL1N's base and exact counts, composed

**Draft, 2026-12-13 ~04:55. Not frozen and not started.** It is frozen, with any changes, when the work begins. Written now because the facts it needs were read tonight.
`next.md` stage 3a: the first section of the composed delivery model.

**What is composed** (`qlm/crates/qlm-block/src/compose/`, read at `848a8d1`):
- the base: `del1-nr7-em`'s story session (`cb96be91…`), already matched by 001 (G1 to G7, within 1e-14);
- the exact stage, `exact_log_linear`: `log q = k_base · log p_base + w · log max(p_exact, floor) - logsumexp(...)`, from `mix::log_linear`;
  DEL1N's values, as delivery writes them (`del3/enginepy/python/research/arch_candidate.py`): `k_base = 1 - w`, `w = 0.3`, `floor = 1e-30`, prefix `[END]`;
- `p_exact` is the order-5 exact memory's `dist` of the last 4 tokens of prefix plus document. That memory alone is 002's X3, bit-identical.
- `logsumexp`: the maximum, then `max + ln(sum(exp(z - max)))`, summed in order. The form's `reduce` sums in order from +0.0. The engine's starts from -0.0. They
  differ only for an empty or all-zero sum, which a term of exp(0) = 1 excludes.

**Authority:** native `ComposedSession.next_log_probs` with a composition holding only the exact stage and no open vocabulary. Spelling is optional in
`ComposeConfig`, checked in `compose/mod.rs`. So it is the native composition itself, cut at 3a, not a re-implementation.

**What has to be built first.**
1. The exporter writes the base and the exact memory as one program: two operand sets, one step entry, the mix as a definition. Today it writes either one alone.
2. The native trace of a one-stage composition, on 001's story inputs.

**Proposed gates.** As X1 to X4 of 002: every position, choices identical and log-probabilities within 1e-12 (class empirical, as the base); counterfactuals; the
bytes of a fresh import; controls (weight 0.3 written as 0.7; the floor dropped; the prefix dropped; k_base = 1).
**Cost:** small. The base runs 968 positions in about 2.5 s; the exact memory 401 in 75 s interpreted, 4.7 s with the kernel.

**Not the delivered model.** Stages 3b (mask), 3c (slots), 3d (spelling) and the numeric read follow. A result here is "DEL1N cut at 3a", and is never called DEL1N.
