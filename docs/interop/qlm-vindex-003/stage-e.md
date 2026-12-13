# QLM-VINDEX-003, stage E: DEL1N's base and exact counts, composed (DEL1N cut at 3a)

**Frozen 2026-12-13, 04:49, before anything here is implemented or run.** It was a draft 5 minutes earlier; the changes on freezing are in the last section.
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

## Frozen

**Authority, exactly:** native qlm at `e955b97` (the revision 001 and 002 were audited against), `Composition::new` with configuration
`{"version": 1, "end": END, "unk": UNK, "stages": [{"kind": "exact_log_linear", "k_base": "0.7", "w": "0.3", "floor": "1e-30", "prefix": [END]}], "spell": null}`,
data: the checkpoint's exact memory alone. Session on `ReadPath::Array` (the engine's parity reference), policy `Threshold`, each token pushed unscored, `next_log_probs`
recorded before each push. The base is `Model::from_checkpoint_base_only`, as in 001.
**Inputs:** `exact_inputs.json` (13 streams, 401 positions), as for 002's X3.
**The program:** 001's candidate program and 002's exact-memory program, merged by a script with every name of the exact side prefixed, the exact memory's first
history slot starting at END (the prefix), and the mix as one definition, in the engine's order.

| gate | passes if |
|---|---|
| E1 | every position: the choice identical, every log-probability within 1e-12 (class empirical, as the base) |
| E2 | imported twice: the same container and the same output bytes |
| E3 | each control fails E1: weights exchanged (k_base 0.3, w 0.7); the prefix dropped; k_base = 1 |

Reported: the largest difference; time; whether the graph read path gives the same native values as the array path.

**Predictions.** E1 to E3 pass, with no new operation. The floor (1e-30) is predicted to change nothing here, because the exact memory's distribution is already floored above it.
That is why dropping it is not a control.

**Bounds.** Each job: 2 threads, 4 GB, 30 minutes. If this is not at its gates by 05:45, it stops and is recorded as unfinished, not hurried.
