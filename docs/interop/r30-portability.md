# R30 evidence read: portability check (source reading, 13 Dec evening)

**Target:** qlm main 47532c2, commit 37db8bd: `qlm-block/src/evidence_read/` and `state_read.rs`, as the operator of a distribution step on the cycle.

**Method:** reading the source against the declared form (larql research/vindex-003, a8afc29de). Nothing was built or run.

**Scope:** this is a representation assessment, not execution parity. Execution parity needs a ported program run against the native read; that waits for a frozen target from Delivery (DEL3-B2).

## Mechanism by mechanism

| R30 mechanism | Declared form | Representable? |
|---|---|---|
| History: pushed words read from the Token nodes each call; sentence index = END tokens before; per-word use count | Append region of words. Sentence index as a running count of END; use count kept in a count region updated with `write_at`, or recomputed by grouping | **Yes**, existing ops |
| Origin of each Token (provenance mode) | **No place for it.** An entry takes one integer input. A token's origin would have to come in a second input or be encoded into the token id (word + V·mode) | **Incompatibility 1** |
| Unaccepted origin is refused, never defaulted | `take` over a mode-to-row index, with unaccepted modes mapped out of range, refuses with OutsideDomain. Faithful as a refusal, but the cause names differ | Yes, with a different cause name |
| Sentence-distance buckets (`edges`), trust rows per mode × bucket | `bucket` and `take`; trust tables as operands | Yes |
| Recency: once per distinct word at its latest use inside the window | group(Max) over position, keyed by word, inside the window; `select` keep=finite | Yes |
| Match / two-word match / context term | Shifted comparisons (sub, bucket), contract | Yes |
| Topic: decayed sums with fade^i, normalised by max(Σk, 1) | range, pow, contract, max | Yes |
| State read: rows of the position node, `(v − mean)·M`, scale; optional rounding to single precision | The rows are the earlier stages' outputs (already ported for 3a–3c); `cast` to f32 and back is round-to-nearest; contract | Yes |
| Mix: floor, ×(1+scale), + evidence, cleared words, normalise | max, mul, add, `write_at` or a mask for cleared words; normaliser below | Yes, see the reductions row |
| **Reduction order:** numpy pairwise sums (`pairwise_sum`); the normaliser as a running log-add from the first entry; matrix products as ordered sums | The declared form declares one numerics order (ascending). It has no pairwise reduction and no running log-add fold | **Incompatibility 2:** parity within tolerance (as for DEL1N, 4e-14), not bit for bit, unless the form gains declared reduction orders |
| Content id: SHA-256 over `qlm-block/evidence-read/1` and every parameter by IEEE bits | Definition id (the computation) plus operand ids (the parameters): the same split | Yes, and consistent with "parameters as operands" |
| Work and physical cost: charged at a declared bound; nodes read and values held counted | The machine charges work per op as it runs | **Incompatibility 3:** the budget semantics differ. Already the N1 "graph resource budgets" row; not new |

## Findings

1. **Provenance per token is the one structural gap.** QLM carries origin as a node attribute and weights evidence by it. The declared form's entries take one integer. Encoding origin into the token id would work numerically but would fuse two typed quantities into one, which is the kind of conformance to VINDEX3 the owner ruled out. The faithful fix is typed multi-field entry inputs, or a provenance stream, in the declared form. This belongs under the N2 typed-working-graph row. It has not been built (no speculative ops).
2. **Reduction order** decides whether parity can be bit-exact. The read deliberately follows numpy's order, but the declared form can say only "ascending". This matters for any future bit-exact claim, not for tolerance parity.
3. Everything else maps onto existing operations, with parameters as operands. No new op is needed for the arithmetic.

**Ladder:** representation parity is likely, with one structural gap (provenance input). Execution parity is not attempted. Semantic parity is open on budgets (known) and on refusal cause names.
