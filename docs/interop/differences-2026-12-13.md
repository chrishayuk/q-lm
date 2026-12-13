# Architectural differences that prevent lossless representation (VINDEX, 13 Dec PM, for the stocktake)

**Scope:** QLM (native engine) against the experimental declared program form (larql `research/vindex-003`).

**Evidence so far:**
- DEL1N, DEL3-A4 and (once A5 reports) DEL3-A5 reproduce native's next-token distribution within 1e-12 through 3a, 3b and 3c (partial).
- Trained GPT-2 and SmolLM2 are bit-identical.

Below, each difference is something that is lost, refused or unverifiable today, with its status. Ordered by how much it blocks the single native block (QLM-BLOCK-NATIVE-001).

| # | difference | effect today | status / owner |
|---|---|---|---|
| 1 | **The native cycle iterates; the declared form is acyclic.** address → read → transform → write → re-address with a bounded, data-dependent number of iterations has no representation except unrolling to a fixed bound | a graph-native block with variable iteration cannot be ported; unrolled loops also lose the native domain (abs_diff unrolled: 17 extra refusals) | open; a bounded-iteration construct would be a form change (owner decision). `invoke` covers acquired programs without unrolling |
| 2 | **Sparse typed graph state against dense fixed regions.** The working graph holds nodes and edges under node and edge budgets; the declared side holds a dense key × class grid (545,664 cells for slots) | refusal on graph budgets (`max_nodes`, `max_edges`) cannot be expressed; only the step work budget exists. Cost and refusal points differ even where values agree | open. Shared conformance cases for slot commits are agreed with the engine (node and edge counts stay engine facts) |
| 3 | **Failure semantics differ.** Native `SlotMemory::commit` is not atomic on refusal (main 15facb9); the declared step is | parity covers successful commits only; refused commits cannot be parity cases | fix qualified, draft PR #116 (d2f8433, 830 tests, 0 failed), **not merged**; the shared case file is still owed by the engine. Until #116 is on main, refused commits stay out of parity cases (N1) |
| 4 | **Native intermediate state is not observable.** `composed_reference` records only the final log-probabilities | qualification covers the final distribution, not slot contents, clocks or stage outputs; a wrong state with a right output would pass | open; a canonical state dump is being agreed for slots; more stages need the same (engine) |
| 5 | **Integers: unbounded natively, i64 here** | acquired results beyond i64 are `unrepresentable` (code 5), and stage D lost 54 + 17 pairs | by owner decision, an adapter outcome for now; arbitrary-precision values are a later form change |
| 6 | **Runtime-length sequences.** `concat` refuses run-decided extents; spans need clipped-take and scratch-region workarounds | representable but indirect; error-prone to write by hand | acceptable; a generic variable-length concat would be a small form addition (not proposed yet) |
| 7 | **Vocabulary facts as constants.** The label, question and END token ids are written into definitions | a model with another vocabulary has different definition ids for the same computation | open question to the owner: operands, like the fitted parameters (stage H moved those) |
| 8 | **The model graph changing at run time (continual acquisition).** Declared operands are immutable; QLM's direction includes acquiring into the model graph | not representable; a container is one frozen model | out of scope for portability; a new container per acquisition, with identity, is the likely answer |
| 9 | **Stages not yet ported:** spelling (open vocabulary) and numeric read (it depends on a native policy) | the full DEL composition is not portable | next frozen stages (3d, 3e) |
| 10 | **No executor behind `invoke` yet.** It is built and tested against recorded receipts only | mixed neural/non-neural execution not shown natively | waits for the checked executor: draft PR #111 in the R25/R23 stack #110-#114 (N5) |

**Not differences** (checked; they port losslessly):
- log-linear mixing, mask evidence and keyed latest-write-wins state (`write_at`);
- learned retrieval weighting, two-hop reads and the condition fallback;
- fitted parameters as operands;
- transformer attention, rotary and grouped attention;
- the bit order of reductions where the native order is stated.

## Dense log-valued rows (engine notice, 13 Dec evening; engine/copy-read, not merged)

- **Engine:** qlm-wgraph `declare_dense_log(name, width)`, for R28's copy read, which stores the full next-word distribution as a row. Entries may be −∞; NaN and +∞ are refused. It can be stored and read but not summed (`read_dense` refuses it), and bilinear addressing refuses non-finite scores. A type is either log-valued or ordinary; `declare_dense` is unchanged.
- **Declared side:** f64 tensors and regions already hold −∞ (group max over an empty group, `select` keep=finite). Values are representable.
- **Gap:** there is no log-valued kind. A declared sum over such a row gives −∞ instead of a refusal. That is semantic, not numerical, and belongs to the typed-working-graph row (N2). Nothing is added now.
- **Suggested shared case** (not blocking): a stored −∞ row read back bit for bit, plus the refused sum.
