# Graph-native convergence: the working graph as the computational substrate

## What this changes
- **Derivations consume the graph.** `quantity::derive_with` runs over a `DerivationState`, and `derive_on_graph`
  reads its operands from node attributes and writes each result as a node before the next level reads it.
- **The capability cycle on the graph** (`qlm_block::invoke`). Each step runs address → filter → bind (counted) →
  exact execution → a Result node carrying the capability's content id, and a later step consumes it. Writes are all
  or nothing.
- **One working graph per document.** `qlm_wgraph::SharedGraph` is shared through `compose::Document`, which holds
  the token stream, the seen set, the word stream and the graph. The slot memory is Entity nodes and `slot/<class>`
  edges in that graph.
- **The capability library in the canonical store** (`qlm_synth::import`).
- **One weighted-selection estimator** (`qlm_block::select`), shared by the slot read, the counted gate and the
  numeric stage.
- **The text layer in the engine** (`spell::TextLayer`), used by Python and the CLI.
- **The Python package by architectural concept:**
  - submodules `qlm.graph`, `capabilities`, `block`, `learn`, `observe`, `transitional`;
  - the stable names in `qlm.__all__`, with deprecation shims for one release;
  - every bound is a required argument (no hidden limits).
- **The qualification harness** (`make qualify`), and a Rust CI workflow.
- **Docs:** `docs/architecture/` (principles, status, state, addressing, transformation, readout, capabilities,
  learning, credit audit).

## Breaking API changes
- `call_operation` / `Library.call` now require the keyword arguments `result_bits`, `work_bits` and `store_bits`.
  The former defaults were 4096, 8192 and 1 << 16.
- `qlm_wgraph::normalise` returns a `Result`. A softmax temperature that is not positive and finite is now an error,
  not a panic.

## Qualification
`make qualify` on the final head: see the attached `qualify/summary.json`.
- cargo test: 576 passed. Clippy and fmt are clean.
- Python: 122 tests passed; test_api 54/54.
- Reference parity: all PASS, including native nr7-em against the frozen reference and the q-lm-arch suites.
- Checkpoints: hashes, tamper, composed round trip and the published bc/fr all pass.
- Performance against main: end-to-end within ±1.5%; peak RSS −1%.
- Determinism: identical within a process, across processes, and against main.

## Not in this PR (transitional, documented in status.md)
- The numeric read's per-question graph. It needs a decision on the graph lifecycle.
- The token and word streams as token nodes.
- Collections and events.
- Statistical features on typed nodes.
- The read-policy registry in the engine.
