# Morning handover: overnight graph-native convergence (night of 2026-12-08)

The engine work is on `engine/graph-native` (worktree `~/chris-source/qlm-gn`). It is local only and has not been
pushed, because `chrishayuk/qlm` is public (see Decisions needed). A verified bundle is at
`safekeep/2026-12-08/engine/graph-native.bundle`. The branch is 43 commits ahead of `main` (head 33e913f, which includes the qualification
harness) and about 10.7k lines over 122 files.

## 1. Architecture status

**Done.** The working graph is now the computational substrate for quantities, results, capabilities and slots,
not just a record of them:
- **Derivations consume graph state.** `quantity::derive_with` runs over a `DerivationState`. `GraphDerivation`
  reads every operand from a node's `value` attribute and writes each result as a node before the next level reads
  it. A test changes a quantity on the graph (3 → 30) and checks that every later level consumes 30 and never 3.
- **Capabilities are addressed, bound, executed and written on the graph** (`qlm_block::invoke`).
  - Each step takes address log-scores from any scorer (CountedKeys, the static ones, later others).
  - Candidates are filtered by arity, domain and definedness.
  - Operands are bound with a counted `BindTable`.
  - Execution is exact through `qlm_program`.
  - Each result is written as a Result node with provenance Acquired and the capability's content id. A later step
    consumes it.
  - Writes are all or nothing: a refused step leaves the graph unchanged.
- **One working graph per document.** `qlm_wgraph::SharedGraph` holds the graph. The composed session's `Document`
  holds the token stream, the seen set, the word stream and the graph. The slot memory is Entity nodes and
  `slot/<class>` edges in that same graph (tested at the composition level).
- **The capability library is in the canonical store.** `qlm_synth::import` imports the MID-CURRICULUM-001 export: 42
  capabilities, identity is the content id, and provenance is kept.
- **One weighted-selection estimator.** `qlm_block::select::{rate, backoff}` is shared by the slot read, the counted
  gate and the numeric stage, and is bit-identical to before.
- **The text layer is in the engine.** `spell::TextLayer` implements sentences/1. Python and the CLI both use it:
  188,401 comparisons, 0 mismatches.
- **Python API.** The engine is the source of truth.
  - The package is split into concept submodules: `qlm.graph`, `capabilities`, `block`, `learn`, `observe`,
    `transitional`.
  - The stable names are `qlm.__all__`; the moved names give a deprecation warning.
  - `Session.generate` is the engine's greedy loop.
  - The bindings have no hidden limits: every bound is a required argument.
- **Docs.** `docs/architecture/*` (11 files) match the code: current, transitional and target are kept apart, with a
  status table.

## 2. Migrations

| state | before | now |
|---|---|---|
| quantities, derivations, results | in-memory records | Quantity and Result nodes; derivations read and write the graph |
| capability execution | Python bridge (`call_operation`) | `invoke_step` on the graph; the bridge is kept for the research layer |
| slots | private BTreeMap per session | Entity nodes and edges in the document graph |
| entities | — | Entity nodes (slots) |
| token and document state | each stage held its own history | `compose::Document`, shared |
| collection state | research layer | **not migrated** (target) |
| numeric read | in-memory derivations | derives on a graph, but a **per-question graph** that only the trace keeps (see Blockers) |

## 3. Remaining transitional mechanisms

- The numeric read's per-question graph (needs a graph lifecycle; see Blockers).
- The Document's token and word streams are vectors beside the graph, not token nodes.
- The slot session keeps its `recent` and `span` buffers.
- Typed nodes carry no statistical features, so lift addressing cannot reach results.
- Private per-mechanism state:
  - span copy;
  - spell memory;
  - the exact-context counts;
  - the gates (seven mechanisms; only the estimator is shared);
  - the value-read session caches;
  - collection state.
- The read-policy registry is still in Python.
- The splice library (`qlm-synth::library`) is a search mechanism and is marked transitional.
- `python/qlm/transitional.py` lists every Python-facing one.

## 4. Duplicates removed

- The CLI's own word-to-id and `<unk>` mapping. It now uses `TextLayer`.
- The Python-side greedy loop. `Session.generate` now calls the engine's `greedy`.
- Python's file hashing. The section writer now uses the engine's `file_sha256`.
- Three copies of the counted-rate and backoff arithmetic, now `select`.
- The exact and evidence stages' private token histories, now the `Document`.
- The slot memory's private map, now the graph.
- The private seen-set of `MaskEvidence`.

## 5. Test results

All of these are on the final head after the review fixes; see §11 for the qualification run.

| suite | result |
|---|---|
| cargo test --workspace | 576 passed, 0 failed (4 ignored) |
| cargo clippy -D warnings, cargo fmt --check | clean |
| Python unit tests (layout, graph state, invoke) | 122 passed |
| test_api (local and published bc/fr from cache) | 54 ok, 0 failed |
| test_parity, test_hmm_parity, test_block_parity, test_native_state, test_story | PASS |
| q-lm-arch parity (exact memory, slot state 1e-12, span copy, spell, compose, compute, compose_nr7, sections) | PASS |
| **nr7-em native parity** (test_compose_checkpoint) | **PASS, 0 failures** |
| checkpoints | hashes, tamper, composed round trip and published bc/fr all PASS; composed checkpoints refused by the base loader |
| determinism | story, composed and score are identical within a process, across 3 processes, and against `main` |

**cr1-em.** A clean-tree rerun reproduced the recorded numbers: SVAMP 0.170, GSM8K flexible 1.29%, TinyStories 19.677.

## 6. Performance and memory (final run at 33e913f; head over `main`, medians of 3 rounds, 1-minute load ≈ 5)

| measure | head/base |
|---|---|
| story greedy tokens/s | 1.002 |
| composed greedy tokens/s | 0.997 |
| score tokens/s | 0.982 |
| load, composed load | 1.00 |
| peak RSS | 1.013 |
| criterion geometric mean | 0.999 over 31 benchmarks |

**The `count_lift` flags (+8 to +11%) are a code-layout artifact. I investigated:**
- **Bisect.** The slowdown appears at 1989b8f, whose only wgraph change is the unused `SharedGraph` alias and the
  `shared_graph` function. The bisect points measured 534 ms vs 627 ms.
- **Node layout ruled out.** Two attempts did not help: boxing the typed payload, and moving it to a side map with
  `Node` byte-identical to `main`. Both were reverted.
- **Codegen units.** With `codegen-units = 1`, head equals `main` within 1% on every `count_lift` benchmark, and
  **both are 25–30% faster** than with the default:

  | build | (p1,p1b) sequential |
  |---|---|
  | main, one codegen unit | 383 ms |
  | head, one codegen unit | 387 ms |
  | main, default | 528 ms |

- **Recommendation:** set `codegen-units = 1` (and consider `lto = "thin"`) in `[profile.release]`. It is a
  workspace-wide build setting, so I left it for your decision. It costs compile time; float semantics are unchanged.

## 7. NN and backprop audit

- `docs/architecture/credit-audit.md` classifies every cross-component derivative:
  - A: a component's own objective;
  - B: credit through one frozen component (transitional);
  - C: credit through two or more components (not allowed).
- **Finding (verified).** The dv3 story read was fitted with credit passed through INT's bilinear form and the readout
  (`q-lm-arch v6/bnd005.py:114`). Its run record has groups Q, K, U, beta, M and `int: true`.
  - That is class C, and it is inherited by every reference from dv3 to cr1-em: dv3-ro100k-engine, kn5qa,
    st-mix4em, ov-st-mix4em, nr3, nr6, nr7-em, cr1-em.
  - The public bc and fr checkpoints are A/B only.
  - **Remedy (not run):** refit dv3 with `--no-int`, then INT, then the readout, and requalify the lineage.
- **In the engine:** `fit/interact` now says at the code that its input credit (`state`) is for parity tests only and
  that no fit may consume it. No engine fit consumes it.
- No neural layers were introduced. The review found no new cross-component credit and no gold answers used at
  inference.

## 8. G3

**FAIL**, frozen before scoring, on 356 fresh development items (sha `86c9c819…`):

| arm | all |
|---|---|
| graph | 0.289 [0.244, 0.334] |
| chain | 0.286 |
| writes disabled | 0.289 |
| lexical | 0.278 [0.233, 0.326] |
| static | 0.247 |
| shuffled | 0.104 |

- Compositions: 0/90 exact chains.
- Writes disabled score the same as writes enabled, so the written results are not yet used.
- It reproduced identically on the final head after the review fixes.
- H1 in this form stops here. The next hypothesis is step-local (span) addressing.
- Disclosed: the item author had seen `program.clamp`'s .nl templates (9 items).
- Write-up: `docs/results/g3-2026-12-08.md`.

## 9. Independent review: 13 findings and what happened to each

| # | finding | outcome |
|---|---|---|
| 1 | typed nodes shortened the lift window | **fixed**; the test fails on the old code |
| 2 | invoke_step wrote partially before failing; -inf gave NaN | **fixed**; all-or-nothing writes, -inf masks |
| 3 | import parity counted identical failures | **fixed**; 1,279 values; logic capabilities now exercised (Booleans are 0/1) |
| 4 | numeric read on a private per-question graph | **documented as transitional**; blocker below |
| 5 | hidden limits in the Python bindings | **fixed**; required keyword bounds; research callers updated |
| 6 | docs overclaimed | **fixed** (state, status, readout, capabilities, transitional.py) |
| 7 | two slot stages would share one memory | already refused ("at most one stage of each kind"); test added |
| 8 | open_checkpoint failed on some spell sections | **fixed**; the text layer is built only in open_model |
| 9 | set_edge was not atomic | **fixed** and tested |
| 10 | misnamed errors | **fixed**; `StateError::Malformed` |
| 11 | Session ids could fall out of sync on a refused greedy | **fixed**; resynced from the engine's document |
| 12 | MaskEvidence does O(V) work per step | not changed; measured composed perf is −0.5% |
| 13 | Softmax panicked on a bad temperature | **fixed**; named error |

## 10. Repository and PR status

- **Removed (merged work only):**
  - 16 worktrees and 16 branches, all contained in `origin/main` or in graph-native (`engine/qualify` is now merged into
  graph-native too);
  - `main` fast-forwarded;
  - about 37 GB of build output freed.
- **Kept:**
  - `qlm-bench` (PR #56 draft, 3 unpushed commits);
  - `qlm-qual` (`engine/qualify`, local);
  - `qlm-nr7` (its `target-ckpt/nr7-em` is the reference checkpoint);
  - `qlm-basesec` and `qlm-sections` (their ignored exports);
  - `qlm-ctxkeys` (1 unique commit: the context-key read);
  - `qlm-integ` and `qlm-stocktake` (patch-equivalent; they need `-D`);
  - `docs/python-api`.
- **Inventory:** `docs/stocktake/10-cleanup-inventory-2026-12-08.md` in this repo. I moved it out of the engine branch
  because it lists local paths and private branches.
- **q-lm-arch:**
  - `arch/2026-12-07-binding` has 8+ commits not on the private remote;
  - the ARCH-K results are uncommitted and were left untouched.
- **training-corpus:** 1 commit to push.
- **No PR opened for graph-native** (see Decisions).

## 11. Qualification harness (`engine/qualify`)

`make qualify` runs every check above and writes `qualify/summary.json`.
- Run 5 on graph-native at 298929e (merged as 20ad993): **52 pass, 0 fail, QUALIFIED**.
- **Final run on the final head 33e913f: 52 pass, 0 fail, QUALIFIED.** The evidence is in
  `docs/results/qualify-summary-33e913f.json`.
- The run-1 failures were not engine bugs:
  - the sandbox denied reads of the safekeep checkpoint; the harness now copies it and verifies the hashes;
  - scikit-learn was missing from the venv; there is now an environment check;
  - `composed-refused` was measured before PR #67 was merged in;
  - two harness bugs in the bench command.
- **Running it.** `make qualify` takes about 21 minutes. It is bounded by `QUALIFY_TIMEOUT`, runs offline, and its
  output is `qualify/summary.json`.
- The branch adds a Rust CI workflow (fmt, clippy, tests on macos-15).

## 12. Blockers

1. **Graph lifecycle.** Moving the numeric read's derivations into the document graph needs question-scoped regions
   or node retirement. Without either, each re-read adds thousands of nodes, and document budgets would have to cover
   max_tokens × derivation bound. This is an architecture decision.
2. **Publishing.** graph-native, the qualify branch and the cleanup pushes all wait for your word.
3. **Class-C lineage.** Every candidate from dv3 onward inherits class-C credit. Refitting needs a run window.

## 13. Recommended next priorities

1. Review and push graph-native, open the PR (the description is ready), merge on green CI. Then merge
   `engine/qualify` (harness and CI).
2. Decide the graph lifecycle (scopes or retirement), then move the numeric read and token nodes into the document
   graph.
3. Give typed nodes statistical features, so results are addressable by the scorers. G3 shows that written results
   are not used yet (writes disabled = writes enabled).
4. Step-local (span) addressing as the next G3 hypothesis, on a fresh development set.
5. The dv3 `--no-int` refit, to clear class C from the lineage.
6. Migrate collections and events; move the read-policy registry into the engine.

## Decisions needed from you

- **Push `engine/graph-native` to the public `chrishayuk/qlm` and open the PR.** It includes
  `crates/qlm-synth/tests/fixtures/curriculum001-library.json`, the exported MID-CURRICULUM-001 library: 42
  capabilities, programs only, with no corpus text. Confirm it may be public. `docs/stocktake/06-repository-cleanup.md`
  (already on the branch since a3b5a9d) names `midcorpus-vault` in a "do not touch" line.
- Whether to remove the class C worktrees listed in the inventory.
