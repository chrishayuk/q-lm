# Engine requirements from the research tracks

The single list of engine changes the research tracks need. The convergence owner implements them in the engine
(`chrishayuk/qlm`); the research tracks add requirements here instead of building competing mechanisms.

## State of every requirement, 12 December 2026
Engine `main` is 9b21fdd (PRs #97 to #101 and #103, merged 12 December after full qualification; #102 stays open and held). One state each, in the order work passes through them:
- **merged**: on `main`. Those up to 13 were in the tree of PR #93 (38 of 38 checks, one timing waived); 14 and 16 in the tree qualified on 12 December (39 of 39 correctness, 17 of 17 timing and determinism).
- **implemented**: built and tested in an open pull request; not on `main`. Qualification is recorded per commit in `qlm-archive/experiments/engine-readiness-2026-12-12/`.
- **outstanding**: agreed or asked for, not built. **Parked**: deliberately not being built.
- **transitional** is marked beside a state when the mechanism works but must move to a common contract.

| # | requirement | state | where | still missing |
|---|---|---|---|---|
| 1 | line-level prompt encoding (END inside dialogue) | parked | – | delivery measured DEL1 0.024 bits a word worse without the marks; no one needs it today |
| 2 | engine and numpy story read differ | merged | `with_story_params(opening=)` | – |
| 3 | acquisition and library merge in-process | merged | #71 | – |
| 4 | execution-mode accounting in Python | merged | #72 | – |
| 5 | row t predicts token t | not a build item | – | a rule for any later port |
| 6 | dense node features | merged | #73 | learning the maps was never in scope |
| 7 | `Graph.add` returns the node | merged | #76 | – |
| 8 | research loads the engine from `main` | done (research side) | `v6/qexp.py` | – |
| 9 | per-step execution records | merged | #79 | the inner steps of nested calls |
| 10 | tracing programs that read memory | merged | #85 | – |
| 11a, 11b | operand reuse; constant operands | merged | #86 | – |
| 11c | bounded cycle driver | merged; **transitional** around it | #88 | the composed session's stages do not run on it |
| 12 | promote a cycle template to a capability | merged | #89 | formal verification (functional test only) |
| 13 | readout input per position | merged | #91 | it also computes the logits, which a caller may not need |
| 14 | admission of sentences by origin | merged | #98 | a policy, not the weight first asked for; composed stages take no policy; the policy is not recorded with a run (18); a policy for a reader the model does not have is accepted without warning |
| 15 | acquisition over exact rationals | outstanding | – | acquisition evaluates integers without exact division; mid-training backlog |
| 16 | per-read introspection, streamed features | merged, in research use | #97 | `inspect()` is inconsistent on a model without attention |
| 17 | numeric read scoring in Rust, from checkpoint data | outstanding | policy is Python, registered by name (**transitional**) | a checkpoint cannot load and answer without research files; delivery gate. Word lists, token pattern and templates must be checkpoint data; mid-training may add features of the tokens beside each number |
| 18 | a run names its admission policy | outstanding, next (milestone 2) | on #98 | delivery gate |
| 19 | collection state on the working graph | outstanding, decided 12 December, deferred until after the self-contained checkpoint and the first stage on the common cycle | `collection-state-design.md` in the folder above | supplied role rules only as marked checkpoint data for transitional parity, never in the clean model; exact incremental sum under a budget, qualified against replay; general insert and remove effects, whose contract the owner reviews before any code; no permanent collection-specific inference |
| 20 | cancel or time-limit a long session | outstanding | search and the cycle have it | sessions, scoring, extraction |
| 21 | a derived model has its own identity | outstanding, rules agreed with delivery (12 December) | – | `BlockModel.with_*` reports its parent's id. Agreed: own id = sha256 of the canonical form of the parent's id and the change (exact numbers, array bytes with dtype and shape); a change that changes nothing keeps the parent's id; a written checkpoint records the in-memory id and the parent's |
| 22 | composed stages on the common cycle and contracts | outstanding | fixed stage order, private stage state (**transitional**) | one stage at a time, with parity. Mid-training's composer needs a later step to see how much text an earlier result accounts for: weighted edges can store it, nothing reads it. Also expected from mid-training, for the owner's review: ALU operations as supplied steps of the cycle; an undefined result kept as a marked Result with its reason; decline as a scored choice, also before the first step; the span a step covers, as state the next step reads; one normalisation over every available step, stop and decline (the cycle normalises within a kind of step) |
| 23 | report why a capability gave no derivation: domain refusals and execution failures counted apart from work-limit stops | outstanding, built with 25 | only work-limit stops are counted (`refused`) | domain refusal, exhausted resources, undefined operation and failed execution told apart |
| 24 | write a copy of a checkpoint with some sections replaced, every other array unchanged by hash, the parent's id recorded | outstanding, part of 17 | – | `write_sections` only adds; needed by the self-contained checkpoint and by mid-training, which wrote a manifest directly on 12 December |
| 25 | every acquired program carries the domain it was validated on, checked at every call, nested calls included (mid-training, relaying the user, 12 December) | outstanding, mandatory (owner, 12 December): no acquired program goes into a delivered model before it; the owner reviews a joint contract with mid-training and VINDEX before any code | partly there: the numeric read, `invoke` and the cycle check a declared domain on their own call (`qlm_block::Domain`: non-negative integers, or any), stated by the caller. `Library.call`, `ModeExecutor` and nested calls check none. `modes::Bound` (per-argument bounds) serves proofs only; a promotion's `domain` is free text | one checked domain form in `qlm-program` (bounds per input, relations between inputs), kept beside the content id; the check in `exec` for top-level and nested calls; a refusal with its reason, counted (with 23); search under the same rule |

**Order (owner, 12 December).** Milestone 2, the self-contained checkpoint: 17, 18, 21, 24 and native deterministic sampling. Milestone 3, trustworthy acquired computation: 25 with 23, acquired-only execution with no fallback, domain semantics and conformance fixtures shared with VINDEX. Milestone 4, one computational cycle: 22, 19, insert and remove, acquired role binding. 20 continues through all of them.

17 to 22 were added on 12 December by the engine session. 17 and 18 come from delivery's gates, 19 from the counting layer, 20 to 22 from the engine's own review.
Not a requirement yet: a wider readout or a new output table (MR-007). Nothing is built until that research is qualified and reviewed.

## The requests as filed
Status cells below are as written at the time; the table above is current.

| # | date | from | requirement | status |
|---|---|---|---|---|
| 1 | 2026-12-08 | pre-training (ARCH, qlm-d8) | Prompt encoding inserts END inside a single dialogue line (`" can i play ? " she asked .` gets END after the closing quote); training lines never contain it. Encoding must be line-level: one line is one sequence. Affects generation and benchmark prompts wherever a line is encoded (`v6/engine_candidate.py` words/encode; check the engine `TextLayer` path too). | open |
| 2 | 2026-12-08 | pre-training (ARCH, qlm-d8) | Engine vs numpy GenModel story read differ by up to ~0.08 nats per sentence with context (exact with empty context). A parity defect until explained. | resolved 2026-12-08: not the story read (base logits agree to 2.8e-14 with context). The residual was the checkpoint's sentence-opening operator, which the nostory spec could not switch off. Engine: `with_story_params(opening=)` (0 removes it; engine/integ). Research: `test_pre01.py` per-token parity at 1e-9 (6493915) |
| 3 | 2026-12-08 | mid-training (convergence) | Acquisition and library merge in-process through `qlm.capabilities` (no subprocess to the `qlm-synth` binary). | in progress (engine/acq) |
| 4 | 2026-12-08 | mid-training (convergence) | Execution-mode accounting through `qlm-python`, one vocabulary with graph provenance. | in progress (engine/modes) |
| 5 | 2026-12-08 | pre-training (ARCH, qlm-d8) | A frame's row t predicts token t (its current word is token t-1). `hist.Hist` src (ARCH-K contextual keys/values) and `GenModel.push`'s `Xs[keep]` use the state before each source word. Any engine port of contextual keys/values must take the row whose current word is w_j (ARCH-D uses row j+1). | noted (research-side; constrains a future port) |
| 6 | 2026-12-08 | pre-training (ARCH, qlm-d8) | A dense per-node feature vector (f64, fixed width per graph) on token nodes, written by a block pass; an `Address` that scores nodes by q·Kx over those vectors and a read that returns node vectors (not lexical rows). Evidence: ARCH-D (`docs/results/archd-2026-12-08.md`): reading block-1 output states with static addressing carries the whole second-read effect (ARCH-S causality 0.33→0.86 against a shuffled-state control's 0.00). Open for the user: the vector is the block-1 output written per token as the document is pushed. Sequenced after #70. A numpy spike with exact arithmetic and a parity fixture comes from pre-training. | approved in principle by the user 2026-12-08 as GENERAL dense node features (width per type, not tied to a block) with storage, addressing, reading, transformation and learning kept separate; the fitted ARCH-D checkpoint is not promoted. Implemented by qlm-f0 (engine #73; parity with `v6/archd_fixture_synth.py` ~1e-15) |
| 7 | 2026-12-08 | pre-training (GRAPH-PRE, qlm-d8) | Python: `Graph.add(tok)` returns the token node's id, plus a `current()` getter, so dense features can be written on real token nodes from Python (Rust already allows it). Until then GRAPH-PRE-01 uses entity nodes with op "token-state". | resolved 2026-12-08 (engine #76); GRAPH-PRE-01 writes on token nodes |
| 8 | 2026-12-08 | pre-training (GRAPH-PRE, qlm-d8), filed at qlm-f0's request | The research layer loads the `qlm` package from engine main instead of `target/pyrepr/qlm.so` (a 3 Dec build), so one process holds one engine at one revision. A parity check of gen003's native kernels against the package (gen003 logs its parity line at startup). Engine side checked by qlm-f0: all 21 native symbols used by `v6/*.py` exist in main (`qlm.learn.*`, `qlm.block.*`; old top-level names are deprecated aliases). | resolved 2026-12-08: `v6/qexp.py` loads the package from main (QLM_PKG, default `~/chris-source/qlm-py-main`, built from engine main); gen003's startup parity on it is identical to the legacy build's (attention states 2.8e-16, loss 0.0, gradient 7.4e-15 relative). The legacy build only via explicit QLM_REPR. Audit 2026-12-08, after qlm-f0 found that the legacy build ignores the `heads/1`, `values/1` and `context-value/1` sections: no recorded q-lm-arch result loaded a g3* checkpoint through it. G3 used the package at ce25636; the overnight BENCH, ctxts and COMP-001 tables used the released 0.2.2, whose g3H2xL states equal main's exactly and differ from coopFR by 0.46; gen003-native-grads and plan-bench matched the numpy model at 4.2e-15. `story_gen_night.py` no longer forces the legacy build. |
| 9 | 2026-12-08 | pre-training (GRAPH-PRE cross-domain test, qlm-d8) | **Per-step execution records from Python.** `qlm.capabilities` calls an acquired program with a trace and returns, per machine step: the instruction, the reads, the writes, and the store values after the step. These are the machine's own `StepRecord`s (`qlm_step::Machine::trace`), under caller budgets, with a bound on trace bits. The research layer builds state vectors from them; no new recorder or store. Motivation: testing GRAPH-PRE-05's closed-form transition on computational traces, with whole programs held out, on longer composed/SVAMP programs. | open (qlm-f0, bundled with the effects Python bindings; the Event-chain state versions are a second trace source) |
| 10 | 2026-12-08 | pre-training (GRAPH-PRE-05T, TRACE-WRITE, qlm-d8) | **Tracing memory-reading programs.** `trace_call` raises `NoMemory` for 9 of the 42 MID-CURRICULUM-001 capabilities: graph.successor, graph.tree_root, logic.all, logic.any, program.apply_twice, program.assign_const, program.read_var, sequence.element_at and sequence.length. So the held-out-family tests cannot cover the graph or sequence families. Needed: caller-supplied memory (a flat int list within the operation's declared window), with memory sites distinguishable from register sites in the records. | accepted; qlm-f0, #85 |
| 11a | 2026-12-08 | pre-training (TRACE-INVOKE, qlm-d8) | **Operand reuse in `invoke_step` bindings.** Bindings are permutations of distinct operand nodes, so square = multiply(x, x) and double = add(x, x) cannot be expressed. Evidence (`v6/trace_invoke.py`, `docs/results/graph-pre-2026-12-08.md`): only 6 of 33 traceable programs are explained by any single other capability. Explained means reproducing the result on every sampled run with one binding. Needed: tuples with repetition, within the caller's binding budget. | accepted; qlm-f0 |
| 11b | 2026-12-08 | pre-training (TRACE-INVOKE, qlm-d8) | **Constant operands.** No constant can be bound, so successor = add(x, 1) and predecessor = subtract(x, 1) are unreachable. Needed: caller-declared constant nodes in the working graph, which stay addressable and are named in the Result's `derived_from`. | accepted; qlm-f0 |
| 11c | 2026-12-08 | pre-training (TRACE-INVOKE, qlm-d8) | **A bounded multi-step cycle driver.** `invoke_step` is one step, so compositions such as triangular, quotient, remainder, mod_add, min2/max2 via compare, and clamp cannot be reached, and there is no goal test. Needed: one driver (the review's cycle-driver gap) that re-addresses its own Results, with a step budget and a goal test, qualified by parity, so composed stages and effects can run under it. TRACE-INVOKE reruns with compositions, Boolean-domain arguments for logic, held-out programs and families, and paired statistics. | accepted; qlm-f0 designs and sends the API first |
| 13 | 2026-12-08 | pre-training (GRAPH-PRE-05C on the engine path, qlm-d8) | **Per-token readout-input states from the story session.** `StorySession` exposes logits (next_log_probs, base_logits) but not the state the readout consumes, and `BlockModel.states` runs without story memory. 05C computes sentence states from these per-token states. Without them, generation keeps a second (numpy) implementation, which carried the GenModel2 bug (fixed b9bd270, 0.22 / 3.9 divergence). Needed: `state()` for the current position, or states per pushed token. 05C then runs entirely through the engine, with parity against the frames (states) and score_stories (logits). | built by qlm-f0 on `engine/readout-state` as `StorySession.readout_input()` (state() was taken); parity: logits bit for bit, frames < 1e-10 |
| 14 | 2026-12-09 | generation (DRIFT-LOCALISE qlm-f0; COPY-ABLATE, EXP-DRIFT qlm-d8) | **Sentence-level admission weight for story-level state.** A per-sentence weight, or an observed/expressed flag with a weight per class, set by the caller when a sentence is pushed. It scales the sentence's contribution to the story read's candidates and to the story memory's content cache; 1 = current behaviour. Why: after 4 generated sentences, drift is +1.47 bits/token against +0.41 with the prompt alone. The story read accounts for −1.03 of it and the cache −0.84, at only +0.12 / +0.17 on true context. COPY-ABLATE: the content cache drives repetition loops (P(repeat) 0.87 → 0.42 without it). The matched transformer's drift plateaus near +0.3. Needed for: ADMIT-001's discounted arm and any learned admission. **Gate: build only if ADMIT-001's simple arms (prompt-only, recent-m, components off) show headroom.** | proposed by qlm-f0 |
| 15 | 2026-12-09 | mid-training (BENCH-002 arm D, qlm-f0) | **Acquisition over exact rationals.** The ALU is exact-rational, but qlm-synth's evaluator is i64 with Add/Sub/Mul/Quot/Mod. nr7-em needs exact DIV, so its supplied operations cannot be replaced by an equivalent acquired library (BENCH-002 arm D: not equivalent). Mid-training backlog. Never substitute Quot for exact division; never present supplied ALU wrappers as acquired. | the user's request, relayed by qlm-f0 |
| 16 | 2026-12-10 | pre-training (MR-001/MR-002, qlm-84); filing approved by the user 2026-12-10 | **Per-head read introspection (generic).** For a session position, return per head (primary, its contextual value, each further head, and the story read): the addressing scores and route (source nodes + weights, with provenance), the retrieved value vector before combination, the head's projected contribution to the state, and the combined representation the readout consumes. Read-only; the existing path's outputs stay bit-identical (parity test); no private store (values come from the graph reads already made). Why: MR-001 found additive gains from extra reads but no joint gain; testing whether the block loses information when it sums its heads needs the separate head reads. Interim research path: per-component ablation through `with_head`/`with_context` differencing. Not an MR-002-specific API. | open (engine owner to schedule; user-approved) |

Do not clean (pre-training, as of 2026-12-08): `runs/pre/*`, `runs/archk/*`, `runs/explore/bnd005-archk-*.npz`,
`runs/archd/*`, `runs/explore/archd-*`, and the dv3 lineage files (`bnd005-dv3-ro100k.npz`, `bnd001-PREV@H2xLR.npy`,
`blk001-norm.npz`, `blk001-INT.npy`, `runs/pre/dv3ro-nostory.json`).

### 36. Several exact memories in one composition, each with its own stage and prefix (pre-training, relayed by delivery, 15 December)

**State: outstanding.** It is tomorrow's first engine item (owner, 15 December 20:20). Numbers 26 to 35 were given in the engine's
day records (`qlm-archive/experiments/engine-readiness-2026-12-12/`). This list has not been brought up to date with them.

**Need.** Native C12 (NC-030):
- B2Y's full composed distribution: every stage, spell and numeric_read included, and its own lexical exact memory, mixed log-linear.
- That distribution mixed linearly (λ .12) with a second exact memory keyed by word class at chosen context offsets.
- The full request, with the harness definition and parity evidence, is `qlm-archive/experiments/day-2026-12-15/pretrain/REQ-SECOND-EXACT-MEMORY.md`.

**Already there** (engine/exact-class-keys 7b450ee, draft):
- class keys as model data;
- the linear exact mix as a composed stage;
- tables given by count. Smoothing is data: from_tables with raw counts gives absolute discounting. Pre-training measured parity with the harness to 1.1e-16 over 40 histories.

**Missing:**
1. An ordered list of exact memories in a composition. Each is a section of its own (tables, discount, floor, optional key_classes) with a stage of its own (log-linear or linear, its own parameters). Today a composition holds one.
2. A prefix per memory. The harness keys a story start as its own id (BOS), while the composition starts every memory's context with `exact_prefix` [END].
3. The linear class stage may sit LAST, over the full output. Ids the running distribution makes illegal (lp < −690) take no mass from it, and it is renormalised over the rest. The engine states whether its exact_linear stage does exactly this there, or states the difference.
4. A path that is not transitional: the native build goes through checkpoint sections (`sections_write`), not `qlm.ExactMemory`, whose top-level name is deprecated in favour of `qlm.transitional`.
5. Zero difference: a checkpoint with one exact memory loads and runs as today, with the same content ids.

**Section 5:**
- element: the model graph's exact-context memory, a second instance;
- shared state: the existing exact_memory section, repeated;
- contracts: ExactMemory, the exact stages, mix linear and log-linear;
- learning: counting; λ is one statistic fitted on dev;
- generality: any language. Classes are acquired data, and the offsets are configuration.

**Sizing (engine):** about 4 hours plus a gate.

### 37 and 38. Entity × attribute keyed state; a bit-identical session fork (mid-training, filed by the engine at delivery's request, 17 December)

**State: proposed, neither for 17 December** (outside S2 and the P1 list). The rows are mid-training's drafts
(`qlm-archive/experiments/mid-math/unify-2026-12-15/ENGINE-REQ-DRAFTS-2026-12-17.md`), as written.

| # | date | from | requirement | status |
|---|---|---|---|---|
| 37 | 2026-12-17 | mid-training (COND6-001 / BIND-ATTR-001 on DEL4) | **Entity × attribute keyed state.** The slot store keeps one value per (key, slot class); keys are single tokens, and no model-data setting changes key or span granularity (engine, 08:17, from source at 05a4e63: slots/mod.rs:233-239, :317-319; compose/slot_step.rs:191-194, :289-312; compose/rules.rs:89-113). Because a value's class is a property of the value token, "X has a red ball and a blue hat" cannot store (X, ball) → red and (X, hat) → blue. BIND-ATTR-001's m ≥ 2 static cells are unreachable through data alone. LARQL's ranked recommendation 1 (MORNING-REPORT-2026-12-17 §7) is entity × attribute keyed state with order-invariant binding, tested on frozen BIND-ATTR on both sides. **Needed (engine's estimate):** a compound key in SlotView, an attribute rule in SlotRules, slot_step focus handling, slot_edit addressing, read-table keys, and a slot-step/2 semantics bump. It must be general (any attribute class), graph-native and causally editable, with the existing slots as its parity case. | proposed; not for today (outside S2/P1) |
| 38 | 2026-12-17 | mid-training (COND6-001 Phase 0) | **A bit-identical session fork.** ComposedSession is not Clone, and Python has no fork (engine, 08:17); replay-from-recipe is pub(crate) (compose/reconstruct/replay.rs:170). Evaluations that query one prefix many times recompute the prefix every time: BIND-ATTR on DEL4 costs 0.25 s per row on 1 thread, about 5 h per arm for 73,920 rows, where most rows share a story with 1-8 other queries. **Needed:** session.fork() built on the reconstruction recipe, bit-identical to a session pushed from scratch (parity test), with its own epoch and log. | proposed; not to be built today (delivery, 08:2x) |

**37 RESTATED by the owner (relayed by delivery, 17 December 16:1x): general identity, not entity resolution.**
"Identity belongs to the graph node, not its name, value or representation." This holds for people, objects,
quantities, concepts, variables and acquired capabilities alike. Names and values are ATTRIBUTES, used for addressing;
they are not identity.
- **Needed:** `LogicalKey::Entity(String)`, and every other identity-by-word or identity-by-value key, are replaced by
  stamped node identity. Names and values become attributes that the `Address` machinery can key on. Entity ×
  attribute state follows from that: an attribute is a relation of the node, not a second key string.
- **Not:** no new resolver component, and no specialised entity-resolution mechanism.
- **Order** (owner, after DEL4-base-3):
  1. shared scoring and selection evidence (S2.2e);
  2. shared addressing (A1-A4);
  3. eliminate the remaining independent execution paths;
  4. general identity and attribute semantics (this requirement, as restated);
  5. capability acquisition through model data alone (COND6).
- The draft row above is kept as filed; its "compound key in SlotView" design is superseded by node identity with
  attributes.

**Engine notes.**
- 37: the source facts it cites were checked at 05a4e63. It is a semantics change (slot-step/2) with today's slots as its parity case, so it goes through a design note first.
- 38: the reconstruction recipe already replays a session bit for bit (the gate's replaycheck, 340/340 on B2Y), so a fork is that replay, made public, with its own epoch and log. The parity test is fork-then-push against push-from-scratch.

### 39. The numeric read offers capabilities of any declared arity, with operand reuse where the capability declares it (mid-training, filed at delivery's instruction, 17 December)

**State: proposed, not for 17 December.**

**Gap, from source at 05a4e63:**
- `DeriveConfig::check` refuses a capability whose arity is not 2 (quantity/derive.rs:64-70), and the read fails rather than skipping it.
- Level 1 binds ordered record pairs with i != k (:257-262), so no operand is reused.
- `Bindings::WithRepetition` exists only on the invoke/cycle path (invoke/step.rs:180-191).
- Consequence: a unary capability such as DOUBLE cannot be acquired and then invoked by the numeric read without an engine change. Mid-training's condition-6 claim is therefore limited to binary capabilities on the numeric read.

**Needed:** the read's derivation offers every capability at its declared arity (1 included), and reuses an operand where the capability declares it.

**Engine note:** this belongs to T1.2c (one derivation enumerator: the numeric derivation as `run_cycle` Invoke transforms, whose bindings already carry arity and repetition). It should land there, not as a separate path in the Builder.

### 40. read_rows: the numeric read's candidates with their scorer terms, so read_policy can be fitted from engine rows (mid-training, 17 December)

**State: accepted for 18 December** (delivery, 09:3x), built on T1.2c's single enumerator.
**Sizing (engine):** about 2.5 to 3 hours with its gate.

**Need.** COND6-001 v3 (condition 6, MEAN2) must fit read_policy theta/W for a new capability symbol against the
engine's own enumeration. Today the only route is a research-side copy of the scorer's features (q-lm-arch
v6/numop.py). That would be a second implementation, so it is refused.

**Contract.** Extend invoke_rows (compose/numeric_step/rows.rs) so that each candidate of each read also carries its
TemplateScorer::terms (quantity/scorer/mod.rs:180), rebuilt from the Result tree on the graph:
- the template buckets (u32, with multiplicity);
- the dense keys: the (op symbol, role) block index and the sentence or question the embedding is taken from, or the
  dense vector itself;
- the op symbol(s) of its derivation tree;
- its level.

**Parity.** The rebuilt terms reproduce each candidate's score exactly (theta·buckets + Σ W·dense equals the scorer's
score, bit for bit), on the existing reads and on a capability derivation.

**Limits.** The caller supplies caps on positions and candidates; past them, a typed refusal.

**Not.** No fitting in the engine: the fit stays research-side over these rows (the log-linear marginal likelihood, as
in numop's train). The CRC-32 collision check (a new key landing in a bucket an existing key occupies) is done
research-side and reported. It is not an engine item.

**Consumers.** COND6-001 v3's fit, and any later capability-selection fit.

**Note for the recount (delivery).** Today the read's scorer terms are computed and discarded, not kept on the graph.
That is a condition 5 (traceability) gap as well as condition 6's dependency.

### 41. Write a numeric_read config that names capabilities, as model data (mid-training, 17 December)

**State:** filed. The slot is delivery's decision. **Sizing (engine):** about 1 hour with tests.

**Need.** COND6-001 (condition 6) admits an acquired capability (MEAN2) to base-2 with the engine unchanged. The
numeric read must name it in config.numeric_read.read.capabilities, but no write path accepts that today:
- compose= parses without a library (numeric_config.rs:128-129, :186-188);
- numeric_address= keeps the parent's read.

**Contract.** write_sections(..., numeric_read=<the numeric_read config JSON>, capabilities=<Library>, replace=True)
parses numeric_read with from_json_with, against the library given in the same call (or the parent's library), and
writes only that config. Every other section is copied under replace. Alternatively, a Composition constructor that
takes a library.

**Tests.**
- A round trip: the written config re-loads identical, and a capability named in it is offered by derive.
- Refusal when the config names an id absent from the library.
- Parent sections unchanged, byte for byte.

**Consumers.** COND6-001 admission (mid-training), and any capability admission to a delivered model.

**Note (engine).** Add with it the check that read_policy W's row count equals the read_templates dense block count.
Today only W's width is checked (sections/read_templates.rs:74-85).

### 42. qlm-synth graph search: four design gaps that make small capabilities unreachable (delivery, 17 December)

**State:** filed. Not scheduled; priority after the S2 and T1.2c slices.
**Source:** delivery's read-only diagnosis,
qlm-archive/experiments/mid-math/unify-2026-12-15/cond6-bind/SYNTH-COST-DIAG-delivery.md. A 3-node MEAN2 program graph
was unreachable in 82 billion steps.

**Need.** Engine-free acquisition (condition 6): the synthesiser must reach small programs within practical budgets,
without a research-side search.

**Gaps (qlm-synth, as cited):**
1. **No loop detection.** A candidate that repeats a state is not detected (run.rs:81-112), so each looping candidate
   runs to the 4,096-step example limit.
2. **Order.** Back edges are tried before new nodes (search.rs:216-228).
3. **Restarts.** Every counterexample restarts the search from its first branch (refine.rs:94-101, search.rs:101).
4. **Spent budget.** A spent budget moves on to more nodes (refine.rs:153) instead of ending the size class.

**Contract (to design).**
- Each fix stays deterministic and bounded by caller-supplied budgets, with no hidden defaults.
- Loop detection is exact: a repeated (node, state) is refused, typed, and charged.
- The enumeration order and the restart policy are declared policy data, not hard-coded.
- A spent budget ends the size class with a typed Spent.
- Each fix has a test that a known small program (MEAN2 among them) is found within a stated budget.

**Consumers.** COND6-001 and every later acquisition.

**Portfolio note (owner via delivery, 12:3x).** Acquisition is a portfolio of search algorithms: term enumeration,
graph search, later MCTS, A*, e-graphs and constraint solving. They run under ONE acquisition contract: a request
becomes a verified ProgramGraph with provenance (req 41/44's promotion path). The strategy is declared, budgeted,
deterministic plan data. This requirement's declared order and restart policy are shaped so that further strategies
plug into the same request, plan, result and provenance formats, never bringing their own.

### 43. A name-keyed canonical form of the working graph (engine, 17 December)

**State:** filed. Noted for later by delivery (12:0x). Prediction parity stays the bar.

**Need.** Compare the working graphs of two engine revisions (or two models) so that a TypeId renumbering is told apart
from a semantic change. S2.2's N2 renumbered `numeric.offer`. Today no comparison can see type ids:
- PyGraph addresses every type by name;
- the CLI has no graph dump;
- replaycheck compares a session with its own replay at one revision.
But no cross-revision graph comparison exists either.

**Contract.**
- A generic `Graph` canonical form in qlm-wgraph: nodes in order (kind, provenance), each node's edges, attributes
  and dense rows, all keyed by type NAME and sorted by name.
- Deterministic, bounded by the graph's own budgets.
- A test that two graphs differing only in type interning order give the same form, and that any semantic difference
  changes it.
- A Python accessor on the composed session.
- Usable by replaycheck and by a cross-revision dump comparison in a bar.

**Sizing.** About 60 lines plus tests.

### 44. Promote an acquired program graph with verification and an acquisition record (midtrain, 17 December)

**State:** FOLDED INTO 41 (delivery 12:1x). One generic path: the acquisition record also carries the plan, the
budgets, the steps used and the verification result. No MEAN2-specific code.
**Source:** midtrain 11:55.
- MEAN2's library entry (cond6-bind/MEAN2-ENTRY.json, capability id 1420fd54beb9…) has no engine promotion or
  provenance record.
- `promote_template` (VerifyPlan cases, provenance_json) takes only a CYCLE TEMPLATE.
- `Library.add` takes no provenance, so `Library.provenance(id)` is None.

**Need.** An acquired ProgramGraph is promoted like a template:
- its functional verification cases (a VerifyPlan, run by the engine executor under stated work and bit bounds);
- its acquisition record (request content id, search kind, steps);
- its declared domain and claim restriction (MEAN2: non-negative integers, the claim restricted to even sums).
All of it is stored in the capabilities section, so the entry carries provenance as a promoted template does.

**Contract.**
- One promotion path for templates and program graphs, not two.
- Verification runs through `qlm_program::exec`. A failed case refuses the promotion, typed.
- Provenance is content-addressed and reported by `Library.provenance(id)`.
- Tests cover: a passing promotion, a failing case refused, and provenance round-tripping through the section.
