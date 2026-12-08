# Inventory B: mid-training mechanisms (2026-12-08)

Sources:
- **QM** = q-lm-mid `docs/mid/*.md` and `mid/*.py`
- **TC** = training-corpus
- **EN** = engine crates

These are pilots (1–5 seeds) unless marked sealed. Sealed sets were not opened; what is said about them comes from the docs.

| # | mechanism | where | evidence | limits / negative | status | recommendation |
|---|---|---|---|---|---|---|
| 1 | Exact ALU, store, step and rule machine | EN qlm-alu/store/step, qlm-program rules; Python twin `compute_machine.py` | 720/720 outcomes, 94,452 states match Python | – | active | retain |
| 2 | Rule acquisition from teacher traces | QM compute001 | exact to n=1,000; 12-digit GCD | unobserved cells; coincidental halts | superseded | archive |
| 3 | Counterfactual trace evidence | QM compute002 | 0.00–0.07 → 1.00 | – | superseded (lesson kept) | archive |
| 4 | Competing hypotheses, discriminating queries, abstention | QM compute003 | 1 query vs 20.2 random | merging gives a wrong count_gt | Python only | reconsider: port to `qlm-synth refine` (CONFIRM-009's max failure) |
| 5 | Z3 I/O acquisition | QM compute004 | 8/10 tasks | MUL times out | superseded | archive (reference) |
| 6 | Register re-binding | QM compute005 | 35/35 layouts | Python only | experimental | archive |
| 7 | Black-box library calls in Z3 | QM compute006 | inconclusive, 10–100× slower | – | superseded | archive |
| 8 | Abstraction mining by counting | QM compute007 | triangular 4–20× faster | n² no effect; a constraint, not callable | experimental | reconsider (H2 never run) |
| 9 | Splicing an acquired graph | QM compute008; EN `qlm-synth/library.rs`, `qlm-program/compose.rs` | negative: 1.38 billion expansions | – | superseded | archive (`library.rs` redundant) |
| 10 | Native exact-execution graph search (CEGIS, Occam) | EN qlm-synth search/partial/run/refine | 10/10 tasks found 5/5 | max needs reuse_first | active | retain |
| 11 | `reuse_first` prior | EN qlm-synth | max 0/5 → 4/5 | causes ADDRESS-001's wrong programs | active | reconsider |
| 12 | Promotion to operation (call nodes) | EN qlm-program graph/exec | factorial 5/5, controls 0/5 | power 2/5 | active | retain |
| 13 | Call memory | EN qlm-synth cache | 5.1–9.1× faster, identical outcomes | memory-reading calls not cached | active | retain |
| 14 | Content-addressed capabilities, lossless merge (M1/M2) | EN qlm-program capability | 12,000 executions identical; 2,000 disguised programs given one id | engineering, not learning | active | retain |
| 15 | M3: new task from two merged libraries | QM merge001 | scale 5/5, far 4/5; each library alone 0/5 | 0/4 from library size 8 (order) | pilot | retain; seal it |
| 16 | Second-generation reuse | QM merge001 | farfar 4/5 | farscale not found | experimental | reconsider |
| 17 | Static selection (direct, pair) | EN `qlm-synth/address.rs` | pair 24/30 at 64 operations (oracle 26) | beyond 2 calls 2/2/0 | active | reconsider |
| 18 | Widen / pair3 / random4 | QM address002/003 | widen 7/33 | – | baseline | keep as control |
| 19 | **State-dependent addressing (dyn)** | QM address002 (frozen), address003 | 28/33 seen; fresh 11/18; **sealed 38/48 vs oracle 39** | two deep arguments; ~5× oracle cost | Python prototype | retain; port after ADDRESS-005 |
| 20 | Behaviour rows, sub-goal refutation | EN `qlm-synth/rows.rs`, `subgoal.rs` | parity on 1,647 hypotheses | wired into no stage | experimental in engine | consolidate into stages |
| 21 | Selector fallback by sub-goal surprise | QM address002 | 0 of 10 | – | redundant | archive |
| 22 | Meet-in-the-middle join plus `under` (h3) | QM address005 | dev D 48/48, X 23/24, G 39/48 | protocol still a draft; 7 applications 0/8 | experimental | retain; finish the freeze |
| 23 | H2 / H2w / h3w stores | QM address005 | never run | – | experimental | reconsider or drop |
| 24 | Term stage (bottom-up, observational dedup) | EN qlm-synth term/enumerate/observe | 3-call 5/5 vs native 0/5; benchmark B 87/87 | straight-line only | active | retain (the Python copy is redundant) |
| 25 | Growing examples | QM compose001_deep | 3/3, 4/4, 3/4 | – | experimental | consolidate into 24 |
| 26 | Staged search, one budget account | EN qlm-synth stages, budget | hybrid keeps the loop tasks | STRUCT-006 union mark fails | active | consolidate |
| 27 | Straight-line prior | QM compose001_* | 30/30 | – | superseded | archive |
| 28 | CONFIRM-009 sealed acquisition | QM confirm009 | 8/10 tasks pass | max (ties), gcd | spent | retain result |
| 29 | Lean verification | QM `mid/lean`, `gen_lean.py` | 9 programs proved | restricted domains | active | retain |
| 30 | Rust parity fixtures | QM export_rust_* | 1,640/1,640 outcomes, 597,329 states | – | active | retain (tests) |
| 31 | Execution-mode labelling | QM exec_modes.py; EN `qlm-program/modes.rs` | showed round 1 was 79.7% unverified-native | not wired through qlm-python | active | consolidate into Rust |
| 32 | Step contract min(6+4(\|x\|+\|y\|), 16384) | merge001 STEPS; engine interface | 99.99% of calls fit | asymmetric cost: mul(9000,2) refused | active | reconsider |
| 33 | Euclidean QUOT/MOD everywhere | qlm-alu, Lean | proofs rechecked | – | done | retain |
| 34 | Windows / memory views (tight) | EN qlm-synth eval/space | tight 5.9–16× cheaper; has_key via rank_of | windows lose `contains` | active | reconsider |
| 35 | Multi-output tasks | EN qlm-synth task | negate as 1 program | reciprocal not found | experimental | retain |
| 36 | Rationals and provisional layout | TC rational001, gcd002 | 5/14 | sign handling | experimental | reconsider (an engine decision) |
| 37 | Learned memory traversals | TC struct002/004 | first acquired loop over memory | stones chosen by hand | experimental | retain |
| 38 | Stepping stones (gcd) | TC gcd001/002 | gcd direct at 20M | a stone produced a wrong program | done | archive the claim |
| 39 | GROUND learner (log-linear over executed candidates) | QM ground001–005 | G4 one op 0.517 / 0.467; two ops 0.400 / 0.350 | words alone 0.350; the gain came from training authors | paused | reconsider |
| 40 | Frozen-representation arms (GROUND-REPR) | QM ground004 | "not shown" | the block alone sits at the shuffled level | negative | archive |
| 41 | **Semantic operation documents merged without refit** | QM sem001/002/006 | S 0.912, S2 0.856, S3 0.988 | hard wording S4 0.381 | active | retain |
| 42 | Effects calling acquired programs; definedness; beam | QM sem002 | 72,970 acquired calls, 0 native; beam 0.912 | – | active | retain |
| 43 | Induced operation inventory | QM sem003 | 15/15 groups pure | needs before/after states | experimental | retain |
| 44 | Answer-only library | QM sem004 | 12/12 effects | arbitration 0.606 vs 0.806 | experimental | reconsider |
| 45 | Entity recogniser gate | QM sem005 | nothing over the beam | – | negative | archive |
| 46 | Second-generation merging (SEM-007) | QM sem007 | mark fails | – | negative | archive |
| 47 | Evidence merging (SEM-008) | QM sem008 | local consolidation = full refit, 0.637 | calibrated 0.338 | active | consolidate (keep local) |
| 48 | Recognition from answered stories, plus binder | QM sem009 | S6 0.613 → 0.794 | more stories lower it (0.627 → 0.595) | active | retain |
| 49 | Unsaid-role convention | QM sem009/011 | S7 0.029 → 0.267 | one convention is the limit | experimental | reconsider |
| 50 | Failure-driven acquisition (SEM-011) | QM sem011 | ceiling +0.024 | – | negative | archive |
| 51 | MID-MATH frame learners | QM learn/worlds/run00x | sealed 0.433 vs 0.283 | pronouns 0.13 | superseded | archive |
| 52 | MidCorpus v0.1 | TC midtrain (tag midcorpus-v0.1) | 843 tests; rebuilds byte for byte | templates only | frozen | retain |
| 53 | MidCorpus v0.2-dev, selection data | TC midtrain, experiments | 188 capabilities, 173 composites | 37 tasks not expressible; layout not agreed | dev | retain |
| 54 | CURRICULUM-001/002, BUDGET-001 | TC experiments | 50/192 acquired; sealed 43/43 exact | **no acceleration**; C002 counts do not reproduce | done | retain findings |
| 55 | Artifact store | QM `mid/artifacts.py` | 35 tables | – | active | retain |

## Do not re-run

- Z3 black-box calls; splicing.
- Pair selection beyond two calls; widening; selector fallback.
- GROUND-REPR frozen contextual states.
- SEM-005, SEM-007, SEM-008 calibration, SEM-010 scale, SEM-011.
- gcd stepping stones.

The "term stage 5M not found" negatives are weak: re-run them at a larger budget rather than cite them.

## Duplicates

- **Executors:**
  - Python: `compute_machine`, `compute004.execute`, `judge`, `exec_modes`, curriculum `run.execute`, the compute010 scorer, the STRUCT-003 executor.
  - Rust: exec/rules and eval/exact.
  - Lean: `Acq.run`.
- **Modes:** `exec_modes.py` and `modes.rs`.
- **Selection:**
  - `address001` and `address.rs`;
  - `address002` rows and `rows.rs`/`subgoal.rs`;
  - `compose001` and term/enumerate.
- **Library formats:** `library.rs` spliced data, `capability.rs`, `lib.pkl`, merge001 JSON, semantic documents, Lean literals, `layout.py`.

## Evaluation sets

- **Spent:**
  - CONFIRM-009;
  - session-001/003;
  - GROUND E, F, G4;
  - S, S2–S8, TA–TC;
  - select-deep-001;
  - ADDRESS-003 X, ADDRESS-005 G (dev).
- **Used once, status unrecorded:** the MidCorpus v0.1 vault.
- **Sealed:** select-deep-002, waiting for ADDRESS-005's frozen protocol.
- **Never built:** sealed M3, sealed COMPUTE-010, S9.
- **At risk:** ADDRESS-005 `dev-expressions.json` exists only in a scratchpad.
