# Q-LM mid-training programme

Started 2026-12-01. It runs separately from pre-training (the rest of this repository) and does not
wait for pre-training to reach parity with transformers.

- **Pre-training** learns the world. That is the existing programme: v2 to v6, the engine and
  LEARNING-CURVE-001.
- **Mid-training** learns to compute over a *frozen* base. It may add mechanisms, but it never
  modifies the base ([bases.md](bases.md)).
- **Post-training** (later) learns how to act.

**Rules:**
- Code lives in `mid/`, docs in `docs/mid/`, generated data in `data-mid/` (not committed;
  regenerated exactly from the committed generator and seed).
- Commits are prefixed `MID:`.
- Pre-training paths, checkpoints and the engine are read-only from here.
- Held-out sets are sealed (their sha256 committed) before any fitting. Choices are made on a dev
  set carved from training data, never on held-out splits.

## Tracks

| track | question |
|---|---|
| MID-MATH | select, bind and compose exact operations from natural language |
| MID-BIND | variable binding and persistent typed state |
| MID-GRAPH | traversal of relationships over arbitrary distances |
| MID-COMPOSE | graph traversal, mathematics and logic together |
| MID-SEMANTICS | turning meaning into executable state (sessions 001–003) |
| MID-COMPUTE | acquiring computational strategies on an exact machine, with no neural network and no predefined algorithms (compute-001 to 007) |

## Comparison matrix (filled as bases are added)

| | base v1 | base v2 | base v3 |
|---|---|---|---|
| select bits/token (pre-training's number) | 4.6527 (exploratory) | | |
| *(probe, embeddings only)* unseen names at 1k / 10k / 100k pre-training sentences | 0.17 / 0.71 / 1.00 | | |
| *(probe, embeddings only)* held-out phrasing families, emb n = 1000, at 1k / 10k / 100k | 0.32 / 0.46 / 0.57 | | |
| *(probe)* the same with state-checked decoding (session-002) | 0.54 / 0.63 / 0.77 | | |
| MID-MATH-001: stories to reach 100% iid (lr / counting) | 50 / 250 | | |
| exact answer, held-out phrasing families (16 partitions), n = 1000: emb / read / lr / slots-only | 0.57 / 0.51 / 0.33 / 0.06 (session-001 §2.7) | | |
| exact answer, unseen names, lr+base, n = 100 | 1.00 (no base: 0.00) | | |
| unseen depth (3–6 events), trained on 1 event, lr, n = 100 | 1.00 | | |
| mid-training cost (fit, lr+base, n = 1000) | 0.3 CPU-s | | |

The open question behind the matrix: does better language modelling give better reasoning, or are
the two substantially independent?

**First evidence (session 001, §2.7).** For a mid-training learner that reads the base instead of
word identities, grounding operations in unseen phrasings improves monotonically with the base's
pre-training data (1k → 10k → 100k sentences), with no plateau yet. It is measured on input
embeddings only.

## Capability matrix: MID-COMPUTE (2026-12-02, all pilots)

| capability | status | evidence |
|---|---|---|
| exact ALU, store, step and rule engine (Rust) | built and qualified, PR #10 unmerged | 720/720 outcome and 94,452-state parity with Python |
| control acquired from teacher traces | demonstrated | compute-001 |
| robustness to irrelevant machine state | demonstrated, by better evidence | compute-002: 0.00–0.07 → 1.00 |
| generalisation to unobserved cases | demonstrated with targeted queries; abstains on shared errors | compute-003 |
| **programs acquired from input/output alone (no traces)** | **demonstrated, 8/10 tasks** (MUL tasks unsolved) | compute-004 |
| formal correctness of an acquired program | 1 program proved (Lean) | `mid/lean/MulByAdd.lean` |
| roles independent of register layout | demonstrated, re-binding from 1–6 examples | compute-005 |
| **acquired abstraction speeds up later acquisition** | **demonstrated on 2 of 3 tasks**; control never helps | compute-007 |
| reuse of acquired programs as black-box calls | inconclusive | compute-006 |
| graph computation in the engine | not started | |
| grounding in TinyStories | not started | |

## Log

- [session-001.md](session-001.md): autonomous session, 2026-12-01 20:50Z to 21:45Z. Exact
  frames, composition, numbers; phrasing generalisation; base quality.
- [session-002.md](session-002.md): 21:45Z to 22:30Z. Factored events (negative); decoding checked
  against state (+0.20).
- [session-003.md](session-003.md): 23:28Z to about 00:30Z. Possible worlds and symbolic unknowns;
  sealed independent stories; selection, not search, is the bottleneck.
- [compute-001.md](compute-001.md) and [compute-002.md](compute-002.md): rule acquisition from
  traces; counterfactual robustness.
- **Overnight 2026-12-02, 00:58Z to 05:58Z:** [overnight-2026-12-02.md](overnight-2026-12-02.md),
  covering compute-003 to compute-007 and the Lean proof.

### 2026-12-02 morning (esoteric-35, 90 min): [morning-2026-12-02.md](morning-2026-12-02.md)

- **ENGINE-PARITY-002.** All 29 I/O-acquired programs run unchanged on the Rust engine: 1,640
  problems, 597,329 intermediate states identical, `verify_run` accepts every run (branch
  `engine/parity-002`).
- **Formal verification.**
  - Acquired programs are transcribed into Lean automatically (generic semantics plus 580 guards
    against the Python executor).
  - All 8 MID-COMPUTE-004 programs are proved correct, plus triangular numbers: multiplication,
    list sum, list maximum, pointer chasing, GCD, and the three formulas.
  - The GCD proof's fuel bound explains its reported budget exhaustion.
- **MID-COMPUTE-008** (composition by splicing an acquired graph): factorial and power unsolved.
  They are representable, and the bottleneck is encoding long executions.

| capability (MID-COMPUTE) | status |
|---|---|
| native execution of I/O-acquired programs | demonstrated (exact parity, all intermediate states) |
| formal verification of acquired programs | all 9 attempted proved over generated definitions (8/8 from MID-COMPUTE-004, plus triangular numbers) |
| hierarchical acquisition by composition | open: representable, not found by the current search |
| abstraction selection | open (racing analysed post hoc only) |

### 2026-12-03 overnight (five-hour session, 02:15Z to 06:40Z): [overnight-2026-12-03.md](overnight-2026-12-03.md)

| capability (MID-COMPUTE, MID-MERGE) | status |
|---|---|
| reuse of an acquired program as an operation (COMPUTE-010) | factorial 5/5 seeds; power 2/5, below its mark of 4 (budget) |
| acquisition on fresh sealed tests (CONFIRM-009) | 8 of 10 tasks pass; list maximum and GCD fail |
| call memory | transparent, 5 to 9 times faster; search success unchanged |
| read-only memory for operations; content-addressed identity | built and tested, merged to qlm main (0f6f8ab) |
| lossless merge (M1), structural dedup (M2) | shown on constructed random libraries |
| **new task from two learners' separately acquired operations (M3)** | **shown on two tasks (5/5 and 4/5), five seeds, pilot; not sealed** |
| second-generation reuse | one task (4/5 seeds, one call of the new operation); a second task not found, two seeds only |
| library scaling | works to 16 only with useful operations listed first; fails from 8 when last: the step budget |
| capability selection (ADDRESS-001) | two-call chains only: pair probing 24/30 at 64 operations against 26 for the relevant-only oracle; five seeds, pilot, not sealed |
| three-call tasks | not acquired even with only the relevant operations (five tasks, one seed) |
| TinyStories pilot | not started |

**Next:** M3 sealed and with less favourable tasks; selection beyond two-call chains; agree one
`MOD` definition between the engine and the Python reference; examples that cover ties, and caps for GCD.

### 2026-12-06 overnight (using knowledge: semantics, addressing, grounding round 2): [overnight-2026-12-06.md](overnight-2026-12-06.md)

| capability | status |
|---|---|
| semantic operations acquired separately and merged without refitting (SEM-001/002) | shown on two independent story sets, each scored once: 0.912 and 0.856 answers; pack removal removes the capability |
| the same on a harder set with varied wording (S4) | **0.381: recognition of unfamiliar sentences fails**; merging and state mechanisms hold |
| breadth added by merging second-generation learners of the same operations (SEM-007) | negative: 0.425 against 0.394 on fresh hard set S5; joint mixing 0.494 |
| semantic effects that call acquired programs, no native arithmetic | shown (learner D: mul, rem, max2, absdiff) |
| inventory of operations induced from unlabelled transitions (SEM-003) | all 15 groups pure; exploratory |
| effects from stories and answers only, cumulatively (SEM-004) | all 12 effects right; arbitration among one-operation documents open |
| contribution of the frozen base to semantic acquisition | small, low-data only, not robust across sets |
| state-dependent capability addressing (ADDRESS-002) | 28 of 33 on seen formulas (oracle 30, full library 6); 11 of 18 on fresh ones, mark failed |
| acquired-only execution with mode labels (EXEC-LIMITS-001) | feasible; round 1 of grounding had run native arithmetic |
| GROUND round 2 | marks met on fresh set F, mostly from a fourth training author; G4 sealed, decision with the user |
| newer frozen checkpoints for grounding | nothing over words |
