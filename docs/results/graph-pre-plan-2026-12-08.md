# GRAPH-PRE: graph-native pre-training plan (2026-12-08)

Direction (the user, 2026-12-08): the transformer-depth investigation closes at ARCH-D. The graph becomes the
representation the language model operates on. Pre-training and mid-training share the representation and, where
possible, the machinery. Each experiment answers one architectural question.

Rules: principles §3 as tightened on 2026-12-08, so no new mechanism adds credit through another component. CR1-EM is
frozen. ARCH-D is a labelled spike. Development data only; confirmation sets stay sealed. Compute is coordinated with
qlm-f0.

| id | question | design | learning | depends on | state |
|---|---|---|---|---|---|
| GRAPH-PRE-01 | Can graph-native contextual node features reproduce the research block? | dense per-node vector (engine req 6) written per token at push; a read returning node vectors; parity with `v6/archd_fixture.py` (D1: logits reproduced exactly) | none (parity) | qlm-f0's port after #70 | fixture ready |
| GRAPH-PRE-02 | Can the interaction be acquired without downstream credit? | `v6/graphpre02.py`: conjunctions of data-statistical directions of the block output (PCA products; CCA with the target embedding, closed form), consumed by new readout rows fitted convexly with W fixed. Controls: 36 linear PCA features (capacity), shuffled-partner products (no within-state conjunction). Reference: ARCH-I (class B) −0.045 dev, −0.034 held-out | allowed: convex log-linear fit of one component; directions by PCA/CCA | quiet window ends | code ready |
| GRAPH-PRE-03 | Can structural gains survive added transformations? | ARCH-D's argument-role regression (D1 0.83 → D4 0.45) as the diagnostic: the GRAPH-PRE-02 features added on top of the D1 read, then ARCH-S; compose by adding readout rows (the read's contribution unchanged) rather than refitting a shared stage | allowed (as 02) | 02 | design |
| GRAPH-PRE-04 | Can learned edges carry transferable relationships? | edges from counted co-reference / argument statistics between token nodes; transfer test as in ARCH-PROBE-2 (active → passive) | counting, EM | 01 | design |
| GRAPH-PRE-05 | Can graph transitions predict subsequent graph states? | target = the CHANGE of state between sentences (Δ of the sentence summary; which nodes enter, persist or leave), not the next sentence's representation (PRE-02 learned topic). Closed-form transition operator (ridge/CCA). Evaluation: next-vs-later discrimination on PRE-01 (where PRE-02's predictor scored cos 0.590 vs 0.595) | closed form | none (research layer) | design |
| GRAPH-PRE-06 | Does a learned operation transfer from language to computation? | an operation acquired by mid-training's machinery (`qlm.capabilities`), applied to language-side node features | exact acquisition | 01, #71 | later |

Carried over:
- the comparator run on item set 2 (stopped for qlm-f0's qualification window);
- the dv3c refit in a dedicated quiet window, with cached frames and resumable checkpoints (qlm-f0 coordinates).

Lessons from WG-001 to WG-003 (q-lm-converge docs, on a 4.6-bit base):
- what a node writes decides everything (word-valued writes carried nothing; successor-valued writes −0.01);
- learned decoders over the accumulated graph were flat;
- conjunctions gained about 0.01, all of it on tokens that were not retrieved.

ARCH-D agrees: value, not addressing.

## COMPOSE plan (2026-12-08 evening, user-approved direction; waits for R11a–c)

**Goal (the user's milestone).** QLM discovers a new capability by composing acquired ones, acquires it through the
EXISTING acquisition machinery, and then uses it to discover another. That is cumulative learning.

There are three levels:
1. execute an acquired capability (established);
2. select one (TRACE-INVOKE, preliminary);
3. construct a new computation by composition (this plan).

**Rules.**
- Everything runs through the engine's cycle driver (R11c, `qlm_block::cycle`) and acquisition (`qlm_synth`). There is
  no research-side driver or synthesis.
- The functional-equivalence oracle is EVALUATION-ONLY. Inference goal tests are value-free.
- Alternative derivations and provenance are kept; dedup is by canonical template id, never by value.
- Every run is bounded by depth, beam, expansions, work and memory, and reports its actual cost (expansions, work, seconds).
- Inputs are domain-correct (Booleans for logic, the declared domain otherwise).
- Fresh argument sets (new seeds) for transfer.
- Statistics are paired per program, never per step.

| step | question | measure |
|---|---|---|
| COMPOSE-REACH | which withheld capabilities become expressible at depths 1–5 (oracle, all bindings, constants 0–2) | programs explained by some template, by depth, and the cost to find it; separates expressibility from selection |
| COMPOSE-SELECT | does learned addressing (class A, counted) find an explaining template? | top-1 / top-k template agreement on reachable programs; controls: uniform, inputs-only |
| COMPOSE-BIND | are operands and intermediate results bound correctly? | binding accuracy given the right capabilities (template slot agreement) |
| COMPOSE-HALT | is completion recognised without the oracle? | value-free goal test vs oracle stopping: precision and recall of "stop here" |
| COMPOSE-TRANSFER | does a discovered template hold on fresh inputs? | explanation rate on a fresh argument seed, per program |
| COMPOSE-ACQUIRE | can a validated template become a library capability through the existing synthesis path? | acquired, verified, content-addressed, provenance "composed from" (needs the R12 route if qlm-f0 confirms) |
| COMPOSE-REUSE | do newly acquired capabilities make further compositions reachable or cheaper? | reach and expansions with and without the acquired capability, on held-out programs |

Programs that need iteration rather than composition (quotient, remainder, and so on, from this library) are reported
as such, not counted as composition failures.

### Updates (relayed from the user via qlm-f0, 2026-12-08 evening)

- **Engine order:** memory tracing (R10), then operand reuse and constants (R11a/b), then ONE cycle driver common to
  statistical transformations, acquired capabilities and semantic effects (R11c: a `Transform` trait with the kinds
  invoke, effect and dense; not a separate reasoning subsystem), then capabilities in the checkpoint, then token
  prediction over graph nodes.
- **Mixed derivations:**
  - scores need a common scale across kinds (log-probabilities over the union of a step's proposals, or class-A
    per-kind priors);
  - R12 acquires invoke-only templates, and mixed ones are kept as evidence;
  - effect steps record the state version they read, so replay is defined;
  - cost is reported per kind.
- **The INT decision covers:** predictive quality (select set, matched iterations), contextual retrieval, structural
  discrimination (PRE-01), entity binding (BIND-C), narrative progression (GRAPH-PRE-05), generation, and capability
  execution.
- **The user also asked:** as each mechanism lands, investigate what it implies for intelligence, i.e. which
  capability it adds or removes, with a discriminating test, not only its score.
