# Mid-training, overnight 2026-12-05/06: using knowledge (report)

Branch `mid/phase2-2026-12-06` of q-lm (local commits 9ace7d7 to this one; nothing pushed, no PR, no engine change). Engine `qlm` main b038707 read only. Every figure below is a pilot unless marked.
Five tracks ran in parallel; each has its own document, linked in the headings.
**Continued in [day-2026-12-06.md](day-2026-12-06.md)** (the user's decisions carried out: G4 opened, SEM-008/009, ADDRESS-003, engine PRs). The decisions listed below are answered there.

## The findings, in order of weight

| # | finding | evidence | status |
|---|---|---|---|
| 1 | **Semantic operations can be acquired separately, kept as documents, and merged with no refitting.** Four learners' documents answer stories none of them answers alone. | set S: 0.912 answers, 0.894 whole traces (117 stories need three documents: best pair 0.145). Set S2 (longer, four documents): 0.856 / 0.838; without D 0.064 on the 110 stories that need it; the 50 that do not are unchanged by adding D | two independent sets, each scored once with a frozen system |
| 2 | **A semantic effect can be a call to an acquired program, executed without native arithmetic.** | D's effects: mul, rem, max2, absdiff, found from transitions; 72,970 acquired calls, 0 native, 0 verified, 184 refused | S2 run |
| 3 | **Executable state does much of the disambiguation.** | S2: no definedness check 0.550; no acquired conditions 0.706; a beam of four readings 0.912 against greedy 0.856 | ablations on frozen systems |
| 4 | **The operation labels and the per-sentence states were not carrying the result.** | inventory induced from unlabelled transitions: all 15 groups pure, same scores (SEM-003). All 12 effects recovered from stories and answers only, each through the operations before it (SEM-004) | exploratory; run once on S2 after development on S |
| 5 | **State-dependent addressing lifts selection from 6 to 28 of 33 tasks of three to five calls, with the whole library on offer.** | oracle 30; full library 6; widening 7; deeper probing 2. On six fresh formulas 11 of 18: its mark fails | frozen protocol, three fresh seeds |
| 6 | **Round 1 of grounding executed native arithmetic, not acquired programs.** Acquired-only execution is feasible and cheap. | 79.7% of calls were unverified-native; acquired-only: all 1,000 gold expressions exact, 46 calls refused | source reading and rerun |
| 7 | **GROUND round 2 meets both marks on fresh set F, and that is mostly a fourth training author.** | two-operation 0.583 answers / 0.508 expressions (marks 0.44 / 0.25); words alone 0.533 / 0.483 | frozen learner, five seeds; **G4 still sealed** |
| 8 | **Newer frozen checkpoints add nothing to grounding over words.** | leave-one-author-out, two-operation: words 0.240; emb, ctx0, FR, g3C, H2xL joined to words 0.237 to 0.249; alone, all below words | three authors |

**Confirmation (SEM-006, [sem-006.md](sem-006.md)):** a third set, S3, by a different model as author, scored once with the induced-inventory beam system frozen beforehand: 0.988; without D 0.109 on the stories that need it.
All marks pass, but S3 is easy (every full reader and words alone also score 0.988), so it confirms merging and pack removal and says nothing about beam against greedy or about pre-training.

## What failed or did not hold (kept on the record)

- **The semantic system does not survive unfamiliar wording (SEM-006, set S4).** On a fourth set written to a deliberately harder brief (mixed tenses, many constructions per operation, elliptical sentences) the frozen system
  scores **0.381** (0.325 greedy), against 0.856 to 0.988 on the three plainer sets. What breaks is recognising the operation in a new kind of sentence (`lose` right in 0.65 of sentences, `times` 0.56); effects, state,
  merging, order independence and pack removal behave as before, and definedness and conditions matter most there (0.031 and 0.188 without). Words alone score the same (0.362): the frozen base does not supply the breadth.
  **Finding 1 in the table above is therefore scoped to wording of the training packs' kind.**
- **Breadth is not repaired by merging further learners (SEM-007, [sem-007.md](sem-007.md)).** Three second-generation learners trained on deliberately varied sentences, merged in without refitting: 0.425 on a fresh hard set S5
  against 0.394 for the original four (mark of +0.10 failed); one learner per pack fitted on half of each generation does better (0.494), and the merged library loses 0.03 to 0.06 on the plain sets.
  Merging holds for different operations; two separately fitted documents for the same operation are not calibrated against each other.

- **Pre-training's contribution to semantic acquisition is small and not robust.** On S the embeddings add 0.05 to 0.08 over words and over the shuffled control at every training size. On S2 the gain exists only at
  5 and 10 examples and is within the spread of seeds; at 50, words alone is ahead (0.875 against 0.856). The primary arm (emb+words) was a development choice that S2 does not support.
- **Contextual states never beat input embeddings** (semantic track), and no checkpoint ordering shows in grounding. The attention-read block that distinguishes FR, g3C and H2xL scores at shuffled level alone.
- **SEM-004's arbitration.** The rule chosen on S for one-operation documents scored 0.606 on S2; the plain rule it replaced scored 0.806. The effects are right; choosing among many small documents is unsolved.
- **SEM-005** (an acquired entity recogniser confining binding): as a gate it loses every story with the one name it rejects; as a penalty it adds nothing over the beam. Development only.
- **ADDRESS-002 on fresh formulas:** 11 of 18. An always-invertible top step with a non-leaf argument (d5a 0 of 3) and a top step with two two-call arguments (e5a 0 of 3) are outside the mechanism. Two fresh runs
  returned a wrong program (57 and 58 of 60 held-out inputs: training draws cannot tell SUB from absdiff). Loops and conditions: 1 of 6, no better than the full library, one seed.
- **The direct grounding learner on the semantic stories:** 0.186 to 0.248 inside its own expression space (129 of 160), 0.150 to 0.200 over all, against 0.907 / 0.912. Different supervision and a smaller hypothesis
  space: a system comparison, not a controlled one.
- **Greedy as SEM-002's primary reader** was the wrong freeze: chosen because the beam added 0.006 on S; on S2 the beam adds 0.056.
- **Remaining semantic failures on S2:** `gain` read as `more` (13 sentences: a role bound to a token that is no person), `lose` unread in unusual constructions (10), pronoun stories 0.824 against 0.923.

## What was supplied (semantic track)

Tokens and which are numbers; ADD and SUB; the state store with non-negative counts; the operation interface (at most two person roles, one number); the term space, and for D the four capability names as extra
term operations; the background sentences; the reference convention in the briefs (matching gender, then most recent: results on pronouns and unseen names are scoped to it); in SEM-001/002 which examples form one
operation and the state before and after each sentence (removed in SEM-003 and, except for a seed, SEM-004); in SEM-004 the order of lessons. All story authors are Claude models briefed by the learner's author.

## Computation: learned, supplied, verified

- Labels now exist and are enforced in `mid/exec_modes.py`: `supplied` (engine primitives), `acquired` (I/O-acquired program run by the engine inside its own contract), `verified` (Lean-proved identity used
  as acceleration), `unverified-native`. The semantic runs and GROUND round 2's second table use supplied then acquired only.
- GROUND round 2 under acquired-only execution: 0.567 / 0.508 two-operation (native: 0.583 / 0.508); 56 calls refused.
- A Lean proof for the grounding multiplication's identity was added (`tables/exec001/GroundMul.lean`); the 2026-12-02 proofs cover other programs.
- The graph synthesiser for loops and branches is untouched.

## Rust qualification ([qualify-2026-12-06.md](qualify-2026-12-06.md))

Workspace tests 298 passed, 4 long runs ignored; clippy and fmt clean. Term synthesis parity 76 of 76 rows; selection 72 of 72 rerun (seeds 3 and 4, 48 rows, not rerun: time bound; `stages` rows not rerun).
Open: MOD semantics (engine Euclidean; Z3 and Lean references refuse negative dividends); `select` clamps `probes` 0 to 1 silently and gives one `None` for three refusals; `partial` and `observe` lack direct tests.

## What warrants promotion into Rust (none done; all need agreement)

1. **Behaviour rows and sub-goal refutation** as a `qlm-synth` stage (ADDRESS-002): the part of dynamic addressing that worked. Not its ordering or its selector fallback.
2. **Effect search with a latent role assignment** and the either-assignment preference, as a use of the term stage with named slots; **conditions and definedness** as part of an operation's contract.
   Only after a decision that the semantic learner should be ported: the instruction was to wait for independent evaluation, which now exists on two sets, with the limits above.
3. **Execution-mode accounting** in the engine's executor report, so a harness cannot substitute native arithmetic unlabelled.
4. Not: binding and recognition fits (plain penalised log-linear fits in numpy), the beam as written, SEM-004's arbitration.

## Decisions waiting for the user

1. **G4.** The stopping rule's condition is formally met (frozen learner named beforehand, five seeds, fresh set F). It was not opened: the gain is mostly training data, F's brief is E's with one paragraph changed
   and its labels are unaudited, and opening is one-shot. Open it now with the round-2 learner under acquired-only execution, or audit F first.
2. **Encoding of fractions and terms** for the corpus session's v0.2 tasks (37 marked not expressible). Proposal on the table: a fraction as two registers, a term as a tagged prefix array in memory.
3. **Whether to port** items 1 to 3 above, and whether the semantic track continues in Python.
4. **MOD** definition between engine and references (open since 2026-12-03).

## Next experiments, in the order I would run them

0. Breadth of wording before anything else (S4): several authors per operation, acquisition from stories with answers at scale (SEM-004 needs no sentence labels), roles filled from state when a sentence omits them.
1. Semantic: multiple kinds of thing and two numbers per sentence; restated counts (which the acquired conditions would wrongly refuse); stories by a non-Claude author. A fresh set is needed: S and S2 are spent.
2. Arbitration among many one-operation documents (SEM-004), with a calibration that does not need the other documents' data.
3. ADDRESS-002's two shapes outside the mechanism; held-out draws that separate SUB from absdiff.
4. Semantic operations whose effects are loops (acquired through the graph synthesiser), to join the two tracks beyond straight-line calls.

## From the corpus session (its own repository; not verified here)

MID-CURRICULUM-002 reports a ready selection benchmark: 87 generated two-capability tasks, 60 exact with the two right operations offered, 31 with all 33 (an unranked library cancels its own benefit).
It would be a natural next test for ADDRESS-002's mechanism. Report: `training-corpus/reports/2026-12-06-overnight.md`.

## Documents

[sem-001.md](sem-001.md), [sem-002.md](sem-002.md), [sem-003-004.md](sem-003-004.md) (with SEM-005), [address-002.md](address-002.md), [ground-001-round2.md](ground-001-round2.md),
[ground-repr-001.md](ground-repr-001.md), [exec-limits-001.md](exec-limits-001.md), [qualify-2026-12-06.md](qualify-2026-12-06.md); protocols beside them.
The corpus session's MID-CURRICULUM-001 is in its own repository (`training-corpus/experiments/curriculum001`) and is not summarised here.
