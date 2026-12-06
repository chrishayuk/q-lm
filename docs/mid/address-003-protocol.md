# MID-ADDRESS-003: ADDRESS-002's mechanism on the corpus session's selection benchmark (protocol, 2026-12-06)

Written and committed before the dynamic arm, or any static selection arm, was run on a benchmark task. What had been run by then: the benchmark's own four
arms again with its own harness (still running when this was written; 68 of 348 cells done, all of arm A), the defining composition of every task
scored as a ceiling, and one toy task outside both sets below to check that the adapter runs. Adapter `mid/address003.py`; mechanism `mid/address002.py`,
sha256 `e344c98f81e0d6ac3ffd2fc5d73c60a5009d2d74aaf84c0c0fdd168b6f138ab7`, the file frozen for ADDRESS-002 at 00:52Z, imported and not edited.

## Part 1. What the benchmark is (verified by reading and by rerun; corpus repository at a51fa07, read only)

- **Tasks.** `training-corpus/midtrain/midcorpus/composites2.py: generated()`: every (outer, inner) pair from fixed pools (7 binary, 4 unary) in four shapes,
  `f(g(a,b),c)`, `monus(a, g(b,c))`, `u(g(a,b))`, `f(u(a),b)`, keeping one name per distinct function on a small grid: 109 tasks, of which the 87 without
  `gcd` (never acquired) were run. No random choice, no seed in the task list; the generator was committed (a2be1ca, 00:58Z) before MID-CURRICULUM-002's protocol
  (650dedf, 01:11Z) and results (1906216, 03:34Z). Nothing in the list was chosen against a synthesiser's result. **Every task is exactly two applications.**
- **Examples.** Corpus v0.2-dev, seed 0 (generator sha256 8669e07c…, `learner/train.jsonl` 8356fc72…): inputs uniform 0 to 6 for training and interpolation,
  0 to 30 for extrapolation; 64 / 32 / 32 examples for three inputs, 33 / 16 / 32 for two (duplicates removed by the corpus).
- **Library.** 33 programs acquired in MID-CURRICULUM-001 from corpus examples (its `runs/main.json`, sha256 9b743beae843b267…), each qualified on its own
  training and interpolation examples. Two of the 33 have the same engine identity (`logic.xor`, `logic.not_equal`); one calls an earlier acquired program.
- **Scoring.** `found_exact`: the returned program right on every training, interpolation and extrapolation example, by the corpus harness's own Python executor
  (`curriculum001/run.py: execute`), under the caller's step allowance (64 + 16 x input size) and each call's contract (6 + 4 x |arguments|, at most 16,384).
  Exactness on finite examples; no proof.
- **Execution mode.** `supplied` ADD and SUB (and the three-way branch) plus `acquired` programs run inside their contracts, in the engine during search and in the
  independent executor for scoring. No reference function, no `verified` identity and **no native arithmetic** is used for any operation: the reference functions
  appear only in the corpus generator, to write the examples' answers.
- **Engine and budgets of the reported arms.** `qlm-synth-stages-caedca2` (sha256 c6222ff0…, byte-identical to q-lm's copy), **graph search only** (the request has no
  `terms` field, so the term stage is off), at most 4 nodes, 2,000,000 expansions and 2x10^9 steps **per query**, up to 30 rounds, and a 20 s wall-clock guard.
  There is no total budget; the largest total any cell spent is 13.4M expansions. The guard ended 0 / 7 / 20 / 26 cells of the four arms on a machine at load
  about 120, so the larger-library arms were cut by time more than the others.
- **Ceiling.** The defining composition built from the 33 library programs is exact on **87 of 87** tasks under this scoring (`tables/address003/reference-b.json`),
  so no task is out of reach through the contracts.
- **Weaknesses as a selection benchmark, known before the run.**
  1. 33 of 87 are found with no capability offered and 20 of the 60 found with the right two need neither: a branch on ADD and SUB reaches max, min, monus,
     successor and double. The informative tasks are the 28 found with the right two and not with none.
  2. Two applications only. ADDRESS-001's static pair rule was built for exactly this depth; ADDRESS-002's backward steps are for three to five. In the dynamic arm
     every two-application term with one inner application is in the forward table F2, so **on these tasks it can succeed without forming a single sub-goal**.
     Set B can show whether the forward tables and the returned programs survive an independent library and independent examples, and what they cost; it
     **cannot show anything about state-dependent addressing at three to five calls**.
  3. The benchmark's result (a library of 33 cancels its own benefit) is for the graph search without the term stage. ADDRESS-002's arms use the term stage, which
     enumerates two-application terms over 33 operations in well under a million expansions (the toy below: 0.73M at three applications). The static `full` arm is
     therefore expected to solve most of set B, leaving little for any selector to add.
  4. Overlap with ADDRESS-002's formulas: none as tasks (those have three to five applications and other operations: hop, rem); sub-terms such as tri(max(a,b))
     occur in both. Nothing in ADDRESS-002 was tuned on corpus tasks.
- **Reproduction** of the four reported arms (33 / 60 / 45 / 31) with the corpus's own harness and settings, output outside its repository: reported in the results,
  with the cells that end on the wall clock, since the machine is at load 7 now and was at 120 then.

## Part 2. What is run

**Sets.**
- **B:** the 87 benchmark tasks, their corpus examples.
- **X (added here because of weakness 2):** 24 deeper composites generated by a seeded rule from the benchmark's own pools (`gcd` left out), four per template:
  x3a `f(g(a,b),u(c))`, x3b `u(f(g(a,b),c))`, x4a `f(u(g(a,b)),v(c))`, x4b `f(g(a,b),h(u(c),a))`, x5a `f(u(g(a,b)),h(v(c),a))`, x5b `u(f(g(a,b),h(v(c),b)))`
  (3, 3, 4, 4, 5, 5 applications). Operations drawn by the corpus's Rng, label `address003/X/<template>`; inputs as the corpus draws them (0 to 6; extrapolation 0 to 30
  with one above 6); 64 / 32 / 32 examples. A draw is kept unless its training outputs take fewer than four values, its function was kept before, or its defining
  composition of library programs is not exact under the scorer (1 of 25 draws was dropped, for the last reason). The reference functions write the answers, as in
  the corpus. `tables/address003/set-x.json`, sha256 72778b4b754901a6…. **Nothing was run on X except that ceiling; the 24 were not picked or pruned by
  hand** (several have weakly informative targets, e.g. x3a1 is 0 on most draws: kept).
  X is generated by the ADDRESS author from the corpus's pools, so it is independent of ADDRESS-002's development in library, examples and operation set, but not in authorship.

**Library on offer:** all 33, in an order shuffled per task (seed 330; ties follow it, the same in every arm). One seed: the examples are the corpus's and fixed.

**Arms**, one budget each:

| arm | what is offered |
|---|---|
| none | no capability |
| relevant | the task's defining capabilities (oracle) |
| full | all 33, no selection |
| pair4 | the four best by ADDRESS-001's static native pair rule (8 probes) |
| widen | pair ranking, k = 4, 8, 16, 32 in turn, selection charged once, a quarter of the remaining budget per stage, unused parts carried forward |
| **dyn** | `address002.Dyn` on all training examples: the derivation if one is completed; otherwise its four capabilities to the native search with what is left |

Every native search is ADDRESS-002's hybrid request (term stage to five applications with a third of the budget, then the unchanged graph search, 4 nodes, frame of the
benchmark: inputs, the answer and two more registers). The hybrid is used for every arm because many benchmark tasks need a branch and no capability.
The graph synthesiser is not modified. Strategy constants are ADDRESS-002's: DOM_CAP 256, three backward steps, k = 4, no new round after two thirds of the expansions.

**Budget (one total per run, everything charged as in ADDRESS-002):** 12,000,000 expansions, 10^10 logical steps, 3,000,000 stored terms. The benchmark's arms had no
total; 12M is six of its per-query limits and near the largest total any of its cells spent (13.4M). Native searches also 600 s and the Python prototype 900 s, as
guards that are reported whenever they bind; expansions and steps are what is compared. Because a term stage is added, these arms are **not** the benchmark's arms
under another name: the benchmark's own arms are reported from the reproduction, beside these.

**Adaptation (adapter only, no tuning on the benchmark):** tasks, examples, library and scorer read from the corpus harness; a term-to-program builder for any number
of inputs; `forward` or `derived` recorded for each dynamic success (was the target in the forward tables, or reached through a sub-goal). The toy used to check the
adapter, `|a-b| * (a<c)`, is in neither set.

## Marks (fixed now)

Exact = the benchmark's `found_exact`.
1. **B, primary:** `dyn` reaches at least 80% of the `relevant` oracle's exact count.
2. **B:** `dyn` is above `full`, `widen` and `pair4`. Stated now: if `full` solves nearly all of B, this mark fails by a tie and the finding is that the benchmark, with the
   term stage on, does not separate selection rules.
3. **X, primary for the mechanism:** `dyn` reaches at least 80% of the oracle's exact count, over all 24 and reported at 3, 4 and 5 applications.
4. **X:** `dyn` is above `full`, `widen` and `pair4`.
5. **Wrong programs** (found, fitting what the search saw, wrong on any training, interpolation or extrapolation example under the scorer; "exact on interpolation, wrong on
   extrapolation" counted among them and shown apart) are reported per arm and never counted as successes. No mark; ADDRESS-002 had 2 of 18 on its fresh formulas.
Also reported: forward against derived successes; recall of the defining capabilities; expansions and steps; every guard that binds; the reproduction of the benchmark's arms.

## Order and stopping

B (all arms) first, then X (all arms). One run of each. If time runs out, what is dropped is dropped for every arm alike, tasks from the end of X.
Bound: about 2.5 hours for the whole track; at most 3 processes, nice, single-threaded.
