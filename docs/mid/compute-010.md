# MID-COMPUTE-010: reusing an acquired program, spliced (2026-12-02, negative) and promoted (2026-12-03, positive)

**Status: splicing NEGATIVE at the tested budget; promotion to an operation POSITIVE
(development; last section).** Engine: `qlm-synth::library` and
`qlm-program::compose` (branch `compute/propagate`). Test: `crates/qlm-synth/tests/reuse.rs`,
ignored tests that record the result.

## Setup

- **Step 1:** acquire multiplication from product examples with ADD and SUB. Every time: the 2-node
  in-place program acc += counter × multiplicand, which leaves the counter at 0.
- **Step 2:** acquire power b^e and factorial n! with ADD and SUB only (4 data registers):
  - **with the library:** the acquired multiplication is offered as anonymous DATA, spliced under
    all 24 register bindings; its nodes don't count against the budget, and only its exits are
    chosen;
  - **without it:** the same tasks, as the control.
- **Budgets:** up to 4 free nodes, 300M expansions per query, the description-length prior.

## Result

| task | with library | without (control) |
|---|---|---|
| power | **not found** (1.38 billion expansions, 594 s) | not found (847M, 530 s) |
| factorial | not run (the test stopped at the power failure) | a 4-node program found on the pool (n ≤ 5) that fails at n = 6: over-fitted, and rejected by the exact test |

## Diagnosis

- **The block's shape doesn't fit the new task.** The acquired multiplication works in place: it
  adds into an accumulator and consumes its counter. Using it for power still needs 4 free nodes
  of scaffolding: initialise, count down, copy the accumulator into the counter, clear the
  accumulator.
- **The search space is still too large.** Splicing removed 2 of the 6 nodes of a from-primitives
  solution, but a 4-free-node search with 24 bindings per new node exceeds the budget.
- **This is the same lesson as MID-COMPUTE-006/008:** reuse at the level of structure the learner
  must wire around is not enough.

## Next: promote the acquired program to an operation

- **The idea:** the acquired graph becomes usable as one instruction, dst := L(a, b), whose meaning
  is defined by executing that graph. The graph stays data, and its provenance (acquired, from
  which examples) is kept. That is the "G1 → G2" promotion.
- **The cost:** power and factorial then need 3 nodes (initialise; count down and test; dst := L(acc,
  base)), which the native search handles in seconds. Execution is concrete, so none of the
  solver costs that defeated the call approach in MID-COMPUTE-006 apply.
- **What it needs:** a call node in the program graph, and exact execution of calls in
  `qlm-program`.

## Promotion to an operation (2026-12-03, positive, development)

**Built** (branch `compute/propagate`): call nodes in `qlm-program` (`graph::Operation`, `exec`), calls in
the `qlm-synth` search. The search is told nothing about what an operation computes. Same 4 data
registers, ADD and SUB only, same examples; multiplication is acquired first, then promoted.
Budgets per query: 100M expansions, 20 billion steps (work inside calls counted); a call is
limited to 6 + 4(|x| + |y|) steps, at most 2^18. One run each, one core at nice 10.

| task | promoted multiplication | irrelevant operation (acquired a + b + 1) |
|---|---|---|
| power | **3 nodes**, 37.6M expansions, 183 s, 9 examples; exact on b = 1..3, e = 5..9 | not found (202M expansions, 129 s) |
| factorial | **3 nodes**, 25.8M expansions, 97 s, 6 examples; exact on n = 6..9 | a 4-node program fitting n <= 5, fails at n = 6 |

Both programs found call the operation. The no-library control is the one above (300M expansions
per query; power not found, factorial over-fitted).

**Limits of the claim.**
- Minutes, not the seconds predicted above; power's last query used 18.4 of its 20 billion steps,
  most of them inside calls (multiplication by repeated addition).
- One choice of examples, not five seeds; the held-out inputs are small (up to 3^9 and 9!). The
  2^18 cap also bounds how far the promoted multiplication runs.
- The cap and step budget were added after the first run never finished, before any result was
  seen. Not a sealed confirmation.
- The irrelevant control ran out of expansions, not steps: its calls are cheaper.

**The first run (2026-12-02), discarded.** It ran for over 11 hours without a result. Steps inside
calls were not counted and a call's allowance grew with its arguments, so neither the expansion
budget nor cancellation bounded the work (diagnosed from the code; no stack was captured). The
20-minute alarm killed `cargo` but not the test binary; alarms now go on the binary itself.

**Next.** Five seeds; cheaper calls (memoised, for example); sealed confirmation together with
MID-COMPUTE-009.

## Five seeds: protocol (written 2026-12-03, before the run)

**Question.** Does the promotion result hold over five samplings of the examples? Script:
`mid/compute010.py`; engine: `qlm` main 02b0d17 (`qlm-synth`).

- **Per seed (0 to 4),** 30 draws, duplicates removed: the pool; the 4 smallest of distinct size start the
  search. Ranges: multiplication n 0..6, k 1..9; a + b + 1 with a, b 0..6; power b 1..4, e 0..4;
  factorial n 0..5. Factorial has at most 6 different inputs, so its seeds differ little beyond the
  multiplication they call.
- **Arms,** same examples and budgets: `promoted` (that seed's own acquired multiplication),
  `irrelevant` (that seed's own a + b + 1), `none`. ADD and SUB only, 4 data registers, up to 4
  nodes.
- **Budgets:** those of the development run (100M expansions and 20 billion steps per query; a call
  6 + 4(|x| + |y|) steps, at most 2^18), plus a 1,500 s wall-clock guard per acquisition,
  reported if reached.
- **Held out:** power b 1..4, e 5..9 (20 inputs); factorial n 6..9; scored by an executor in the script,
  independent of the engine.
- **Success** for a seed: the program is exact on every held-out input AND calls the operation.
  A task passes at 4 of 5 seeds or more, with both controls at 1 of 5 or fewer. Reported whichever
  way it goes, with budget exhaustion kept apart from "ruled out" and from "found but wrong".
- **Not sealed:** the tasks, the prior and the budgets come from the development run.

### Amendment 1 (2026-12-03, during the run, before any result was read)

The protocol above required a call for success in every arm. The `none` arm cannot call anything, so
its control would have been empty. Replaced by two measures (`mid/compute010_score.py`):

- **Task success:** exact on every held-out input, however the program works. The controls are judged on
  this: at most 1 of 5 each.
- **Reuse success** (promoted arm, at least 4 of 5): task success, and on some held-out input the
  program executes a call whose replacement by a no-op changes the answer. A call node that is
  never reached, or has no effect, does not count.
- **Qualification:** whether each promoted operation was exact on its own independent tests is reported. An
  operation that was not stays in the run, and its rows are marked.

**Disclosed, unchanged in this pilot:** step budgets and the choice of initial examples use the size of the
expected answer. That is information a learner would not have at inference time.

### Result (2026-12-03; `tables/compute010/seeds.json`; scored by `mid/compute010_score.py`, committed before any result was read)

**Factorial passes its mark. Power does not (2 of 5; the mark was 4).**

| task | promoted: task success | promoted: reuse success | irrelevant: task success | none: task success |
|---|---|---|---|---|
| power | **2/5** (the other 3 out of budget) | 2/5 | 0/5 (all out of budget) | 0/5 (all out of budget) |
| factorial | **5/5** | 5/5 | 0/5 (all found, all wrong on held-out n) | 0/5 (all found, all wrong) |

- **All 10 acquired operations** (multiplication and a + b + 1, 5 seeds each) were exact on their own
  independent tests. No wall-clock guard was reached.
- **Power, promoted:** seeds 0 and 3 found 3-node programs, exact on all 20 held-out inputs. Seeds
  1, 2 and 4 spent the 20 billion steps at 3 nodes (after 30 to 42 million expansions of 100 million)
  and the 100 million expansions at 4 nodes. Nothing was ruled out: the programs may lie beyond the
  budget. The development run's 18.4 of 20 billion steps was a warning of this.
- **The controls did not exhaust their search spaces either.** Their failures are "not within this
  budget" (power) or "over-fitted" (factorial: 4-node programs fitting n up to 5).
- **The arms spend different budgets.** The promoted arm runs out of steps first, the controls out
  of expansions, because its calls do the work.
- **Factorial's five seeds are nearly one experiment:** the pool is the same six inputs, and the search
  was identical (same expansions and steps) in all five promoted runs.
- **Timings** are approximate: the machine was loaded by other work.

**Reading.** Reuse of an acquired operation is established for factorial at this budget, on what is close to
one sample, and is not reliable for power. Most of the promoted arm's steps are spent inside calls, so
cheaper calls are the next thing to measure. The budget was not raised after the fact.

## Requirements for the sealed confirmation (draft)

1. **Budgets from the input, or fixed.** No use of the expected answer, in budgets, ordering or the choice
   of initial examples. A call is one caller step, so a budget linear in the input suffices for the
   promoted arm but not for a program that multiplies by repeated addition in its own loop. A
   fixed budget, the same in every arm, is the fair choice for the controls; its size is set on
   development tasks and then frozen.
2. **Qualified promotion.** A candidate becomes an operation only if exact on a qualification set drawn
   apart from its training pool and from every test; failures are recorded, not replaced.
3. **Task success and reuse success** reported separately, as in amendment 1.
4. **Fresh tests and generators,** hashed before the run, with the engine revision and the learner's prior
   frozen.
5. **Costs.** Marginal cost of the new task and total cost including the acquired operations.
