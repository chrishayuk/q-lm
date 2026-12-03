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
