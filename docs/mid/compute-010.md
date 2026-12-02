# MID-COMPUTE-010: reusing an acquired program as spliced structure (2026-12-02, negative)

**Status: NEGATIVE at the tested budget.** Engine: `qlm-synth::library` and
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
