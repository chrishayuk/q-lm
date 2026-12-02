# MID-COMPUTE-008: hierarchical acquisition by structural composition (2026-12-02, pilot)

**Status: PILOT, NEGATIVE at this budget.** Code: `mid/compute008.py`. No neural network, no
gradient. Learning is MID-COMPUTE-004's search (z3 over program choice variables, Occam order,
counterexample rounds).

## Question

Can a harder program be acquired by splicing a previously acquired program's graph into the
search? The alternative is calling it as an opaque function (MID-COMPUTE-006), where uninterpreted
calls made every query 10–100× slower.

**Targets:**
- factorial and power, with ADD and SUB only (no MUL), D = 4 data registers;
- training sizes n ≤ 4 and e ≤ 3 (b ≤ 3).

## Mechanism

- **The candidate program:** k − L free nodes (as in MID-COMPUTE-004) plus one copy of an acquired
  L-node graph, read from the results file (no hand-written code).
- **What the solver chooses, constrained only by the examples:**
  - the copy's register roles (an injective re-binding, as in MID-COMPUTE-005, but searched);
  - where its HALT exits go;
  - where it is entered.
- **What the solver is not told:** what the subgraph computes.
- **Library and control:**
  - compose: the acquired multiplication (2 nodes);
  - control: the acquired triangular-number program, also a 2-node loop with an exit.
- **Step bound:** these programs take time proportional to their output, so a work size of input
  size + |output| feeds MID-COMPUTE-004's linear bound.

## Results

### Representability

The composed space contains exact programs. A 4 + 2-node power program and a 4 + 2-node factorial
program are each assembled from 4 free nodes plus the acquired multiplication graph, re-bound so
the counter is R3, the accumulator R0 and the multiplicand R1.

- Both are exact on 50/50 inputs at each of sizes 3, 7 and 10.
- They were written by hand only to check that the space can express the targets. The learner
  never sees them.
- So failure below is search cost, not representation.

### Acquisition (seed 0)

| target | arm | outcome | solver s | query log |
|---|---|---|---|---|
| power | compose | **unsolved** | 1,837 | k = 3: refuted twice, then unsat; k = 4: sat on 6 examples (refuted), then **timeout** at 7 examples; k = 5 and k = 6: **timeout** (600 s each) |
| factorial | compose | **unsolved** | 1,914 | k = 3: unsat on 4 examples; k = 4: sat on 4 examples after 98 s (refuted), then **timeout** at 5 examples; k = 5 and k = 6: **timeout** (600 s each) |
| power, factorial | control | not run (stopped: uninformative once compose failed) | | |

### Diagnostic: where the cost is

- The k = 6 composed query on power's 4 smallest examples (unrolled 10–22 steps) is **satisfiable
  in 3.5 s**. It returns an over-fitted program that fails 25 of 60 pool examples.
- So the solver handles the composed space itself easily. The timeouts start once
  counterexamples are added: they have larger outputs, so the bounded unrolling is longer.
  - Each query encodes every example's full execution.
  - A composed program's running time grows with its output (multiplication by repeated
    addition), so the encoding grows with the answer's magnitude, not the input's.

## Interpretation

- **Not shown:** hierarchical acquisition of factorial or power by composition, at this budget.
- **Shown:**
  - The composition mechanism works: splicing a re-bound acquired graph into the search is a
    handful of constraints, and the composed space contains exact solutions.
  - The bottleneck has moved. It is no longer the size of the program space (the k = 6 query is
    fast on short examples). It is the cost of encoding long executions of programs whose running
    time grows with their output.
- **Next:**
  - An abstraction should be used by the search as a summarised step (its input/output relation,
    known from its own acquisition and now proved in Lean for multiplication), not unrolled. That
    joins MID-COMPUTE-006 (calls) and 008 (structure): a call whose semantics are known exactly,
    rather than learned lazily.
  - A proved summary such as `mul_answer` (R0 := R0 + n·k when the counter is n ≥ 0) is exactly
    such a summary.
  - **Caution:** a summarised multiplication step is, to the solver, the MUL primitive. With MUL
    in the operation set, MID-COMPUTE-004's factorial and power also timed out, because of
    multiplier bit-blasting. So the summary route needs a different search engine, not only a
    different representation: enumeration with exact execution, or an arithmetic theory that
    handles multiplication by small values. That is the next engineering step, recommended
    overnight as well.
- **Note on the solver's symmetry breaking (found while writing the splice):**
  - In `compute004.synthesise`, the canonical-operand constraint loop reuses a loop variable left
    over from an earlier loop, so it constrains only the last node (and nothing when k = 1).
  - This removes less symmetry than intended. It cannot exclude a solution and doesn't affect any
    reported correctness.
  - It is left unchanged so that the reported runs stay reproducible.

## Supplied versus learned

| supplied | learned |
|---|---|
| the acquired multiplication graph (itself learned from I/O in MID-COMPUTE-004) | where to use it, its register roles, where it exits |
| the free-node language, D = 4, the step bound | the free nodes around it |
| the search engine (z3) and the Occam order | |

## Reproduce

```sh
C008_TASKS=pow_c python3 mid/compute008.py docs/mid/tables/overnight/c004-mul_by_add.json docs/mid/tables/overnight/compute007b.json OUT.json
```
