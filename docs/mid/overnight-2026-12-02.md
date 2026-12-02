# Overnight mid-training run, 2026-12-02 (00:58Z to 05:58Z): computational acquisition, generalisation and reuse

Autonomous session (esoteric-35), run alongside the pre-training session esoteric-f0 and its
helper agents, with an agreed split of files and CPU. **Every result here is a PILOT:** 1–5 seeds,
protocols written alongside the runs, no sealed confirmation sets. Nothing in the primary path
uses a neural network or backpropagation. Learning is counting, search (including an SMT solver
used as a generic search engine) and refinement against counterexamples. The running log is
[overnight-2026-12-02-log.md](overnight-2026-12-02-log.md).

## Executive summary

1. **Programs were acquired from input/output examples alone, with no traces and no skeleton
   (COMPUTE-004).**
   - 8 of 10 tasks solved: multiplication from addition, list sum, pointer chasing, list maximum
     (with a data-dependent branch), GCD, and three straight-line functions.
   - 2–4 nodes from 4–12 examples. Exact on inputs 100–10^12 times larger than any example.
   - The discovered algorithms are not the teachers': backwards list traversal, maximum by "copy if
     ≤" (which handles the equal case that defeated the trace learner), and a correct
     remainder-and-subtract GCD.
   - Factorial and power, which need the MUL primitive, were not solved: multiplier bit-blasting
     makes every query time out.
2. **Acquired computation made later acquisition cheaper (COMPUTE-007).**
   - Counting normalised nodes across the acquired programs found exactly one structure shared by
     more than one task: "x := x − 1; if x < 0: HALT", in 3 of them. It was never named or supplied.
   - Requiring it in the search for unseen tasks:
     - triangular numbers: 4–20× faster, 3/3 seeds;
     - 2^n: solved where the plain search failed, or 8× faster;
     - n²: no consistent effect.
   - A matched control pattern never helps.
3. **Library reuse as black-box calls was inconclusive (COMPUTE-006).**
   - Calls to acquired programs, as uninterpreted functions inside the solver search, made each
     query 10–100× slower.
   - Power without MUL wasn't acquired from primitives. With the relevant library, a 3-node
     candidate consistent with 9 examples appeared after 1,841 s, but the night's limit cut off
     validation. The irrelevant library hit its refinement limit.
   - No reuse benefit is established by this route. Reuse through mined structure (point 2)
     worked; reuse through black-box calls did not, at this scale.
   - Also: the acquired multiplication program is **proved correct in Lean for all inputs**
     (`mid/lean/MulByAdd.lean`).
4. **Roles are bound by relational matching, not by register identity (COMPUTE-005).**
   - Acquired programs fail on permuted register layouts (direct 0.03–0.26).
   - Searching the register bijections against 1–6 input/output examples (median 1) restores 1.00
     on all 35 layouts, with extrapolation exact.
   - That costs under a second, against 2–807 solver-seconds to relearn.
5. **Unseen cases are generalised with competing hypotheses and discriminating queries
   (COMPUTE-003).**
   - One targeted oracle answer resolves a missing "equal" case (count ≥ and count >, 1.00 at
     length 100). Random queries need 20.2 and 7.8 on the natural input domain.
   - Merging indiscriminately is wrong where it matters.
   - Verification turns a shared, confident error into abstention.
   - Refinement cannot invent an action that was never observed.
6. **Better evidence removes coincidental rules (COMPUTE-002, start of the night).** Varying unused
   registers in the fitting traces took the learned rules from 0.00–0.07 to 1.00 on counterfactual
   states, with the learner unchanged.
7. **The engine's open limitation is closed.**
   - The trace-memory bound is now enforced (`qlm-step`, `Budget.trace_bits`), with 52 tests
     passing, on branch `engine/trace-bound`, stacked on PR #10.
   - PR #10 is still unmerged (merge permission). Its qualified head is 33cd2e2.

## Hypotheses

| hypothesis | verdict (pilot) |
|---|---|
| Executable programs with loops, termination and branching can be acquired from input/output alone | **supported**, 8/10 tasks |
| Acquired programs generalise far beyond training sizes | **supported**: every solved loop exact at 100–10^12 |
| Search cost, not evidence, limits I/O acquisition here | **supported**: MUL tasks time out with over-fitted candidates refuted |
| Structure recurring across acquired programs can be found by counting | **supported**: one cross-task pattern in 3 of 9 programs |
| Reusing it makes acquiring unseen programs cheaper | **supported for 2 of 3 tasks**, not for n²; control never helps |
| A library of acquired programs (black-box calls) lets a harder program be acquired | **unresolved**: arms did not finish; calls are 10–100× costlier per query |
| Acquired programs are tied to physical registers | **supported**: direct 0.03–0.26 |
| Roles can be re-bound by relational matching | **supported**: 35/35 layouts from 1–6 examples |
| Targeted counterexamples beat random examples | **supported where the informative case is rare** (1 against 20.2 / 7.8) |
| Indiscriminate merging of unobserved cases is safe | **rejected**: count > wrong at 0.18 |
| Discrimination alone detects all errors | **rejected**: a shared error needs verification |

## Supplied versus learned (whole night)

| supplied | learned |
|---|---|
| the exact machine (ALU, registers, memory) | which operations, operands and destinations |
| the program language (k-node graphs = qlm-rule rules) | loops (cycles) and termination tests |
| task interfaces (input and output registers, operation sets) | data-dependent branches |
| constants 0 and 1 | the number of nodes (Occam) |
| example generators and an input/output oracle (counted) | register roles for new layouts (rebinding) |
| the step bound T = 4·size + 6 | which unobserved case to fill (active queries) |
| the search engine (z3, used generically) | the recurring abstraction (counting) |
| the Occam order and the verification count | |

## Resource costs

- **CPU:** at most 2 cores at nice 10 throughout, every job bounded with `perl alarm`. No GPU or
  MLX. Peak memory well under 4 GB.
- **Acquisition cost per task** (solver seconds on a shared machine with load average ~40, varying
  about 2×):

  | task | solver seconds |
  |---|---|
  | a + b + 1 | 1.8 |
  | 2a − b | 4.0 |
  | multiplication | 83.5 |
  | list maximum | 110.2 |
  | list sum | 276.8 |
  | pointer chasing | 313.5 |
  | GCD | 778.1 |
  | 3a + b + 1 | 807.4 |

- **Execution:** acquired programs run in milliseconds. Re-binding takes under 1 s.

## Remaining limitations

- **Pilots only.** Few seeds, protocols written alongside, no sealed confirmations.
- **The solver doesn't scale.** k ≤ 3 is routine. k = 4 and wide multipliers time out. The
  library approach needs probing to avoid lazy-refinement divergence.
- **Abstractions are search constraints, not yet stored callable subgraphs.** The learner doesn't
  yet decide when one applies (n²).
- **Task interfaces are supplied:** which registers hold inputs and outputs, and the operation set.
- **Program text is untranslated.** Acquired programs haven't yet been exported to the Rust
  qlm-rule engine. The format matches, but the parity run was done only for MID-COMPUTE-001's
  rules.
- **Formal proofs cover one program only.** The multiplication program is proved; the other
  acquired programs are tested, not proved.
- **Not done:**
  - ENGINE-GRAPH-001: `qlm-graph` is the language working graph, and computational edges belong in
    the store and step crates. Design notes only.
  - The TinyStories–compute bridge.
  - Lean verification of any acquired program.
  - An external benchmark.

## Engine status

| item | state |
|---|---|
| PR #10 (qlm-alu, qlm-store, qlm-step, qlm-rule) | qualified at 33cd2e2, unmerged; permission blocked merging, so you need to merge it |
| `engine/trace-bound` (cef8674) | the enforced trace bound, stacked on #10, pushed, no PR opened |
| architecture check | `tools/check_arch.py` reports no neural dependencies |

## Recommended next experiments

1. **Make reuse first-class.** Store mined abstractions as callable subgraphs, not constraints. Let
   the learner try them before primitives, measuring storage as well as search cost (COMPUTE-006/007
   joined).
2. **Decide when an abstraction applies.** Try with and without it in parallel and keep the cheaper
   result, or rank abstractions by how often they occur.
3. **Search engine.** A portfolio (z3 with a smaller width, enumeration with observational
   equivalence for straight-line segments) for k = 4 and the MUL tasks. Also acquire multiplication
   first and reuse it, which COMPUTE-006 tests.
4. **Export acquired programs to qlm-rule and run them in Rust** (parity for I/O-acquired programs).
5. **Formal verification.** Done for the 2-node multiplication (Lean, all inputs). Extend it to
   the list programs and GCD, with an automatic transcription from the raw program, so no hand step
   can mistranscribe.
6. **Sealed confirmation** of COMPUTE-004/007 with fresh seeds and tasks fixed in advance.

## Files

- **Reports:** `compute-002.md`, `compute-003.md`, `compute-004.md`, `compute-005.md`,
  `compute-006.md`, `compute-007.md`.
- **Tables:** `tables/overnight/`.
- **Code:** `mid/compute002.py` to `mid/compute007.py`. Everything is reproducible from the commands
  in each report.
