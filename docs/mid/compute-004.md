# MID-COMPUTE-004: acquiring programs from input/output examples alone (2026-12-02, pilot)

**Status: PILOT.** One seed per task, protocol written alongside the run. Code:
`mid/compute004.py`. No neural network, no gradient, no teacher traces.

## Question

Can a program for the exact machine be acquired when the learner sees only inputs and correct
outputs: no instruction sequence, no trace, no task-specific skeleton? That means discovering the
operations, the register bindings, the repetition and the termination test.

## What is searched

The candidate language is the same for every task. A program is a graph of k nodes:

- **Nodes.** Node i executes one instruction, `dst := OP(a, b)` or `dst := M[a]`, then compares one
  pair of registers (< = >).
- **Moves.** A 3-cell table sends it to a node or to HALT. Execution starts at node 0.
- **Control.** Loops are cycles, branches are tables with different targets, and termination is a
  cell pointing at HALT. None of these is a supplied construct.
- **Engine form.** This is the rule form of the engine's `qlm-rule` executor: node i's table cell
  is the rule `IF after_i [p REL q] THEN <next instruction> GOTO after_next`.

**Supplied per task (the interface).**
- which of the 3 data registers hold the inputs (the rest start at 0);
- that the answer is read from R0;
- the memory contents (list tasks);
- the operation set;
- the constants 0 and 1 as operands.

**Search.**
- An SMT solver (z3, bit-vectors) is the search engine over the program's choice variables, with
  every example's execution unrolled for T = 4·size + 6 steps (a generic linear bound).
- Fewest nodes first (k = 1…4, an Occam preference), with 300 s per k.
- **Counterexample-guided.** Synthesise from 4 small examples of distinct sizes. Run the candidate
  exactly (Python big integers) on 90 more inputs. Add the smallest failing input and repeat, up to
  10 rounds.
- **Synthesis-time validity.** Values must stay far from bit-vector overflow on the synthesis
  examples. QUOT and MOD need a non-negative dividend and positive divisor, and LOAD needs an
  in-range address.
- **Symmetry breaking only.** Commutative operands are ordered, and nodes are numbered in order of
  discovery.

## Results

Exact answer with a correct halt on 20 inputs per size, far outside the training sizes
(`tables/overnight/c004-*.json`):

| task (operations) | trained on | solved | nodes | examples used | solver s | tested at | exact |
|---|---|---|---|---|---|---|---|
| **multiplication from ADD/SUB** | n ≤ 3 | yes | 2 | 4 | 83.5 | n = 100; 1,000 | 1.00; 1.00 |
| list sum (ADD/SUB, LOAD) | length ≤ 3 | yes | 3 | 6 | 276.8 | 100; 1,000 | 1.00; 1.00 |
| pointer chasing (LOAD) | ≤ 3 hops | yes | 3 | 12 | 313.5 | 100 hops | 1.00 |
| **list maximum** (branching) | length ≤ 3 | yes | 3 | 5 | 110.2 | length 100 | 1.00 |
| **GCD** (ADD/SUB/MOD) | a, b ≤ 12 | yes | 3 | 8 | 778.1 | 10^6; 10^12 | 1.00; 0.95* |
| 3a + b + 1 (ADD/SUB/MUL) | ≤ 5 | yes | 4 | 5 | 807.4 | 10^6 | 1.00 |
| a + b + 1; 2a − b (ADD/SUB) | ≤ 5 | yes | 2; 2 | 4; 4 | 1.8; 4.0 | 10^6 | 1.00; 1.00 |
| factorial (ADD/SUB/MUL) | n ≤ 4 | **no** | | | 929 | | |
| power (ADD/SUB/MUL) | e ≤ 4 | **no** | | | 1,067 | | |

\* One budget exhaustion. The discovered GCD takes 2,070 steps on (757937294475, 162249562369)
against a budget of 1,324, and returns the correct 1 when allowed to finish. It is correct on all
3,481 pairs from 1 to 59.

**Acquired programs, verbatim:**

```
multiplication   n0: R1 := R1 − 1;        if R1 < 0: HALT, else n1
                 n1: R0 := R0 + R2;       if R1 = 0: HALT, else n0
list maximum     n0: R0 := R1;            then n1
                 n1: R2 := R2 − 1;        if R2 < 0: HALT, else n2
                 n2: R1 := M[R2];         if R0 ≤ R1: n0, else n1
GCD              n0: R0 := R2;            then n1
                 n1: R1 := R1 mod R2;     then n2
                 n2: R2 := R2 − R1;       if R0 ≤ R2: HALT, else n0
```

1. **Loops, termination and a data-dependent branch were acquired from input/output alone.** This
   held for 8 of 10 tasks, from 4–12 examples. Every acquired loop generalises exactly to inputs
   100–10^12 times larger than any example.
2. **The discovered algorithms are not the teachers'.**
   - List sum and maximum traverse the list backwards.
   - Maximum copies on ≤, which handles the "equal" case that defeated the trace learner of
     MID-COMPUTE-001.
   - GCD is a correct remainder-and-subtract hybrid rather than Euclid's swap, and slower on some
     inputs.
3. **Where it fails, the cause is the search engine's cost, not the examples.** Factorial and power
   need the MUL primitive. Bit-blasting a multiplier over a 22-step unrolling makes every k = 2–4
   query hit the 300 s limit once a counterexample is added. Both find over-fitted 2–4 node
   programs early, which the counterexamples then refute.

## Formal verification of one acquired program

`mid/lean/MulByAdd.lean`:
- **What it does.** It transcribes the acquired multiplication program node for node. This was
  checked against its raw encoding `[['SUB',1,1,4,1,3,[2,1,1]], ['ADD',0,0,2,1,3,[0,2,0]]]`, where
  register 3 is the constant 0 and register 4 the constant 1.
- **The theorem, in core Lean 4.36 with no `sorry`:** from R0 = r0, R1 = n and R2 = k it halts
  with R0 = r0 + n·k, for every natural n, every integer k and every step budget ≥ 2n + 1. From
  the task's start (R0 = 0) it therefore computes n·k.
- **Strength of the claim.** This is a proof for all inputs, stronger than the 20 sampled tests,
  and its domain (any integer k) is wider than the task's (k in 1–9). It covers this one program
  only. The other acquired programs are tested, not proved.

## Supplied versus learned

| supplied | learned |
|---|---|
| the machine (ALU, registers, memory) | operations, operands and destinations |
| the program language (k-node graphs) | the loop structure (cycles) |
| the interface (input and output registers, operation set) | termination tests |
| the step bound T and the example generator | branches |
| the search engine (z3) | the number of nodes (by Occam) |
| the Occam order | |
| the oracle (input/output) | |

## Caveats

- **One seed per task, a pilot.**
- **The solver is a supplied, generic search engine.** It is fast enough at k ≤ 3 without MUL. It
  doesn't scale to larger programs or wide multipliers as configured. That is why MID-COMPUTE-006
  (reuse) and MID-COMPUTE-007 (abstractions) matter.
- **"Exact on 20 inputs at size N" is empirical.**
- **These are not shown equivalent to the reference functions.** A proof (for example in Lean) is a
  separate step.
- **Correct answers through incorrect traces cannot occur at test.** Every test checks only final
  answers of programs that halted.

## Reproduce

```sh
C004_SEEDS=0 python3 mid/compute004.py OUT.json mul_by_add fact pow gcd
C004_SEEDS=0 python3 mid/compute004.py OUT.json expr sum hop max
C004_SEEDS=0 python3 mid/compute004.py OUT.json inc_sum double_diff
```
