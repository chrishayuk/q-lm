# MID-COMPUTE-005: register roles by relational re-binding (2026-12-02, pilot)

**Status: PILOT.** Code: `mid/compute005.py`. No neural network, no gradient. The only search is
over register bijections.

## Question

The programs acquired from input/output examples in MID-COMPUTE-004 refer to physical
registers: inputs in R1 and R2, answer read from R0. Are they tied to that layout? If so, can
their roles be re-bound to a new layout from a few examples, without relearning and without being
told what any register is for (no "accumulator" or "counter" names)?

## Design

- **Layouts.** For each acquired program, the same task under every non-identity permutation of
  the 3 data registers: 5 layouts. Inputs are placed in other registers and the answer is read
  from another. This is a domain-preserving transformation.
- **direct:** the acquired program, unchanged.
- **rebind:** consider every bijection from the program's registers to the layout's registers (6).
  Ask for one input/output example of the new layout at a time, counted. Keep the bijections
  whose renamed program reproduces every example. Stop when one survives, or when all survivors
  agree on 300 probe inputs (agreement needs no oracle).
- **relearn (reference):** the program's own acquisition cost in MID-COMPUTE-004. The search
  there is symmetric in the registers, so relearning on a permuted layout costs about the same.
- **Tests.** 40 inputs at the validation size, plus the extrapolation sizes of MID-COMPUTE-004.

## Results

Mean over the 5 layouts per program (`tables/overnight/compute005.json`):

| acquired program | direct | rebind | examples asked | relearn (solver s / examples) |
|---|---|---|---|---|
| multiplication by addition | 0.26 | **1.00** | 1, 1, 2, 1, 3 | 83.5 / 4 |
| expr (3a + b + 1) | 0.03 | **1.00** | 1, 1, 1, 1, 1 | 807.4 / 5 |
| list sum | 0.06 | **1.00** | 3, 1, 2, 1, 2 | 276.8 / 6 |
| pointer chasing | 0.11 | **1.00** | 1, 1, 1, 2, 1 | 313.5 / 12 |
| list maximum | 0.10 | **1.00** | 1, 1, 6, 2, 2 | 110.2 / 5 |
| a + b + 1 | 0.20 | **1.00** | 1, 1, 1, 1, 1 | 1.8 / 4 |
| 2a − b | 0.06 | **1.00** | 1, 2, 2, 1, 1 | 4.0 / 4 |

1. **Acquired programs are tied to their register layout.**
   - Unchanged, they mostly fail (mean 0.03–0.26).
   - The exceptions are layouts that swap two inputs of a symmetric function, for example
     multiplication's n and k. There the direct score is 1.00 for that one layout.
2. **Roles can be re-bound from 1–6 examples (median 1), with no role names.**
   - The re-bound programs are exact on all 35 layouts.
   - They still extrapolate exactly: multiplication at n = 1,000, sum at 1,000 elements, 100 hops,
     expr at 10^6.
   - Re-binding takes under a second, against 2–807 solver-seconds and 4–12 examples to relearn.
3. **What this is and isn't.**
   - A program's register identities act as variables, and binding them by relational matching
     against examples transfers the computation.
   - This is search over 3! bijections. With many registers it would need structure; for example,
     bind the output first, then the inputs.

## Caveats

- **Pilot.** One acquired program per task (seed 0).
- **Data registers only.** Constants (0 and 1) are operands, not registers, so their placement is
  not permuted here.
- **"Agree on 300 probes" is empirical equivalence, not proof.**

## Reproduce

```sh
python3 mid/compute005.py C004_RESULTS.json [...] OUT.json
```
