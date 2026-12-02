# MID-COMPUTE-002: rules that survive counterfactual register states (2026-12-02, pilot)

**Status: PILOT, EXPLORATORY.** The learner is the primary arm of [compute-001.md](compute-001.md),
unchanged (`mid/compute_rules.py`: counting and search over conditions, held-back acceptance; no
neural network, no gradient). Only the training data changes.

## Question

MID-COMPUTE-001's rules sometimes ended loops by comparing with a register that was unused and
therefore always 0 ("R1 = R2"), rather than with the constant 0. Do such coincidental conditions
fail on other register states? Does making the fitting traces vary those registers remove them?

## Design (`mid/compute002.py`)

- **Unused registers.** For each task, the registers its teacher never reads or writes are found
  from the teacher's traces. Excluded from randomisation: the inputs and the constants R6 = 0 and
  R7 = 1.

  | task | used registers |
  |---|---|
  | repeated addition | R0–R2 |
  | factorial | R0–R1 |
  | GCD | R0–R2 |
  | list maximum | R0–R3 |
  | hops | R0–R1 |

- **Counterfactual states.** Unused registers start at random values in [−50, 50]. This preserves
  the domain: the teacher's computation and answers are unchanged.
- **Arms:**

  | arm | fitted on |
  |---|---|
  | rules-001 | MID-COMPUTE-001's traces (unused registers 0) |
  | rules-002 | counterfactual traces (same sizes: 40 per task, 3 seeds) |

- **Tests.** Each arm is tested on the standard tests (unused registers 0) and on counterfactual
  tests (unused registers random, a different seed from training). The ranges are as in
  MID-COMPUTE-001.

## Results

Exact answer with a correct halt; mean of 3 seeds × 20 problems
(`tables/compute001/compute002.json`):

| task, test | rules-001 standard | rules-001 counterfactual | rules-002 standard | rules-002 counterfactual |
|---|---|---|---|---|
| repeated addition, n 100–1,000 | 1.00 | **0.00** | 1.00 | **1.00** |
| factorial, n 20–100 | 1.00 | **0.03** | 1.00 | **1.00** |
| GCD, up to 10^12 | 1.00 | **0.03** | 1.00 | **1.00** |
| hops, 10–100 | 1.00 | **0.07** | 1.00 | **1.00** |
| maximum, train range | 0.65 | 0.65 | 0.98 | 0.98 |
| maximum, length 20 | 0.63 | 0.63 | 0.95 | 0.95 |
| maximum, length 100 | 0.52 | 0.52 | 0.67 | 0.67 |

1. **The coincidental conditions were real and fragile.** On four of five tasks, rules-001 fails
   almost completely once unused registers are not 0.
2. **Varying the fitting states removes them.** Every rules-002 halt test compares with the
   constant 0, for example `after R1 := R1 - 1: if R1 = 0: HALT; if R1 > 0: ...` (seed 0, all
   tasks). These rules are exact on both test sets.
   - The same learner chose the coincidental condition only because nothing in its data told the
     two apart. Counterexamples in the data do the refinement, with no change to the learner.
3. **List maximum is unaffected by this change.** Its registers are all used.
   - It is better in this run (0.67–0.98 against 0.52–0.65) only because different training
     samples happen to cover the "loaded value equals current maximum" case more often.
   - The missing-case problem remains. That is COMPUTE-003: generalise a condition over cases
     never observed.

## Caveats

- **What "unused" means here.** It is derived from the teacher. A learner without traces
  (COMPUTE-004) would need to discover which registers matter.
- **The constants still have fixed positions.** Randomising where R6 = 0 and R7 = 1 sit, and the
  register layout as a whole, is COMPUTE-005 (roles rather than register identities).
- **Not a confirmation.** There are 3 seeds and the protocol was written alongside the run.

## Reproduce

```sh
python3 mid/compute002.py OUT.json
```
