# MID-COMPUTE-001: acquiring control over a minimal exact machine (2026-12-01, pilot)

**Status: PILOT, EXPLORATORY.** This is a separate track from MID-SEMANTICS and from pre-training.
It uses no natural language and no frozen base. The protocol was written during the run, not
frozen before it, so nothing here is a confirmation.

## 0. Summary

1. **The primary arm learns rules, not a network.** Following the user's direction (23:53Z), the
   primary arm is transition rules acquired by counting and search, with no neural network and no
   gradient. It is Q-LM v3.3/v3.4's policy learner (`v3/policy.py`: a condition with few values,
   a table from each value to an action, ranked by examples reproduced, accepted on a held-back
   tenth) moved onto an exact machine. The classifier and MLP controllers are kept only as
   baselines.
2. **From about 40 traces per task, the rule learner produces readable programs** for repeated
   addition, factorial, Euclid's GCD, pointer-chasing and list maximum. The maximum needs a learned
   branch. The programs run exactly far beyond training: n up to 1,000 from n ≤ 5, factorial to 100
   from 6, GCD of 12-digit numbers from numbers ≤ 30, 100 hops from 3.
   - Seed 0's learned maximum program, verbatim:
     ```
     after R1 := R1+1 : if R1 < R2: R3 := M[R1]      if R1 = R2: HALT
     after R3 := M[R1]: if R0 < R3: R0 := R3         if R0 = R3 or R0 > R3: R1 := R1+1
     ```
3. **The observation does the generalising, not the learner type.** A logistic or MLP controller
   that sees the same register comparisons extrapolates just as well (1.00). The same learners on
   raw register values fail as soon as numbers or lengths leave the training range (0.00–0.03).
   The previous action alone gives a memorised sequence, which can't stop (0.00).
4. **The rule learner fails where its examples don't cover a case.**
   - In seeds 1 and 2, "loaded value equals current maximum" never occurred in the fitting traces,
     so the rule table has no entry for it.
   - Seed 1's held-back check caught this and rejected the rule. Seed 2's held-back sample happened
     not to contain the case, so the rule was accepted and fails at test (0.55 at length 100).
   - The learner can't yet generalise across cells, for example by merging "=" with ">". That is
     the place for anti-unification and counterexample-driven refinement.
5. **Some learned conditions are coincidental.**
   - Several halt tests compare with an unused register that is always 0 ("R1 = R2"), not with the
     constant 0. They are right on every training and test example but would fail if the unused
     register held anything else.
   - This is the empirical-versus-formal equivalence point from review. Counterfactual initial
     states (unused registers randomised) would expose it; that is not yet done.

## 1. The machine (supplied) and what is learned

**Supplied:**
- 8 exact integer registers. R6 = 0 and R7 = 1 are constant inputs.
- A read-only memory M.
- Actions `dst := ADD/SUB/MUL/DIV/MOD(a, b)`, `dst := M[a]`, and `HALT`.
- A step budget of 4× the teacher's steps + 20.

**Not supplied:** loops, conditionals, any algorithm, or task rules.

**Control state (supplied, and a real assumption):** the controller knows its previous action,
like a program counter. Without it, the "prev" control shows only open-loop replay is possible.

**Learned:** for each task and control state, a rule mapping the state to an action or HALT.

**Supervision:** execution traces from teacher programs, used only as data. Input/output-only
learning is not done yet.

| task | trained on | tested on |
|---|---|---|
| repeated addition (R0 = n·k) | n 1–5 | n 100–1,000 |
| factorial | n 1–6 | n 20–100 |
| GCD by remainders | a, b ≤ 30 | a, b up to 10^6 and 10^12 |
| list maximum (branching) | length 2–5 | lengths 20 and 100 |
| pointer-chasing (k hops) | k 1–3 | k 10–100 |

## 2. Arms

| arm | learner | what it sees |
|---|---|---|
| **rules-induced** (primary) | counting + search over conditions; held-back acceptance | order relation between register pairs |
| cmp-lr / cmp-mlp | logistic / MLP classifier | the same comparisons |
| raw-lr / raw-mlp | logistic / MLP classifier ("conventional controller") | log-scaled register values |
| prev-lr | logistic classifier | previous action only (memorisation control) |

There is one controller per arm, shared by all five tasks, given the task id. The rule learner
induces one rule per (task, control state). 3 seeds × 40 traces per task; 20 test problems per cell.

## 3. Results

Exact answer, halted correctly (`tables/compute001/summary.txt`):

| task, test | rules | cmp-lr | cmp-mlp | raw-lr | raw-mlp | prev-lr |
|---|---|---|---|---|---|---|
| repeated addition, train range | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| repeated addition, n 100–1,000 | 1.00 | 1.00 | 1.00 | 0.03 | 0.02 | 0.00 |
| factorial, n 20–100 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| GCD, up to 10^12 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| maximum, train range | 0.65 | 1.00 | 1.00 | 0.95 | 0.90 | 0.00 |
| maximum, length 100 | 0.52 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| hops, 10–100 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.00 |

- Rules on maximum, by seed: 1.00, 0.00 (rejected, as it should be), 0.55.
- Every induced rule set, with its fit and held-back counts, is in `tables/compute001/summary.txt`.
- Cost: rule induction takes under 1 s for all tasks. The baselines take 1–50 s each.

## 4. What this does and doesn't show

**It shows:**
- Exact machinery plus a relational observation plus acquired transition rules give loops,
  learned termination and a learned branch that run unchanged far beyond the training lengths and
  magnitudes.
- The rules are inspectable, and one can be verified by reading it.

**It doesn't show:**
- **Discovery.** Teacher traces were given; the rules imitate them, so this is induction of
  control from traces, not invention of an algorithm.
- **Composition.** Rules are induced per task. Nothing yet reuses an acquired rule set.
- **That rule induction beats a classifier.** On these tasks the comparison observation is what
  generalises, and every learner given it does equally well, except where the rule learner's
  missing-cell problem bites.
- **Exhaustive search scales.** It is fine for one or two literals, as in v3.

## 5. Next (MID-COMPUTE)

1. **Domain-preserving counterfactual states.** Randomise unused registers and the constant
   placement in fitting traces, so that coincidental conditions are refuted by counterexample
   rather than accepted. Then check formally whether a rule's halt test matches the intended one.
2. **Rule generalisation.** Merge table cells that agree in action (anti-unification over
   conditions), and refine on counterexamples, so an unseen "=" case is covered by a learned
   "R0 ≥ R3".
3. **Input/output-only learning.** Search for rule sets whose execution reproduces final answers,
   with no traces. That is the discovery question, and v3.2's program search is the precedent.
4. **Composition without retraining.** Acquire traverse, compare-and-keep and accumulate
   separately, store them as named rule subgraphs, then ask for an unseen task (maximum, then
   sorting) and search over compositions of acquired subgraphs before any new primitive rules.
5. **Freeze the protocol before a confirmation run**, with fresh seeds and test ranges.

## 6. Reproduce

```sh
python3 mid/compute_rules.py OUT.json   # primary arm: induced rules (prints them)
python3 mid/compute001.py OUT.json      # baselines: cmp/raw/prev × logistic/MLP
```
