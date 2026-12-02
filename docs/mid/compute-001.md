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
   labelled comparators.
   - Under AGENTS.md (2026-12-02), the MLP arms are **neural comparators**, excluded from the Q-LM
     architecture. The logistic arms are log-linear (a permitted mechanism) but are comparators here.
   - The primary arm's code (`mid/compute_rules.py`, `mid/compute_machine.py`) imports no learning
     library at all. It learns by counting and search, with no gradient. That describes this arm
     only; Q-LM as a whole is not gradient-free.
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

## 5. Next (MID-COMPUTE), as agreed after review (00:00Z)

The priority is the learning mechanism, not more algorithms.

| experiment | objective |
|---|---|
| COMPUTE-002 | Rules that survive counterfactual register states: unused registers and constant placement randomised in fitting traces, so coincidental conditions ("R1 = R2" for "R1 = 0") are refuted by counterexample. |
| COMPUTE-003 | Generalise and merge partially observed conditions: anti-unify table cells that agree in action, refine on counterexamples, so an unseen "=" cell is covered ("R0 ≥ R3"). |
| COMPUTE-004 | Programs from input/output examples alone, by search over rule sets whose execution reproduces final answers. Precedent: v3.3 learned routing and stopping from composed input/output pairs, not traces. |
| COMPUTE-005 | Variable roles inferred, not register identities: "accumulator := ADD(accumulator, operand)" rather than "R0 := ADD(R0, R2)", with the roles found by the learner, not supplied as labels. |
| COMPUTE-006 | Discover reusable computational subgraphs (maintain state → transform → test → repeat or halt). |
| COMPUTE-007 | Compose acquired programs without retraining: maximum, then sorting, from traverse + compare-and-keep + accumulate. |
| COMPUTE-008 | Ground computational goals in TinyStories language (only after the above; the integration architecture is not assumed). |

**Protocol changes before any confirmation run:**
- Validation held back by whole traces, not individual transitions.
- No step budget derived from the teacher: a fixed resource cap, with the steps used reported.
- Boundary cases: zero iterations, empty lists, n = 0 and 1, gcd with 0, and different register
  initialisations and layouts.
- Protocol, seeds and test ranges frozen and committed before the run.

**Measure compression as well as accuracy.** If multiplication, factorial, traversal and list
processing are acquired separately, can the learner find the shared pattern (state, transform,
condition, repeat or halt), store it once, and reuse it to acquire a fifth algorithm faster?
Report the size of the stored rule base before and after, extending v3.2's result (programs
replaced stored facts) to abstractions replacing stored programs.

**Supplied in this pilot, to be removed or tested one at a time:** comparison observations, task
ids, fixed register layouts, previous-action control state. Neural and classifier controllers stay
as matched baselines only; the primary arm stays neural-free.

## 6. Reproduce

```sh
python3 mid/compute_rules.py OUT.json   # primary arm: induced rules (prints them); machine in mid/compute_machine.py
python3 mid/compute001.py OUT.json      # comparators: cmp/raw/prev × logistic/MLP (MLP = neural comparator)
```
