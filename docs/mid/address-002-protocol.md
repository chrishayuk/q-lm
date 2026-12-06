# MID-ADDRESS-002: state-dependent capability addressing (protocol, 2026-12-06)

Written before any evaluation run. Harness `mid/address002.py` (its sha256 is recorded below when frozen). Development used only seen seeds (310, 311).
Predecessors: [address-001](address-001.md) (pair probing passes for two-call chains) and [compose-001](compose-001-protocol.md) (at three to five
calls the relevant-only oracle solves 41 of 44, pair selection 4, the full library 6).

## Question

Can intermediate computational states choose which capabilities are considered next, so that tasks of three to five calls are acquired from a
library of about 60 capabilities, in the same single budget as the oracle? Static scores fail there because no intermediate value agrees with the target.

## Mechanism of the dynamic arm (`dyn`)

- **Forward:** the values, on the 40 training examples, of the leaves (inputs, constants 0 and 1), of every one application over them (F1), and of every
  application with one F1 argument and leaves elsewhere (F2). One term kept per value vector.
- **Behaviour rows:** for a capability with its other arguments fixed at values that occurred, its output for every value of the remaining argument in a
  bounded domain. They are observed executions, charged in full. No inverse is supplied for any operation, ADD and SUB included.
- **Backward:** a hypothesis is "the last step is h(known, ?)", known arguments from leaves and F1 (leaves only for three-argument operations). The rows
  give the **sub-goal**: per example, the values of the unknown argument that give the goal. An example with none refutes the hypothesis.
- **Addressing by state:** a stored value (leaf, F1, F2) inside the sub-goal completes a derivation. A sub-goal that allows three or more values on every example is
  compared with leaves and F1 only (a bound added in development: comparing such sets with all of F2 took most of the budget on seed 310). Otherwise the sub-goal becomes the goal of the next
  round, at most three backward steps. Sub-goals are tried in order of surprise: minus the sum of the log survival rates of the operations hypothesised,
  the rates measured in the run itself; two queues are served in turn, sub-goals whose last known arguments are leaves and the rest (added in development: an always-invertible
  top step with a leaf argument was otherwise never reached). Known arguments sharing a value on the first example are refuted together by one row lookup. In the first round, among complete derivations the fewest applications wins, then the first; in later rounds the first one
  found in order of surprise is returned at once (added in development: finishing the round cost most of the budget).
- **As a selector:** with no derivation, the four capabilities on the most surprising surviving sub-goals go to the unchanged native deduplicated term search
  with what is left of the budget.
- **Learning:** none. Statistics of the capabilities' own executions and exact intersection of sets. No fitted parameter, no neural component.

**Supplied:** ADD, SUB, LOAD and the constants; the capabilities' interfaces and step contracts; the budgets; the domain rule (integers spanned by the
training values of leaves, F1 and target, at most 256 wide); three backward steps; the share of expansions after which no further round starts (20M of 30M);
k = 4. **Observed in the run:** every row, value, sub-goal and survival rate. **Acquired earlier, each by its own learner:** every capability.

## Arms (one budget each, everything charged: 30M expansions, 10^10 logical steps, 3M stored terms; native searches also 900 s: the machine is shared and oversubscribed, so COMPOSE-001's 120 s would bind arbitrarily; budgets in expansions and steps are what is compared)

| arm | what is offered to the term search |
|---|---|
| relevant | the needed capabilities only (oracle) |
| pair4, direct4 | the four best by the static native rules of ADDRESS-001 |
| random4 | the first four in the shuffled order |
| full | the whole library |
| widen | pair ranking, k = 4, then 8, 16, 32 in turn until found; selection charged once, a quarter of the remaining budget per stage, unused parts carried forward |
| pair3 | bounded deeper probing: three-call chains among the 12 best by pair score, then the best four |
| **dyn** | the derivation if one is completed; otherwise its four capabilities, then the term search |

Charging in the prototype: one expansion per application on the examples (up to 40 executions), per hypothesis (up to 40 row lookups), per 40 comparisons of
stored values with a sub-goal (at least one per sub-goal), and per 40 executions of a row; every execution's logical steps (remembered calls save time, never steps). `dyn` is a Python prototype against a compiled search:
compare expansions and steps, not seconds; its own wall-clock stop is reported whenever it binds. Row costs are also reported apart, as the
part that a library could retain across tasks (amortised figure).

## Tasks, seeds

- The 11 straight-line formulas of `compose001_deep.D` at three (3), four (4) and five (4) applications. **They are seen**: formulas and development
  results existed before this mechanism was designed. Libraries (59 distractors drawn per seed, about 60 kept) and draws are fresh.
- Six **fresh formulas** (`FRESH` in the harness: e3a, e3b, e4a, e4b, e5a, e5b), written before any run of them and never used in development.
- The six loop or condition tasks go through the native hybrid (terms a third, graph search the rest) with each arm's capabilities; reported apart; the
  graph search is unchanged.
- **Development seed:** 310 (already seen in COMPOSE-001; 311 was not needed). **Evaluation seeds: 320, 321, 322**, run once after this file is frozen. The
  straight-line formulas (seen, then fresh) are run first on all three seeds; the loop and condition tasks last, on as many seeds as time allows. Whatever is
  dropped is dropped for every arm alike, seeds from the end, never arms for some seeds.
- The dynamic prototype's own wall-clock stop is 2,400 s per run.

## Marks (fixed)

On the evaluation seeds, three to five applications, exact on 60/60 held-out inputs:
1. **Primary:** `dyn` reaches at least 80% of the oracle's successes on the seen formulas.
2. `dyn` is above `full`, `widen` and `pair3`.
3. The same two on the fresh formulas, reported separately (few tasks: descriptive).
Found-but-wrong, out-of-budget and wall-clock stops are reported separately; recall of the needed operations for every selecting arm.

## Known limits, stated beforehand

- A top step that is always invertible (ADD, SUB, most of the linear distractors) refutes nothing. With a non-leaf known argument it leaves hundreds of
  equally unsurprising sub-goals; formulas of that shape whose inner part needs a second backward step (d5a) are expected to fail. Measured, not hidden.
- The training draws are small numbers; rows are tabulated on the range those values span. Nothing is claimed for larger domains.
- One author for harness, formulas and mechanism; development pilot, not sealed.

## Frozen

2026-12-06 00:52Z, before any run on seeds 320 to 322. `mid/address002.py` sha256 `e344c98f81e0d6ac3ffd2fc5d73c60a5009d2d74aaf84c0c0fdd168b6f138ab7`. Development on seed 310 (seen formulas, relevant operations
seen in COMPOSE-001): the dynamic arm derived 9 of 11 with the changes listed above as added in development; d5a failed (out of budget); d5d was still running when this was frozen.
A two-example key for comparing stored values with sub-goals of at most four value pairs was added last (cost only).
