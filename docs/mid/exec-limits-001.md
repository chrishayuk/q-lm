# MID exec-limits-001: what acquired programs can execute, and how each call is labelled (2026-12-06)

Measurement and a harness wrapper; no learner is fitted and no result of GROUND-001 is rescored. Scripts `mid/exec_limits001.py`,
`mid/exec_limits001_gold.py`, `mid/exec_limits001_lean.py`, wrapper `mid/exec_modes.py`; data `tables/exec001/`. Capabilities are the ones
GROUND-001 builds (`address001.build`, seed 100), acquired with the pinned engine `data/mid/bin/qlm-synth-0f6f8ab`. Sets: dev-authored, A, B, E.
F and G4 were not read.

## Result

1. **Round 1's statement was wrong.** It said the acquired programs' step contracts "do not reach" quantities of 400, so larger values were
   computed natively. The contract does reach them: every one of the 1,000 gold expressions of the four sets is computed exactly by the acquired
   programs inside their own contract (largest call 540 steps), and so are 366,311 of the 366,357 candidate evaluations (99.99%).
2. **Round 1 used no acquired program for any value.** `ground003.calc` returns the native value for every operation and operand; the acquired
   programs ran only in a start-up agreement check on a 13 by 9 grid up to 60. So in round 1 every non-ADD call was `unverified-native`
   (79.7% of calls; ADD, 20.3%, is the engine's primitive). The answers are the same either way (below); the label was not.
3. **Acquired-only execution is feasible and cheap:** 7.8 million steps for all 459,833 candidate calls of the four sets (48,108 distinct
   non-ADD calls), a few seconds in the Python executor.
4. **One of the four programs now has a machine-checked proof for its own identity:** multiplication (`tables/exec001/GroundMul.lean`).
   The earlier Lean proofs are of other learners' programs and do not cover these identities.

## Cost and contract of each acquired operation

The contract is `min(6 + 4·(|x| + |y|), 16384)` steps, the same for every capability. It is SUPPLIED by the harness (`merge001.STEPS`) when a
program is promoted to an operation and is carried in the capability's interface; the engine enforces it, it does not choose it.
Step counts below are exact on a 20 by 20 grid of operands from 0 to 20,000 (`tables/exec001/curves.json`); all values equal the native ones.

| operation | steps to halt | first operands outside its own contract |
|---|---|---|
| mul(x, y), repeated addition | 2x (1 if x = 0): linear in the FIRST operand only | x ≥ 8192, whatever y |
| max2(x, y) | y − x + 1 if y > x, else 1 | y − x ≥ 16383 |
| absdiff(x, y) | 1 to 4 | never |
| rem(x, y) | ⌊x / y⌋ + 1; does not halt for y = 0 (refused by its contract) | quotients of about 16,000 and above |
| tri(n) | 2n − 1 | n ≥ 8193 |
| hop(s, k) | 2k + 2 | k ≥ 8191 |

- So operands of 400 need at most 800 steps against an allowance of 3,206. What falls outside is a SECOND operation applied to a large
  product: `mul(9000, 2)`, `max2(50, 16500)`.
- **The contract is symmetric in the operands and the cost is not.** `mul(9000, 2)` is refused and `mul(2, 9000)` costs 4 steps. The learner
  has no knowledge that the operation commutes; nothing here supplies it.

## Every candidate evaluation of the authored sets, by mode

Candidates as round 1 enumerates them: op(x, y) over ordered pairs of a story's quantities, and op2(op1(x, y), z), op2(z, op1(x, y)). Its domain
rule is kept in every row (remainder by 0, and products above 20,000, are not evaluated: 7,547 evaluations, plus 2,040 that depend on one).
Calls, with repeats; `tables/exec001/sets.json`.

| policy (`order` given to the wrapper) | supplied (ADD) | acquired | verified | unverified-native | refused |
|---|---|---|---|---|---|
| (i) round 1's practice: native for everything | 93,476 (20.3%) | 0 | 0 | 366,357 (79.7%) | 0 |
| (ii) acquired only, own contract | 93,476 | 366,311 (79.66%) | 0 | 0 | 46 (0.01%) |
| (ii) acquired only, contract cap raised to 2^26 | 93,476 | 366,357 (79.67%) | 0 | 0 | 0 |
| (iii) verified where proved, else acquired, own contract | 93,476 | 279,589 (60.8%) | 86,728 (18.9%) | 0 | 40 |
| (iii) the same, cap raised | 93,476 | 279,629 | 86,728 | 0 | 0 |

- The 46 refused calls are 23 distinct ones: 3 multiplications with a first operand of 9,000 to 10,000 and 20 `max2` with a second operand above
  16,400. None is in a gold expression. With them refused those candidates have no value, as when the domain rule refuses.
- A cap of 2^15 would already serve every call here (largest 20,000 steps); 2^26 is just "no cap that binds".
- Acquired steps executed: 7.78 million (own contract), 5.35 million with multiplication verified.
- 300 substituted calls per native policy were re-run by the acquired programs under a wide allowance: no disagreement.
- Gold expressions only (`tables/exec001/gold-acquired.json`): 300/300, 250/250, 250/250, 200/200 exact; 1,220 acquired and 330 supplied calls.

## Verified acceleration: what is actually proved

| operation used by GROUND-001 | identity | proof |
|---|---|---|
| mul | a4e11056b50f… | **yes, new:** `Acq.ground_mul_answer`: for every natural n and integer k the capability's answer is n·k within 2n + 2 actions. Lean 4.36, no `sorry`; axioms propext, Classical.choice, Quot.sound. |
| max2, absdiff, rem | 7c28f2f5…, d61c924e…, afdf9c87… | none |
| tri, hop (composition tasks) | d2a4b9c8…, 10f8b7a8… | none for these identities |

- The proofs of 2026-12-02 are about MID-COMPUTE-004 and -007 programs. The proved multiplication there differs from this capability in one cell
  (reached only from a negative counter, which the start state never gives: this one fails there, that one loops back), so that theorem is not about this identity. The triangular and
  pointer-chasing programs proved there are different programs from these capabilities.
- The Lean semantics had no failing transition. The generator (`exec_limits001_lean.py`) appends a trap node (a LOAD from the empty memory)
  and points every failing cell at it; for a program that reads no memory this is the engine's meaning. 60 generated `#guard` executions, six of them
  with a negative count (the program halts with 0), agree with the Python executor.
- `exec_modes.PROOFS` registers a proof against a capability IDENTITY and a domain. A relearned multiplication with another identity is
  not `verified` until its own definition is proved.
- Substituting a verified operation outside the program's contract (n ≥ 8192) gives the value the program would reach with more steps. The
  wrapper labels it `verified`; a result that must also respect the contract should use `order=("supplied", "acquired")`.

## The wrapper: `mid/exec_modes.py`

`Executor(capabilities, order=...)`; `call(name, *args)`; `report()` gives calls and distinct calls per mode, their shares, acquired steps,
and how many calls needed more than the capability's own contract. The default order, `("supplied", "acquired")`, substitutes nothing: a call
that no named mode serves returns None and is counted as refused. `verified` and `unverified-native` must be named by the caller, and
`verified` applies only to an identity in the proof registry and arguments in the theorem's domain. `audit()` re-runs substituted calls by
the acquired program. Self-test: `QLM_SYNTH=… python3 mid/exec_modes.py`.

## What PR #25 (numbers) adds

`qlm-alu::number`: reading a numeral from text (sign, groups of three, exact decimals), finding numbers among tokens, writing a value back;
exact integers and ratios, text length bounded. Supplied machinery. It is not connected to a tokenizer or to Python, executes nothing, and
changes no execution limit. It could replace the harness's own digit reading; it does not bear on acquired against native execution.

## Engine limitations

None found that is not a parameter. The contract's constants and cap are harness choices. Two things to decide rather than fix:
- whether a second operation on a large product should have a contract that scales with the cost the program actually has (a learned cost
  model per capability) instead of one supplied formula for all;
- the grounding harness should build its executor through `exec_modes` and print `report()` with every table. Round 2 should run
  `order=("supplied", "acquired")`, which changes no gold value.

## Reproduce

```
QLM_SYNTH=data/mid/bin/qlm-synth-0f6f8ab python3 mid/exec_modes.py
QLM_SYNTH=… python3 mid/exec_limits001.py docs/mid/tables/exec001/curves.json curves
QLM_SYNTH=… python3 mid/exec_limits001.py docs/mid/tables/exec001/sets.json sets
QLM_SYNTH=… python3 mid/exec_limits001_gold.py
QLM_SYNTH=… python3 mid/exec_limits001_lean.py docs/mid/tables/exec001/GroundMul.lean && lean docs/mid/tables/exec001/GroundMul.lean
```
