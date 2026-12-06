# MID-ADDRESS-002: state-dependent capability addressing (results, 2026-12-06; development pilot, not sealed)

Protocol: [address-002-protocol.md](address-002-protocol.md), frozen at 00:52Z before any run on the evaluation seeds (harness sha256 `e344c98f…138ab7`).
Data: `tables/address002/eval-*.json`; tables by `mid/address002_score.py`, written before the evaluation finished and applying the marks only.
Evaluation seeds 320, 321, 322: fresh libraries (58, 59, 59 capabilities kept; `sumpre` failed qualification in all three) and fresh draws.

## Result

**The primary mark passes on the seen formulas: `dyn` 28 of 33 against the relevant-only oracle's 30** (mark: at least 80% of the oracle, that is 24), with the
whole library on offer and no capability named. **On the six fresh formulas it does not: 11 of 18 against 18** (61%).

Exact on 60/60 held-out inputs, three evaluation seeds, one budget per run (30M expansions, 10^10 steps, 3M stored terms), everything charged:

| arm | seen, 3 calls (9) | seen, 4 (12) | seen, 5 (12) | **seen, all (33)** | fresh, 3 (6) | fresh, 4 (6) | fresh, 5 (6) | **fresh, all (18)** |
|---|---|---|---|---|---|---|---|---|
| relevant only (oracle) | 9 | 12 | 9 | **30** | 6 | 6 | 6 | **18** |
| **dyn** (state-dependent) | 9 | 11 | 8 | **28** | 6 | 4 | 1 | **11** |
| widen (pair ranking, k = 4, 8, 16, 32) | 5 | 2 | 0 | 7 | 2 | 0 | 0 | 2 |
| full library | 6 | 0 | 0 | 6 | 6 | 0 | 0 | 6 |
| direct4 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| pair4 | 2 | 0 | 0 | 2 | 1 | 0 | 0 | 1 |
| pair3 (three-call chains among the 12 best by pair score) | 2 | 0 | 0 | 2 | 1 | 0 | 0 | 1 |
| random4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Mark 2 (above `full`, `widen` and `pair3`): passes on both sets (28 against 6, 7, 2; 11 against 6, 2, 1).
- Mark 3 (80% of the oracle on the fresh formulas): **fails** (11 of 18).
- All 39 `dyn` successes are complete derivations; the selector fallback (its four capabilities to the native term search) solved none of the 10 runs without one.
- `dyn` failures on the seen formulas: 5 out of budget, none wrong. On the fresh: 5 out of budget and **2 found but wrong** (57 and 58 of 60).
- Every other arm's failure is out of budget (expansions, or stored terms for `full`): none found a wrong program, none stopped on the clock.
- The oracle's three failures are one formula, d5c (two traversals, a maximum, a difference and a product), out of expansions at every seed. `dyn` derives it
  at all three in 0.7M to 2.2M expansions: it is not bounded above by the term search it is compared with.

By formula, successes of 3 seeds (oracle / full / widen / dyn): d3a 3/3/3/3, d3b 3/0/1/3, d3c 3/3/1/3, d4a 3/0/2/2, d4b 3/0/0/3, d4c 3/0/0/3, d4d 3/0/0/3, d5a 3/0/0/**0**,
d5b 3/0/0/3, d5c 0/0/0/3, d5d 3/0/0/2; fresh e3a 3/3/1/3, e3b 3/3/1/3, e4a 3/0/0/**1**, e4b 3/0/0/3, e5a 3/0/0/**0**, e5b 3/0/0/**1**.

## Recall of the needed operations (mean), and cost

| arm | seen 3 / 4 / 5 | fresh 3 / 4 / 5 | median expansions, seen 3 / 4 / 5 (millions) |
|---|---|---|---|
| relevant | 1 / 1 / 1 | 1 / 1 / 1 | 0.02 / 0.29 / 9.75 |
| dyn | 1.00 / 0.97 / 0.69 | 1.00 / 0.89 / 0.43 | 0.36 / 1.27 / 8.93 |
| widen (last stage offered) | 0.93 / 0.83 / 0.66 | 0.58 / 0.74 / 0.67 | 23.5 / 30 / 30 |
| pair4 | 0.30 / 0.28 / 0.22 | 0.17 / 0.10 / 0.11 | 30 / 30 / 30 |
| direct4 | 0.52 / 0.19 / 0.22 | 0.00 / 0.28 / 0.25 | 19.9 / 30 / 30 |
| pair3 | 0.30 / 0.31 / 0.24 | 0.25 / 0.26 / 0.11 | 29.9 / 30 / 30 |
| random4 | 0.00 / 0.06 / 0.03 | 0.08 / 0.08 / 0.10 | 30 / 30 / 30 |

`dyn`'s recall is the operations of its derivation when it has one, of its four selected otherwise (0 to 0.67 in the ten runs without one).

Where `dyn`'s budget goes (mean per run over all 51 runs, expansions): forward values 0.27M, behaviour rows 0.012M, hypotheses 1.87M, comparing stored values with
sub-goals 3.51M. Steps: forward 49M, rows 3.7M (hypotheses and comparisons execute nothing).
- **Successful runs are cheap:** median 0.43M expansions and 47M steps (largest 19.9M expansions). The oracle on the same runs: median 0.08M expansions, 5.8M steps.
  So with about 60 capabilities on offer `dyn` costs a median five times the oracle's expansions and eight times its steps.
- **Rows are a negligible part:** 0.5% of the expansions of successful runs (a median 4,766 rows per run over a domain at most 109 wide). Charged in full here; retaining
  them across tasks (the amortised figure) would change nothing visible. The forward values are 12%; the rest is hypotheses and comparisons.
- Failures run to the 30M limit, two thirds of it in the backward search.

## How the dynamic arm failed

| class | runs | what happened |
|---|---|---|
| top step always invertible, known argument not a leaf, inner part needs a second backward step (d5a: `(a%c)*(b%c) + max(a,b)`) | 3 of 3, as predicted in the protocol | the right sub-goal is one of several hundred equally unsurprising ones; the budget ends first |
| both arguments of the top step are two-call values (e5a: `tri(a%c) + |b - a*c|`) | 2 out of budget, 1 wrong | no known argument is a leaf or a one-call value, so the right hypothesis is never formed: outside the mechanism as bounded |
| top step always invertible with a leaf argument (e4a `max(a*b, tri(c)) - a`, d5d) | e4a: 1 right (19.9M), 1 wrong, 1 out of budget; d5d: 2 right (about 9M), 1 out of budget | reached late in the leaf queue: found, but at a third to two thirds of the budget, or not in time |
| weakly informative target (d4a at seed 322, e5b) | 1 and 2 out of budget | a remainder that is mostly 0 or 1 on small training values refutes little |

- **The two wrong programs are an observation problem, not an addressing one.** e4a at seed 320 returned `absdiff(max2(tri(c), a*b), a)` for `max(a*b, tri(c)) - a`: equal on
  all 40 training draws (the difference is never negative there), wrong on 3 held-out inputs. e5a at seed 322 returned `absdiff(tri(a%c) + a*c, b)`, right on
  58 of 60. Same family as ADDRESS-001's four found-but-wrong programs: the examples do not settle the task. A derivation is as exposed to this as the term search.
- **The selector fallback is not useful as built.** Ranking capabilities by the surprise of the sub-goals they sit on puts coincidentally surviving distractors
  first (recall 0 in five of ten runs).

## What it shows, and does not

- **A state-dependent signal exists where static scores have none.** Hypothesising the last step and reading the residual sub-goal from the capability's own
  observed behaviour refutes most hypotheses at the first example; what survives says which capability and which value are wanted next. At four and five calls
  that takes the seen formulas from 0 (full library) and 2 (widening) to 19 of 24.
- **It is a search over derivations, not a learned relevance score.** Nothing is fitted. Capabilities are addressed by value (does this row reach the goal?),
  and the order of sub-goals uses survival rates measured in the same run. Whether to call that addressing or bidirectional synthesis is a matter of
  wording: every capability is still considered at every step, cheaply, and the saving is in what is refuted without being executed.
- **Development changed the mechanism four times on seed 310 before freezing** (loose sub-goals compared with leaves and one-call values only; first derivation returned
  in later rounds; two queues; refutation by groups of equal first-example value). All are in the protocol. Seed 310 gave 9 of 11 (d5a, d5d out of budget).
- **Seen against fresh is the caution.** The 11 seen formulas were on the table while the mechanism was shaped (not their evaluation seeds); the six fresh
  ones were not, and the result drops from 85% to 61%. The fresh formulas include two shapes the seen ones lack (a top step whose arguments are both two-call
  values; a subtraction on top). Six formulas, written by the author of the mechanism: descriptive.
- **Small numbers.** Training draws are below 10 and rows cover the range their values span (at most 109 wide here). Tabulating wider domains is linear in the
  width per row; nothing here measures it. Held-out inputs are larger and only test the derived program.
- The Python prototype is charged in the engine's units and compared in expansions and steps. Its wall clock (8 s to 11 min per run) says nothing, and the machine was
  oversubscribed throughout (load above 100 on 16 cores), so wall-clock limits are not what stopped anything: no native search reached its 900 s limit (largest 71 s)
  and no dynamic run its 2,400 s.

## Loop and condition tasks (hybrid with the unchanged graph search)

Seed 320 only (six tasks; seeds 321 and 322 were dropped for every arm, for time). Exact on 60/60 held-out inputs, of 6:

| relevant | full | widen | pair3 | direct4 | **dyn** | pair4 | random4 |
|---|---|---|---|---|---|---|---|
| 2, and 1 wrong (`hgcd`, 56 of 60) | 1 | 1 | 1 | 1 | **1** | 0 | 0 |

- The one task every selecting arm but pair4 and random4 gets is `hhopif` (a condition over one traversal). The oracle also gets `hcond`.
- **The dynamic arm adds nothing here, and costs most of the budget.** No straight-line derivation exists, so it spends its 20M expansions refuting, then hands four
  capabilities to the hybrid with a third of the budget left. Its four held everything needed in two of six tasks (recall 0.42 on average, as direct4).
  A derivation step that fails should stop early on these tasks; nothing here detects that.
- `hfact`, `hpow` and `hsumtri` are out of budget for every arm including the oracle, as in COMPOSE-001: the graph search is the limit there, and it is unchanged.
- One seed, six tasks: descriptive only.

## Supplied, observed, acquired

- **Supplied:** ADD, SUB, LOAD, constants 0 and 1; interfaces and step contracts; budgets; the domain rule (range of training values, at most 256 wide); three backward
  steps; 20M of the 30M expansions for backward rounds; the bound on loose sub-goals; k = 4 for the fallback.
- **Observed in the run:** every value, behaviour row, sub-goal and survival rate. No inverse of any operation is given, ADD and SUB included.
- **Acquired earlier, each by its own learner from input and output:** every capability in the library.
- No neural component, no fitted parameter, no hardcoded target algorithm, nothing that names a capability or a task.

## Deviations from the protocol

- The native wall-clock limit was raised from 120 s to 900 s and the prototype's own stop set to 2,400 s before freezing (shared machine); neither bound.
- The comparison arms for seed 322 ran in a second process (same harness, same arguments) to finish in time; the first process was stopped when it reached that seed.
  Three duplicate rows exist in `eval-native.json`; the scorer keeps one per task, seed and arm.
- Loop and condition tasks ran on seed 320 only. Runs on seed 321 were started and stopped unfinished and unread, for every arm.
- One author for the harness, the formulas and the mechanism. A pilot on three seeds; not a sealed confirmation.

## What warrants promotion into Rust

1. **Behaviour rows and sub-goal refutation as a stage of `qlm-synth`** (beside `address.rs`: a third rule, `subgoal`), sharing the term search's stored values and
   call memory. It is exact, deterministic and budgeted, and at 3 to 5 calls it is the only arm near the oracle. Qualify against this prototype: same derivations,
   expansions and steps on the 51 evaluation runs.
2. **Not yet:** the surprise ordering and the two queues (they decide which five-call formulas fit the budget and were tuned on one seed), and the selector fallback
   (no value shown).

## Next

1. The always-invertible top step: sub-goals from such steps need their own evidence. Candidates: require the sub-goal to be met within one more step by a
   non-invertible operation before spending on it; or meet in the middle with two-call values as known arguments for invertible tops only (the join is a hash lookup).
2. Known arguments from F2 for the first round, bounded by the same refutation by groups (e5a's shape).
3. More examples when a derivation is found (the two wrong programs): a derivation names the step that decides between `SUB` and `absdiff`, so a targeted
   query is possible, as COMPUTE-003 did for rules.
4. Fresh formulas by another author, then a sealed run; libraries above 60; wider value domains.
