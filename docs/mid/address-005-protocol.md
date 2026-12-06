# MID-ADDRESS-005: deeper compositions with several deep arguments, by hierarchical composition and reuse (protocol, DRAFT, 2026-12-06)

**Status: DRAFT, not yet freezable.** The machine had to be handed back at 15:55Z. Missing before the freeze (commands in "Unfinished"): the budget curves at 48M and 200M (none run), the
across-task store arm (H2: implemented, never run), the within-task promotion arm (H2w: implemented, never run), the widened table for seven applications (H3w: implemented, started once, stopped
without a row), `h1` without the under-stage on the six-application tasks, `h1late`, the tie rule by steps beyond 4 cells, and `full`/`relevant`/`dyn` on part of set G. Nothing here is a confirmation.

Nothing of the confirmation set has been read, searched for or run here. What is known is the lead's description: 48 tasks, 8 per template: d5a `f(f(u(x),x), f(u(x),x))`,
d5b `f(u(f(x,x)), u(f(x,x)))`, h5c `f(f(u(x),x), u(f(x,x)))` (five applications); h6a `u(f(f(u(x),x), f(u(x),x)))`, h6b `u(f(u(f(x,x)), u(f(x,x))))` (six);
h7a `f(f(f(x,x),u(x)), f(u(x),f(x,x)))` (seven); f binary, u unary. Predecessor: [address-004.md](address-004.md): the frozen mechanism (`dyn`) and the oracle both got 7 of 16 on the
five-application templates with two deep arguments; the limit was search depth, not selection.

**Question.** Deeper compositions with several deep arguments: hierarchical composition, abstraction and reuse against the existing term synthesis.

Everything below was developed on SPENT data only: `select-deep-001` (set D, 48 tasks, with its released definitions), ADDRESS-003's set X (24), and a set G generated here (48, the six shapes above).

## Pieces (sha256)

| file | sha256 | role |
|---|---|---|
| `mid/address002.py` | e344c98f81e0d6ac3ffd2fc5d73c60a5009d2d74aaf84c0c0fdd168b6f138ab7 | frozen mechanism (`Dyn`), imported, unedited |
| `mid/address003.py` | 3bd112d2cb2c6fb1a9ff2f6906b924b959d3734a9de5b57daa4d4f8323c7fa9c | adapter, static arms, budgets, scoring, imported, unedited |
| `mid/address003_score.py` | e3e9954739b85f61ed74b31d082c0d83357381dd49844add24b1b2b67255b7fc | unedited |
| `mid/address005.py` | 7b060b89cf05e5c3d53e2d7989735a66429cc9c8c17507777a24344b5aaef464 | this track: `Hier(Dyn)`, arms, sets D/X/G |
| `mid/address005_score.py` | 9b8277061d6f8934d0d78824aab7fef8bf3ddc429864bcee16dffde8e81f02ad | tables |
| `mid/address005_curve.py` | 9091f3e28824ca90d675aa309a4b10db6021176431d98f4d9607105d9f8047b1 | budget curves, one cell per process (written, NOT yet run even once: untested) |
| engine `qlm-synth-stages-caedca2` / `qlm-synth-0f6f8ab` | c6222ff0…e21608b / 989d6da7…dfbe854 | pinned, as ADDRESS-003/004 |

Library: the 33 programs of MID-CURRICULUM-001 (`lib.pkl` sha256 1e3964ef…, copied from ADDRESS-003's cache), order shuffled per task with seed 330. Execution: supplied ADD and SUB plus acquired programs
inside their contracts, in the prototype and in the scorer (`curriculum001/run.py: execute`); no native arithmetic, no verified identity. Scoring: `found_exact` = every training, interpolation and extrapolation example right.
**Budget, one total per run, everything charged as in ADDRESS-002/004:** 12,000,000 expansions, 10^10 logical steps, 3,000,000 stored terms.

## Mechanisms (all in `mid/address005.py`; constants are the file's)

`Hier` subclasses the frozen `Dyn`; forward tables, behaviour rows, `subgoal`, `match`, `hypotheses` and `solve` are the frozen code, called, not copied. Stages run in a fixed order under the one budget; costs are recorded by stage and part.

1. **forward** (frozen): leaves, F1 (one application), F2 (one F1 argument, the rest leaves). About 210 F1 and 14,000 to 16,600 stored value vectors per task. Target in the table: returned.
2. **round1**: the frozen `Dyn.solve` with one backward step (`DEPTH` = 1): exactly the frozen first round (checked: on the 28 non-target tasks of D decided in forward or here, term and expansions equal the locked ADDRESS-004 rows).
3. **join (H1, meet in the middle through behaviour rows)**: for every two-argument operation h, either argument position, and every value vector a of the WHOLE table (leaves, F1, F2) as the known argument:
   h's behaviour rows give, per example, the set of values the other argument must take for h to give the goal (empty: the hypothesis is refuted; partial operations simply have no entry). Table vectors with the same value on the first
   example are refuted together by one row lookup. A surviving sub-goal is looked up in the same table. So two two-application sub-terms are composed without any five-application term being enumerated.
   - Rows of the join are tabulated over the **sparse domain**: the distinct values that occur anywhere in the table (the unknown argument must be a table value), at most `SDOM_CAP` = 256, smallest magnitude first (124 distinct values on the task measured; the cap did not bind there).
   - **Non-injective operations**: the sub-goal is a set per example. Exact on every example: a hash lookup (frozen `match`). Every example allowing three or more values: frozen rule, matched against leaves and F1 only. Otherwise (`jmatch`): start from
     the example, among those allowing one or two values, whose allowed values are rarest in the table, then filter on all the other examples, narrowest first; agreement on all examples is required. Charged per 40 comparisons.
   - `JOIN_ARITY` = 2: only two-argument operations are joined. `E_JOIN` = E/3 = 4M expansions at most; candidates found before the cap are kept.
   - **Choice among candidates**: fewest library applications, then the fixed order of generation (operation in the task's library order, argument position, table order). Arms ending in `c`: among the shortest, fewest logical steps on the training examples first (executed again, charged).
4. **under (H3, six applications)**: the frozen `hypotheses` of the target give the sub-goals of one backward step, taken in the order unary steps, then steps whose known argument is a leaf, then F1 (generation order within each); the join is run on each
   sub-goal in turn, at most `E_UNDER` = E/3 = 4M expansions in all; the candidates of the first sub-goal that has any are ranked as above.
5. **frozen**: the frozen `Dyn.solve` (three backward steps, its own rates reset) with what is left. No fallback to the native search (it contributed no success in ADDRESS-002, 003 or 004).

Arm `h1` = 1, 2, 3, 5. Arm **`h3`** = 1 to 5 (the arm proposed as primary). Implemented, not evaluated (see "Unfinished"):
- `h3w` (seven applications): after `under`, the table widened by every two-argument operation applied to two F1 values (about 1M applications), then the join over it; at most `E_WIDE` = E/2.
- `store:<arm>` (H2, across tasks): from every returned term, every two-application skeleton with at most `ABS_ARITY` = 2 parameter slots is kept as data (a term with slots) with a count of the derivations it was cut from; the `ABS_MAX` = 16
  most recurring (ties: oldest) are offered to later tasks as single applications in F1 and F2, executed by executing their two library operations in their contracts (two expansions per application); hypothesised steps stay library operations.
- `h2w` (H2, within a task): the `PROMOTE` = 64 F2 values that survive as the known argument of a last step, most surprising operation first, are promoted to known arguments and the frozen derivation is run again.
- `h1late`: the frozen derivation first on E/2, then the join. `h1t`/`h3t`: the join over three-argument operations too (third argument a leaf).

## Development sets

- **D** `select-deep-001`, spent; 16 five-application tasks are the target, the other 32 the regression check. Baselines from locked files, not rerun: `full` and `dyn` from `tables/address004/eval-d.json` (8cdcdd2d…),
  `relevant` from the corpus side's `experiments/select_deep/oracle/eval-d-relevant.json`.
- **X** ADDRESS-003's set (`setx.pkl` b97c4bd7…); baselines from ADDRESS-003's `eval-x.json`, not rerun.
- **G**, generated here by `address003.set_x`'s own code path (its draws, filters and exactness check, called with other templates): 8 per template for d5a, d5b, h5c, h6a, h6b, h7a with fixed input assignments (`GT` in the file),
  corpus Rng label `address003/X/g5005.<template>` (seed 5005). 54 draws, 6 dropped (2 nearly constant, 4 defining composition not exact inside the contracts). No task of G equals a task of X or D on a 125-point grid.
  `set-g.json` sha256 cedb08b7…f356c; `setg-5005/setx.pkl` a97117e6…. Not pruned by hand. Authorship: the mechanism's author; the templates are the confirmation set's.
- **`dev-expressions.json`** (every task of X and G: name, reference term, inputs and outputs on all its examples), for the corpus side to exclude repeated functions: sha256
  **1b3d91cd0c37636d475aeb1f7edf40cc78aa29936b1010912ceaa263639e5a55**, at `/private/tmp/claude-501/s/657547361341/scratchpad/addr005/dev-expressions.json` (scratch: copy it somewhere durable).

## Development results (12M allowance; one run each; exact / WRONG program shown apart)

### Set D (48)

| arm | d3a | d3b | d4a | d4b | d5a | d5b | **exact** | WRONG | not found | median expansions when exact |
|---|---|---|---|---|---|---|---|---|---|---|
| relevant (oracle, locked) | 8 | 8 | 8 | 8 | 3 | 4 | **39** | 0 | 9 | 39,341 |
| full (locked) | 7 | 5 | 3 | 2 | 0 | 0 | **17** | 0 | 31 | 927,397 |
| dyn (locked) | 8 | 8 | 8 | 7 | 3 | 4 | **38** | 0 | 10 | 189,780 |
| **h3** | 8 | 8 | 8 | 8 | 8 | 8 | **48** | 0 | 0 | 322,736 |
| h1t (five-application tasks only) | | | | | 8 | 8 | 16 of 16 | 0 | 0 | 2,434,676 |

- **Regression on the 32 non-target tasks: nothing lost** (32 of 32; dyn 31). 28 are decided in forward or round1 with the same term and the same expansions as the locked dyn rows; d4a_0, d4a_3 and d4a_6 come from `under` (another term than dyn's for d4a_0 and d4a_6, exact), d4b_6 (dyn's one four-application failure) from the join.
- Five applications: 16 of 16 (dyn 7, oracle 7, full 0). How: forward 2, round1 27, join 16, under 3.
- **Caution: the join was shaped on these 16 tasks** (see history), so D is not evidence of generalisation; X and G are closer to that.

### Set X (24)

| arm | 3 applications (8) | 4 (8) | 5 (8) | **exact** | WRONG | not found |
|---|---|---|---|---|---|---|
| relevant (ADDRESS-003) | 8 | 8 | 3 | **19** | 0 | 5 |
| full (ADDRESS-003) | 5 | 1 | 1 | **7** | 0 | 17 |
| dyn (ADDRESS-003) | 8 | 8 | 6 | **22** | 0 | 2 |
| **h3** | 8 | 8 | 7 | **23** | **1** | 0 |

- Nothing dyn solved is lost. x5a2 gained. **x5a1 is a WRONG program**: `max2(a+c+1, tri(a*b))`, right on 64/64 training and 32/32 interpolation, 16/32 extrapolation; the same term with max2's arguments exchanged is exact.
  The acquired `max2` is not symmetric inside its step contract, so two terms that denote the same function differ in whether they run within the contract on large inputs. With the steps tie rule (`h3c`) x5a1 is exact (one cell).

### Set G (48): the confirmation set's six shapes

| arm | d5a (8) | d5b (8) | h5c (8) | h6a (8) | h6b (8) | h7a (8) | **exact** | WRONG | tasks run |
|---|---|---|---|---|---|---|---|---|---|
| relevant (oracle) | 3 | 3 | 3 (+1 W) | 1 | 3 | 0 of 1 | **13** | 1 | 41 of 48 |
| full | 1 | not run | not run | not run | not run | not run | **1** | 0 | 9 of 48 (d5a, and d5b1) |
| dyn | 2 (+1 W) | 3 | 4 | 2 | 3 | 0 of 1 | **14** | 1 | 41 of 48 |
| **h3** | 8 | 8 | 7 (+1 W) | 8 | 8 | 0 | **39** | 1 | 48 of 48 |

- By number of applications, h3: **five 23 of 24 (1 wrong), six 16 of 16, seven 0 of 8.** dyn: five 9 of 24 (1 wrong), six 5 of 16. Oracle: five 9 of 24 (1 wrong), six 4 of 16.
- Nothing dyn solved is lost on the 41 tasks where both ran. How (h3): round1 5, join 21 (1 wrong), under 14, not found 8 (all h7a).
- **Baselines are incomplete on G**: `relevant` and `dyn` ran on 41 tasks, not on h7a2 to h7a8 (stopped for the machine; the h7a1 rows of both exist: not found); `full` ran on 9 tasks only (1 exact). The G comparison with `full` is therefore not made; on D and X `full` gets 0 of 16 and 1 of 8 at five applications.
- **h7a: 0 of 8, as expected.** Its two arguments are each an operation over two F1 values, which are in no table; join and under cannot reach them. Seven runs end "no derivation" at about 8.0M to 8.3M expansions (the frozen rule starts no new round after 8M);
  h7a5 ends at 0.81M with every hypothesis refuted (suspected: values beyond the 256-wide frozen row domain; not checked). Whether `h3w` reaches them inside 12M is not known: it was never completed.
- WRONG programs on G: h3 one (h5c3: `monus(monus(a,b)+1, tri(b*c))` for `monus(|a+1-b|, tri(b*c))`, 30/32 interpolation: the outer monus is mostly 0 on small inputs, so the examples do not settle the inner term); dyn one (d5a3, 30/32 interpolation;
  h3 is exact there by the join); the oracle one (h5c2, 30/32 extrapolation).

### Wrong programs and under-determination (h3, all three sets, 120 runs)

- **WRONG: 2 of 120** (x5a1, g5005.h5c3); D 0, X 1, G 1. Both from the join, both tied with an exact candidate at the same number of applications, both lost on the fixed order.
- Runs where a join or under stage returned candidates: D 19, X 7, G 35. Every one had more than one candidate derivation (the same term is usually reached from both arguments, so "more than one" overstates distinct terms; median 4, largest 459 on X, 333 on D, 55 on G).
  Held-out check of up to 40 candidates per run, shortest first (not charged, not seen by the mechanism): runs whose candidates differ on held-out examples: D 0, X 2, G 5; runs where a wrong candidate is tied with the chosen one at the fewest applications: X 1, G 4;
  chosen wrong: X 1, G 1. In no run was every checked candidate wrong. So the rule "shortest, then fixed order" was exposed 5 times and wrong twice.
- Tie rule by steps (`h3c`), 4 cells only: x5a1 wrong to exact; g5005.h5c2 and g5005.d5a4 stay exact; g5005.h5c3 stays wrong (another wrong term, 29/32 interpolation). Not adopted: four cells are not evidence.
- With three-argument operations in the join (`h1t`, D's 16 five-application tasks): d5b_2 had 1,139 candidates, 10 of the 40 checked wrong on held-out examples; the choice was exact. This is one reason `JOIN_ARITY` is 2.

### Costs (h3, mean per run, expansions; steps in brackets where executed)

| set | forward | round1 | join | under | frozen | total mean | median when exact | largest wall |
|---|---|---|---|---|---|---|---|---|
| D | 123,346 (19.6M) | 77,913 (1.2M) | 275,792 (3.0M) | 76,049 (0.06M) | 0 | 553,098 (23.8M) | 322,736 | 163 s |
| X | 124,496 (19.6M) | 96,880 (1.2M) | 212,491 (2.3M) | 186,078 (0.24M) | 0 | 619,945 (23.3M) | 268,527 | 93 s |
| G | 128,362 (20.3M) | 59,284 (1.7M) | 597,523 (5.8M) | 865,378 (0.7M) | 491,994 (0.1M) | 2,142,543 (28.6M) | 1,046,473 | 612 s |

- Stored terms at most 16,591 of 3,000,000. Logical steps never above 0.5% of the 10^10 allowance. No guard bound. A join on a five-application task costs 0.3M to 1.3M expansions, about two thirds of it hypotheses (one per table vector that survives the first example).
- Cost to solve, from the runs at 12M (NOT runs at smaller allowances): of h3's 39 exact on G, 4 had spent at most 0.25M, 7 at most 0.5M, 18 at most 1M, 37 at most 2M, 38 at most 4M, 39 at most 8M. dyn: 6, 8, 8, 11, 11, 14. Oracle: 6, 7, 11, 11, 13, 13.
  On D: h3 22, 31, 40, 46, 48 (by 4M); dyn 24, 31, 31, 33, 37, 38; oracle 30, 34, 34, 36, 39. Nothing h3 solved needed more than 4.7M; its failures (h7a) are not budget failures at 12M in any evident way, but that is exactly what the curves must test.
- The prototype's wall clock is Python's (the under stage runs at about 8,000 expansions a second on a machine at load 30) and says nothing about an engine implementation.

## Budget curves: NOT RUN (required before the freeze)

The lead's instruction: on D's 16 five-application tasks and G, run `full`, `relevant` and the best hierarchical arm at 12M, 48M and 200M total expansions, recording exact, wrong, CPU seconds, logical steps, stored terms and peak resident memory, and fix one
larger allowance for the confirmation from where returns diminish. `mid/address005_curve.py` does this, one cell per process (steps, stored terms, stage shares and guards scaled with the allowance; usage from `wait4`). **It has not been executed once**; test it on one cheap cell first.
The 12M column exists (tables above, without CPU and memory). The larger allowance and its marks are therefore **not fixed**; placeholders are marked TO FIX below.

## Determinism

- In `address005.py` every choice is fully ordered: operations in the task's shuffled library order (a list), table and group iteration in insertion order of integer-keyed dictionaries built from lists, the sparse domain sorted, candidates by (applications, generation index), the store by a stable sort.
  No choice iterates a set or dictionary of hashed strings.
- **Check run:** g5005.h6a3 (under stage) and x4a1 (the task named for the frozen file's varying `ranked` field), arm h3, each with `PYTHONHASHSEED=1` and `=2`: **the two rows are identical apart from `wall`** in both cases (`det1.json`/`det2.json`, `det1x.json`/`det2x.json`),
  and the h6a3 row is identical to the row of the main G run made with an earlier revision of the file.
- The main runs: `h3-g.json` and the baselines ran with Python's default (random) hash seed; `h3-d.json`, `h3-x.json`, `h3c-*.json` with `PYTHONHASHSEED=0`. The confirmation is to run with `PYTHONHASHSEED=0`.
- Where the frozen `Dyn` is called: its sub-goal order is sorted on (surprise, index) and is deterministic; its hash-ordered part is the `evidence`/`ranked` display and the fallback selector's offer. The hierarchical arms have no fallback, so no outcome of theirs can be affected.
  The `dyn` baseline rows can be affected only through the fallback search: on G all 14 dyn successes and its wrong program are derivations, none by the fallback, so none were.

## Development history (every configuration tried)

1. First join: frozen `match` for every sub-goal, three-argument operations included, no cap. On D's d5a_0: exact (2.5M). On d5a_1: budget gone, 9.4M expansions in `match` on set-valued sub-goals. Two tasks seen.
2. `jmatch` starting from the rarest exact example, and `E_JOIN` = E/3: d5a_0 to d5a_2 exact; d5a_2's join still hit its cap in the frozen path for sub-goals with no exact example.
3. `jmatch` generalised to examples allowing one or two values (as now). D five-application tasks: 16 of 16, 0 wrong, median 2.43M (this is `h1t` in the table; its rows were written under the arm name `h1` and relabelled).
4. `JOIN_ARITY` = 2 (three-argument operations were about three quarters of the join's cost and gave the 1,139-candidate case): join cost on D five-application tasks fell to about 0.3M to 1.0M. All later runs.
5. `under` added (E/3), order unary, leaf, F1. G run as reported; then D and X for regression. No constant was changed after G was first run.
6. Store counted by recurrence with the 16 most recurring offered, abstractions as forward values only: designed after estimating that 48 abstractions as full operations would multiply the join cost about 16 times. Never run.
7. Tie rule by steps (`c` arms) added after seeing x5a1 and g5005.h5c2; 4 cells run.
Not tried: other values of any constant; `h1late`; `h2w`; `h3w` (one run started on h7a1, stopped after about 6 minutes with no row).

## Proposed marks for the confirmation set (48 tasks; primary arm `h3`, 12M; one run, `PYTHONHASHSEED=0`)

Stated as proposals: the draft cannot be frozen until the curve fixes the second allowance.
1. **Exact, overall:** `h3` exact on at least 30 of 48 (62%). By number of applications: **five: at least 18 of 24; six: at least 10 of 16; seven: no mark** (expected failure, reported). Development: 23 of 24, 16 of 16, 0 of 8 on G.
2. **Against the baselines:** `h3` above `dyn` by at least 12 tasks and above `full` by at least 20, over the 48 (development on G: +25 over dyn on 41 tasks; `full` not measured on G).
3. **Wrong programs:** at most 4 of 48 from `h3`. More than 4: the result is reported as a failure of the mechanism as a learner whatever marks 1 and 2 say (development: 2 of 120, both at five applications; the exposure is real: 5 runs with a wrong candidate tied with the chosen one).
   Reported apart: wrong on training/interpolation against exact on interpolation and wrong on extrapolation only.
4. **Oracle:** `relevant` and `reference` are run by the corpus side after the result is locked; reported per number of applications, no mark (development: the oracle gets 9 of 24 and 4 of 16 on G, below `h3`: knowing the capabilities does not supply the depth).
5. **Reuse:** `store:h3` in file order beside `h3`, with the store's size, the terms that use an abstraction, and cost; no mark. NOT YET RUN in development: before the freeze either run it on D then G, or drop it from the protocol.
6. **Larger allowance (TO FIX from the curve):** the same marks at one larger allowance; expected to change little for `h3` (its failures are a shape the stages do not reach) and possibly more for `relevant`/`full`. Not fixed.
7. Reported, no mark: by template; how (forward, round1, join, under, frozen); costs by stage; candidates per join and the held-out check of ties; any guard that binds; regression is not applicable (no shallow tasks in the set).

## Expected failures, stated beforehand

- **h7a (8 tasks): expected 0 or near 0 for `h3`.** Arguments that are operations over two F1 values are in no table.
- A few five- and six-application tasks whose values leave the row domains (256-wide frozen domain for backward steps; 256 distinct values for the join) or whose join exceeds E/3.
- One to three wrong programs, of two kinds seen: a weakly informative outer operation (monus, min, max mostly constant on inputs 0 to 6), and terms equal as functions but not inside the acquired programs' step contracts (argument order of `max2`).
- Six applications rest on 16 development tasks of one author; the unary top step was among the first sub-goals tried every time. If a confirmation task's true unary step sits behind several other surviving unary sub-goals, E/3 may run out.

## Not claimed

A library of 33; straight-line composites over the pools of 6 binary and 4 unary operations; inputs 0 to 6 in training; exactness on finite examples, no proof; one seed, one run. Not claimed: anything about abstraction or reuse (not evaluated);
anything at seven applications; that failures at 12M are architectural (the curves are missing); that `h3` beats `full` on G (not measured there). D's five-application tasks shaped the join. The join is still search: it enumerates one argument and looks the other up;
what it avoids is enumerating the product.

## Unfinished: exact commands

Environment (all runs): `cd` to the worktree; `. /private/tmp/claude-501/s/657547361341/scratchpad/addr005/env.sh` (sets `QLM_SYNTH`, `NATIVE` to the pinned binaries, `A003_CACHE` to the directory with `lib.pkl` and `setx.pkl`, `A005_OUT`, `PYTHONHASHSEED=0`);
`O=$A005_OUT`; prefix every job with `perl -e 'alarm 7200; exec @ARGV' nice -n 10`. Runs resume: rows already in the output file are skipped.

| what | command |
|---|---|
| baselines on G (resumes; then add `full`) | `python3 mid/address005.py $O/base-g.json G dyn,relevant` then `... G full` |
| curve, one cheap test cell first | `python3 mid/address005_curve.py $O/cur-test.json D relevant 12000000 0:1` |
| curve, oracle at 48M on its nine failures | `python3 mid/address005_curve.py $O/cur-d-relevant-48.json D relevant 48000000 32:48 d5a_1,d5a_2,d5a_3,d5a_4,d5a_7,d5b_0,d5b_1,d5b_5,d5b_6` |
| curve, full and h3 | `python3 mid/address005_curve.py $O/cur-d-full-48.json D full 48000000 32:48`; `... $O/cur-g-h3-48.json G h3 48000000 40:48`; the same with 200000000 and with set G |
| store (H2), D then G carrying the store | `python3 mid/address005.py $O/store-d.json D store:h3`; `A005_STORE=$O/store-d.json python3 mid/address005.py $O/store-g.json G store:h3` |
| widened table on h7a | `python3 mid/address005.py $O/h3w-g7.json G h3w 40:48` |
| without the under stage, six applications | `python3 mid/address005.py $O/h1-g6.json G h1 24:40` |
| within-task promotion; frozen-first order | `python3 mid/address005.py $O/h2w-g.json G h2w 24:48`; `python3 mid/address005.py $O/h1late-d.json D h1late` |
| tie rule by steps, everywhere | `python3 mid/address005.py $O/h3c-g.json G h3c` (resumes), `... $O/h3c-x.json X h3c`, `... $O/h3c-d.json D h3c` |
| tables | `python3 mid/address005_score.py <oracle eval-d-relevant.json> docs/mid/tables/address004/eval-d.json $O/h3-d.json`; `python3 mid/address005_score.py <addr003 eval-x.json> $O/h3-x.json`; `python3 mid/address005_score.py $O/base-g.json $O/h3-g.json` |
| regenerate G and `dev-expressions.json` | `python3 mid/address005.py gen` |

Result files (scratch, `$O`): `h3-d.json`, `h3-x.json`, `h3-g.json`, `h1t-d5.json`, `h3c-x.json`, `h3c-g.json`, `base-g.json`, `det1.json`, `det2.json`, `det1x.json`, `det2x.json`, `set-g.json`, `dev-expressions.json`, `setg-5005/`, `cache/`.
They are in a session scratch directory that a reboot can clear: move them under `docs/mid/tables/address005/` (with `mid/artifacts.py`) before relying on them.
