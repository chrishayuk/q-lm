# MID-COMPOSE-001: bottom-up composition (protocol, DRAFT 2026-12-03; development data only, not frozen)

Prototype `mid/compose001.py`. It composes acquired capabilities, ADD, SUB, LOAD, inputs and 0/1 into straight-line programs, smallest first, keeping
every intermediate term's value on all 40 training draws. It complements the program-graph search, which keeps loops and branches.

## Question

Does keeping intermediate values let a learner acquire compositions of three or more calls that the native search does not, in the same
budget (30M choices, 10 billion logical steps, 900 s)? And which part does it: the straight-line restriction, bottom-up reuse, or deduplication?

## Arms

| arm | mechanism |
|---|---|
| native | the existing search, 4 nodes (control) |
| **native-straight** | **the existing search's program class restricted to straight line, no retained values (experimental build): separates the restriction from the mechanism** |
| tree | bottom-up, no deduplication |
| dedup | one term per value vector |
| cost | dedup, cheapest charged steps first |
| abstract | dedup, plus abstractions acquired by earlier compositions (separate library) |
| dedup+pair, dedup+all | dedup on the pair-selected four, or on all 64, with probing inside the budget |

**Straight-line terms with value vectors are a smaller space than program graphs, and the dev tasks were written as straight lines.** Success
over `native` alone is not evidence for bottom-up search. `tree` against `native-straight`, and `dedup` against `tree`, are the informative contrasts.

## Development so far (seed 100; the five failed three-call tasks; relevant operations only)

All five tasks are found and exact on 60/60 by tree, dedup and cost. The native search found none. Choices and time:

| arm | choices | time |
|---|---|---|
| tree | 91k to 189k | 1 to 2.4 s |
| dedup | 8k to 27k | 0.1 to 0.3 s |
| cost | 169k to 467k | 7.5 to 41 s |

- **Deduplication is not what makes these findable:** tree finds all five. It saves 6 to 11 times the choices.
- **CORRECTED: the straight-line restriction is not the explanation.** An earlier draft of this file said it was the likely main cause. The control
  (`mid/compose001_straight.py`, an experimental build whose only change is to offer no comparisons; `tables/compose001/dev-straight.json`) finds
  0 of 5: out of budget at three and four nodes, like the native search. Two nodes are exhausted. One seed supports this.
- **Reuse of intermediate values is not the explanation either.** A control that enumerates the same terms, evaluates each candidate from its leaves and
  keeps nothing (`mid/compose001_topdown.py`, `dev-topdown.json`) finds 5 of 5, exact, in 94k to 198k candidate terms and under a second each. So at three
  calls the gain comes from searching terms rather than register programs (destination registers, overwriting, dead code, and the native
  search's counterexample queries; not separated from one another). Reuse and deduplication reduce work; whether they matter for findability at
  four and five calls is untested.
- **cost** took more choices and time than dedup, and fewer steps than tree but more than dedup. No benefit seen.
- A Python prototype against a compiled engine: compare choices and steps, not seconds.

- **Straight-line first on the six ADDRESS-001 tasks** (seen tasks and seeds, relevant operations only, exploratory; `dev-prior.json`): 30/30 exact with
  about a thousand choices or fewer, including the four the native search got wrong. These tasks are two-call chains, so this is
  the easiest case. **Wrong acceptance:** on eight tasks needing loops or conditions (fact, and mul, tri, rem, hop, max2, absdiff, sumpre from primitives), five
  seeds each, it returned nothing in all 40 (exhausted at four applications); no wrong program was accepted. A richer library
  or more calls raises that risk.

- **No selection, 61 capabilities** (64 requested; `dev-library64.json`, seed 100): dedup finds 5 of 5, exact on held-out inputs for 5, in 386,720 to 2,780,015 choices and
  up to 36 s. cost-first: 0 found of 5; the rest: wall clock.

## Staged search (proposed arm)

Direct retrieval, then straight line, then conditions, then iteration, then the unrestricted graph, each with a fixed share of one budget. **Discarding
by value vector is equivalence on the current examples only.** If examples are added, the terms dropped as duplicates may separate from the kept one:
recompute from the leaves, or keep all terms per vector. Not yet implemented; currently no examples are added.

## Before freezing

1. Compare top-down terms, tree and dedup at four and five calls on fresh tasks (reuse and deduplication should matter only there).
2. Fresh tasks needing three, four and five calls, not sharing formulas with the development five; their relevant operations fixed first. Include at
   least one whose answer needs a loop or branch, where this mechanism must fail and the native search is the arm to beat.
3. Fix k, call limit, budgets, seeds (fresh), marks and the sealed inputs. Generalisation is measured separately from search: exact on held-out
   inputs, with found-but-wrong reported apart from out-of-budget and wall-clock stops.
4. A hybrid (bottom-up first, native for the rest) is its own arm, charged for both.

## Fresh tasks at three, four and five applications (development, 2026-12-03)

`mid/compose001_deep.py`; tasks and limits fixed before any ran. 30M choices, 10 billion steps and **120 s** per arm (not 900 s as above), at most five applications, seed 300,
relevant operations only. Found and exact on 60/60 held-out inputs, out of tasks (every found straight-line program was exact):

| arm | 3 | 4 | 5 | 6 loop/condition tasks |
|---|---|---|---|---|
| native (4 nodes; 5 for five) | 0/3 | 0/4 | 0/4 | **2/6 exact, 2 wrong** |
| top-down terms, nothing kept | 3/3 | 4/4 | 1/4 | not run |
| tree | 3/3 | 2/4 | 0/4 | not run |
| dedup | 3/3 | 4/4 | 3/4 | not run |
| growing examples | 3/3 | 4/4 | 3/4 | not run |
| growing, third of the budget | 3/3 | 4/4 | 2/4 | 0/6, none accepted |
| **hybrid** (growing at 1/3, then native at 2/3) | 3/3 | 4/4 | 2/4 plus native not rerun | 2/6 exact, 2 wrong |

- **Deduplication matters at five applications, not at three or four.** At four, top-down terms still finds 4/4 but with up to 13.6M terms against 0.5M. At five it is
  3/4 against 1/4 under the 30M limit.
- **Tree stopped on its 3M stored-term limit**, not on choices, so tree against dedup is a memory comparison.
- **Seed 301** (dedup and growing only): 4/4 at four for both; at five dedup 4/4, growing 3/4. Two seeds in all.
- **growing** starts from four examples, adds the first one a fitting term misses and rebuilds from the leaves, so a discarded duplicate is
  reconsidered. It was exact wherever it found something. It takes more choices than dedup in most four-application tasks (restarts) but less time, because
  each application runs on fewer examples. Missed at five on the hop tasks (d5c) at both seeds; dedup found it at 301 in 22.8M choices.
- **The hybrid does not lose the loop tasks.** The straight-line stage accepted nothing wrong on six of them, and native at two thirds of the budget gave the
  same outcomes as with all of it. **Two native answers were wrong** (`hfact` 0/60, `hgcd` 50/60): the found-but-wrong problem of ADDRESS-001 again. `hpow`
  and `hsumtri` ran out of budget.
- **Full library (61 of 66 requested capabilities kept, no selection):** three applications 3/3 for both arms (0.6M to 9M choices); **four applications 0/4 for both** (wall clock, choices or stored
  terms). So capability selection is needed again from four, and "no addressing needed" holds only to three.
- Not balanced: native's budget is per query (node count), so it had more in total, and 120 s is far more work compiled than in Python. The formulas were
  written by the author of the search. `sumpre` failed qualification at both seeds (no task here uses it). The reference term of `d4c` fails 1 and of `d5d` 7 of 40 training draws
  at seed 300 (a call exceeding its step contract); another form was found for both.

Next: pair selection then dedup at four and five applications under one shared budget; more examples or held-out qualification inside
the native search for the loop tasks.

## Native engine and selection on one account (development, 2026-12-04)

Native term search, selection and stages: engine PRs #23, #24 (not merged). **Parity:** all 76 recorded relevant-operation runs give the same outcome, operations used and held-out exactness
(`tables/compose001/native-parity.json`); choices identical for tree and dedup (one stopping-rule difference of 1), steps within 1.6%. Selection: 120 of 120 ADDRESS-001 `direct` and `pair`
selections identical in order and scores (`tables/address001/native-parity.json`), steps 15 to 34% higher (one step charged per call). Same choices take a median 31 times less time.
The 61-capability four-call failures stay natively inside the same limits (stored terms or choices), so the Python clock was not their cause.
The rerun of the 61-capability parity rows was stopped before completion, so its table is not recorded.

`mid/compose002.py`, `tables/compose001/dev-select-native.json`: the same task formulas (seen), fresh libraries (59 to 63 capabilities) and draws, seeds 310 to 313, **seed 314 not run** (time); the
last task of seed 313 is incomplete. One budget for selection and search: 30M choices, 10 billion steps, 3M terms, k = 4. Exact on 60/60 held-out inputs:

| | 3 calls (12) | 4 calls (16) | 5 calls (16) | loops/conditions (22 to 23) |
|---|---|---|---|---|
| relevant only (oracle) | 12 | 16 | 13 | 7, and 1 wrong |
| pair, k = 4 | 2 | 2 | 0 | 0 |
| direct, k = 4 | 4 | 1 | 0 | 5, and 2 wrong |
| random, k = 4 | 1 | 0 | 0 | 0 |
| full library | 6 | 0 | 0 | 3 |
| pair: all needed offered | 2 | 1 | 0 | 3 |

- **Pair selection does not extend beyond two calls.** Its mean recall of what is needed is 0.27 to 0.29 at three to five calls, scarcely above chance for four of sixty with two to
  four needed (random: 0.06 to 0.11), and it costs little (about 0.2M choices). Its scores for needed operations lie among the distractors'. Probing was never cut short.
- **Search is not the limit once the operations are right:** the oracle solves 41 of 44 at three to five calls.
- **The full library now fails at three calls in half the cases** (6 of 12), on stored terms; at seed 300 it was 3 of 3. The library order is shuffled here.
- The loop and condition results are by the graph search on what the terms left; all wrong answers are `hgcd` (53 or 54 of 60), the found-but-wrong problem again.

So the next question is addressing for deep compositions: scoring a capability by what its results are worth to the terms that follow, not by completing a pair.
