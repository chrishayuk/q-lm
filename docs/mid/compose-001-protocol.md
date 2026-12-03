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
