# MID-MERGE-001: results (2026-12-03)

Protocol and frozen marks: [merge-001-protocol.md](merge-001-protocol.md). Engine `qlm` cf28354 (binary 69f2c3b22378…),
script sha256 16fa86dc2117…, data `tables/merge001/`. **A pilot on fresh seeds, not a sealed confirmation.**

## M3 part A: both tasks pass

Number of seeds (of 5) with task success; same examples and budgets in every arm.

| arm | `scale`: c times the node k hops from s | `far`: the node a·b hops from s |
|---|---|---|
| **A+B, merged** | **5** | **4** (the fifth: found, 59/60) |
| A (multiplication) | 0 | 0 |
| B (traversal) | 0 | 0 |
| irrelevant capabilities | 0 | 0 |
| none | 0 | 0 |
| joint (one learner, both) | 5 | 4 (same seed, same miss) |

- **Both operations are needed.** In every A+B success, replacing either operation's calls by no-ops broke answers: at least
  47 and 51 of 60 (`scale`), 36 and 58 (`far`; not every input exercises multiplication).
- **What the failures mean.** Every unsuccessful search in A, B, irrelevant and none is the same: one and two nodes `exhausted`
  (ruled out at those sizes for the examples then in hand), three and four nodes `out_of_budget`. **Not ruled out at
  three or four nodes.** None was found-and-wrong, and none reached the 900 s guard. They cost 61 to 180 million choices;
  A+B cost 1.4 to 12.9 million, with two nodes.
- **The one miss** (`far`, seed 4, A+B and joint): the program computes a·b, then stops early if the product equals the start
  node s, because no training example told that case apart. The other seeds' programs are the plain composition.
- **Joint agrees with merging.** The same number of successes; identical costs where the two libraries hold the same programs,
  slightly different otherwise. That is what independent acquisition predicts; it is a check on merging, not extra evidence.

**Libraries.** Every mul, hop and look qualified (60/60). One irrelevant `inc` (seed 1) failed qualification and was left
out, so that arm had one capability there, not two: a slightly weaker control. Different learners sometimes acquired the
identical program by identity (hop: 10f8b7… in A+B's library in 4 of 5 seeds), and sometimes different programs for the same
task (three multiplications). Merging in either order gave the same library in all 5 seeds.

**What this shows.** Programs that two learners acquired separately, put together unchanged, made a task acquirable that
neither library, irrelevant capabilities nor primitives made acquirable in the same budget. **Limits:** the tasks were chosen so
that two calls suffice; the operations are acquired, but the interface, the frame, the two-node solution size, and the per-call
allowance are supplied; five seeds, two tasks, one domain pair. It is not evidence about general reasoning.

## Part B: scaling (seeds 0 and 1, complete: 52 runs)

A+B among irrelevant linear capabilities; successes over the 4 task and seed pairs at each size.

| library size | relevant first | mixed | relevant last |
|---|---|---|---|
| 2 | 4/4 | | |
| 4 | 4/4 | 4/4 | 4/4 |
| 8 | 4/4 | 2/4 | **0/4** |
| 16 | 4/4 | 2/4 | **0/4** |
| 32 | 1/4 | 0/4 | **0/4** |

- **Order decides.** The same library succeeds or fails by where the two useful operations sit. At size 8 or more, "last" never
  succeeded. All 29 successes were exact (60/60), and none was found and wrong.
- **What stops it:** all 23 failures are `out_of_budget` with two nodes, the size of every solution: the 10-billion-step limit of one
  query. Search never got to the end of the two-node space, so nothing was ruled out.
  Checked per query: all 23 were re-run unchanged (`mid/merge001_perquery.py`, `scaling-queries.json`); totals identical, and every
  out-of-budget query (two, three and four nodes) ended at exactly 10^10 steps, after 6 to 21 of its 30 million choices.
- **Cost with the useful operations first:** choices grow 9-fold (`far`, seed 0) from size 2 to 32, and steps 55-fold
  (0.17 to 9.2 billion); how the steps divide between operations was not measured. Peak memory stays at 19–20 MB.
- **Limits:** two seeds, one kind of irrelevant capability (two numbers, no memory), chosen so as not to help. So capability
  selection is now motivated by a measured bottleneck, as the programme asked; it is not built.

## Part B: generations (partly run)

Generation 2 is `far` (a·b hops), acquired from A's and B's operations. It was promoted in 4 of 5 seeds; seed 4's program
had failed 59/60 and was not promoted, so seed 4 counts as a failure.

`farfar` (a·b hops, then c·b more); success is task success with `far` needed:

| arm | seeds 0–3 |
|---|---|
| far + mul + hop | 4/4 |
| far + mul | 4/4 |
| far alone | 4/4 |
| mul + hop, no far | 0/4 (`out_of_budget`, 63–99M choices) |
| none | 0/4 (`out_of_budget`) |

- With `far`: 0.65 to 2.8 million choices with all three operations; every run has `far` needed (its calls removed
  break 56 to 59 of 60). **So 4 of 5 seeds pass the mark** (seed 4 fails for want of the promoted operation).
- **What the programs are.** The first node is a + c; the second one call of `far` on (s, a + c, b), since ab + cb = (a+c)b. It is a
  two-node program over an operation that itself calls two acquired operations (nesting depth 2), found
  in under 3 million choices, and not a chain of two `far` calls. A task needing two calls of `far` was not tested.
- `far` alone suffices; multiplication and hop add nothing in the second generation.
- **`farscale`** (c times the node a·b hops from s): not found in seed 0 (all five arms) nor in seed 1's three completed
  arms; all `out_of_budget`. Two seeds of five, so no verdict: it is **not shown**, and not ruled out.
- **Deviations.** Runs were stopped at 06:29Z, to leave time for the report. Seed 1's `farscale` `far` and `none` arms and all of seeds 2 to 4 of
  `farscale` did not run. Seeds 2 to 4 ran `farfar` only, a choice made after seeing seed 0, where `farscale` was slow and failing.
