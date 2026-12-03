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
  three or four nodes.** None was found-and-wrong, and none reached the 900 s guard. They cost 62 to 180 million choices;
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
