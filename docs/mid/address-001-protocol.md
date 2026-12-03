# MID-ADDRESS-001: selecting among acquired capabilities (protocol, DRAFT 2026-12-03, not frozen, nothing run)

## Question

Given only a new task's examples, can a rule rank a library's capabilities well enough that acquisition costs about what it
costs with the relevant ones alone? Task names and descriptions are never given.

## What the scaling run (merge-001, part B) already settles for the design

- **Ordering alone cannot be the target.** With the relevant operations listed first, 32 capabilities still succeed in only 1 of
  4 runs. A perfect ordering of a full library therefore fails at 32 and is expected to at 64 and 128. Two ceilings are needed:
  **ordered oracle** (relevant first, all kept) and **subset oracle** (only the relevant ones).
- **So selection must cut.** A ranking is used to offer the top k capabilities, k fixed in advance (k = 4 proposed), inside the same
  budget. If the top k fails, that is a failure; no second try at a larger k.
- **The present distractors are too easy to exclude.** They are all two-argument functions without memory, so
  "reads memory" alone identifies `hop`. Arm C would win for a trivial reason.

## Libraries

Sizes 8, 16, 32, 64 (128 only if 64 ran within budget). Distractors in equal parts, each acquired by its own learner, qualified,
distinct by identity:

1. linear functions (as before);
2. **memory readers** with `hop`'s interface (M[a]+b, M[M[a]]+b, sums of two reads, …);
3. **near relatives** of the relevant ones (a·b+1, hops then plus one, squares);
4. different numbers of arguments.

Near relatives may genuinely help. A run that succeeds through one counts as task success and is reported apart.

## Arms

| arm | rule | status |
|---|---|---|
| flat | library order shuffled, all kept | baseline |
| random k | a random k | baseline |
| interface | compatible argument counts and memory access | cheap filter |
| behaviour | signatures from executing each capability on the task's own example inputs, compared with the required outputs | to specify |
| structure | similarity of the call graph to programs acquired before | to specify |
| learned | relevance counts from previous acquisitions | needs a history of tasks |
| ordered oracle, subset oracle | relevant first; relevant only | ceilings |

- **Costs are counted:** steps spent on signatures come out of the same total as the search.
- **Behaviour is defined on the task's training examples only.** Held-out inputs are never used for ranking.
- **Learned** is fitted on tasks disjoint from the evaluation tasks, including in which pairs of operations they use. With only a few
  tasks available it may have too little to learn from; then it is reported as not evaluable, rather than tuned.

## Tasks, measures, marks (proposed)

- Development: `scale`, `far` (already seen; never evidence). Evaluation: new tasks with other operation pairs, written and frozen
  before any arm runs on them, **including some that need two calls of one operation.**
- Recall of the relevant operations in the top k; task success with reuse of each; choices, steps and seconds, ranking included.
- **Pass, per arm and size:** at least 80% of the subset oracle's successes, random k at most half of that arm's, over 5 seeds and
  at least 4 evaluation tasks.
- Statuses as before (`exhausted`, `out_of_budget`, found and wrong), recorded **per query with its own counts**.

## Open before freezing

Evaluation tasks; the behaviour and structure rules; k; whether the budget of one query stays 10 billion steps.
