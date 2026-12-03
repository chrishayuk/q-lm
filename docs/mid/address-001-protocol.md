# MID-ADDRESS-001: selecting among acquired capabilities (protocol, FROZEN 2026-12-03 before any evaluation run)

Script `mid/address001.py` (sha256 cfa438bf7b56420f…), engine `qlm` main 0f6f8ab (binary sha256 989d6da71bf1…; fresh build: 234 tests passed,
0 failed, 4 ignored; clippy and fmt clean). Development data: `tables/address001/dev-*.json` (seed 100).

## Question

Given only a new task's examples, can a rule cut a library of acquired capabilities to **k = 4** so that acquisition succeeds about
as often as with the relevant ones alone, in the same budget?

## Supplied, acquired, selected

Supplied: interfaces, frames, budgets, the rules below, the generators. Acquired: every capability (own learner, own examples,
qualified on separate inputs, distinct by identity) and every solution. Selected: which capabilities are offered. No rule
sees a name or a held-out input. Only the two oracles know which operations are relevant.

## Design

- **Library:** 7 operations useful to some task (mul, hop, max2, absdiff, rem, tri, sumpre; those that fail to be acquired are
  left out) and distractors drawn from 94: linear functions, memory readers, near relatives of the useful ones, one to three
  arguments. Built separately for each seed. **Sizes 16 and 64.**
- **Tasks:** diffhop (|a-b| hops), maxmul (max(a,b)·c), remmul ((a mod b)·c), mul3 (a·b·c), trimul (tri(a)·b), trihop (tri(a) hops). Memory
  is always present. Seeds 0 to 4, 40 draws (duplicates removed).
- **Budgets,** every arm: 4 nodes, 30M choices, 10 billion steps per query **less all probing steps** (probing at most 100M), 900 s guard,
  as MID-MERGE-001. Judged on 60 fresh larger inputs by the script's own executor; per-operation no-op ablation.
- **Probe examples:** 8, evenly spaced over the size-ordered training draws.

| arm | offers |
|---|---|
| flat | all, shuffled |
| random | 4 at random (the first 4 of that order) |
| direct | the 4 that agree best with the answers alone |
| intermediate | the 4 best when their output may be combined once with an input or constant, or used as an address |
| pair | the 4 best by share of examples explained by one capability fed into another |
| paircost | as pair, ties to the cheaper (mean steps) |
| ordered | relevant first, then all (oracle) |
| subset | only the relevant (oracle) |
| none | nothing |

Ties follow one shuffled order, the same for every arm. **Structural similarity and learned relevance are not evaluated:** two past
tasks are too little history. An interface arm (argument counts, memory) was dropped: on development it filtered nothing.

## Marks (per arm and size, over 30 runs)

- **Passes** if its successes (exact 60/60) are at least 80% of subset's, and random's are at most half of the arm's.
- **Primary: pair at size 64.** direct, intermediate and paircost are secondary and compared with it. Not a tuning target: no
  arm, k or task is changed after the first evaluation run.
- **If subset succeeds in fewer than 20 of 30 runs** the experiment says nothing about selection and is reported so.

## What was seen before freezing

- Seed 100: all arms on `scale` and `far` (used for nothing above but the decision to drop interface); the two reference arms on 16
  candidate evaluation tasks. **Tasks were kept if subset succeeded and none failed:** the set favours what this search can solve.
  Dropped: summul (sumpre was not acquired), max3 (none solves it), fact (found but wrong), hopmax (found but wrong, 45/60), remhop (solved
  without rem).
- **Five three-call tasks (maxdiff, hopdiff, prodrem, sqdiff, maxhops): not acquired even by the subset arm, out of budget at three
  nodes.** Search, not selection, limits them. They are outside this experiment, so it says nothing about them.

## Known limits, stated in advance

- All six tasks are two calls in a chain, which is what **pair** tries. A pass shows cheap pre-search beats offering everything; it is not
  evidence that relevance was inferred, nor about tasks needing loops or three calls.
- Four tasks lie outside the arithmetic–traversal pair, though all use acquired arithmetic; mul3 calls one operation twice.
