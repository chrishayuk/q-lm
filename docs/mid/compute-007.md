# MID-COMPUTE-007: an abstraction discovered by counting, reused to acquire unseen programs (2026-12-02, pilot)

**Status: PILOT.** Code: `mid/compute007.py`. No neural network, no gradient. The only learning
operations are counting (mining) and search (MID-COMPUTE-004's).

## 1. Mining: a recurring structure found by counting

- **The data:** all 9 programs acquired from input/output in MID-COMPUTE-004.
- **Normalising:** each node is normalised by renaming data registers in order of first appearance
  (x0, x1, …), keeping the constants, and reducing its table of targets to a pattern: HALT, or
  which cells share a successor.
- **Counting:** normalised nodes are counted by how many different tasks contain them. No template
  is supplied.

**Result.** Exactly one pattern occurs in more than one task. It occurs in three:

```
x0 := x0 − 1;   if x0 < 0: HALT;  otherwise one shared successor      (pointer chasing, list maximum, multiplication)
```

This is "count down and stop", the loop-exit structure the three acquired programs share. Every
other node pattern occurs in a single program.

## 2. Reuse

- **Tasks.** Unseen tasks, none of which was used for mining, are acquired by MID-COMPUTE-004's
  search (operations ADD and SUB only; same budgets and example schedule):
  - **triangular numbers** n(n+1)/2;
  - **n²**;
  - **2^n**;
  - **sum of (x + 1)** over a list.
- **Arms:**

  | arm | constraint added to the search |
  |---|---|
  | none | the plain search |
  | abstraction | some node must be an instance of the mined pattern, its registers free |
  | control | the same, with a pattern from a single acquired program (similar size, loop-free) |

### Results

Solver seconds to acquire a program that is exact on 20 inputs at 100 and 1,000 (30 and 200 for
2^n). "—" means unsolved within the limits. `tables/overnight/compute007*.json`:

| task | seed | none | **abstraction** | control |
|---|---|---|---|---|
| triangular | 0 | 16.3 | **0.8** | 16.2 |
| triangular | 1 | 10.3 | **1.5** | 38.8 |
| triangular | 2 | 5.8 | **1.4** | 21.2 |
| n² | 0 | 14.9 | 9.6 | 79.7 |
| n² | 1 | 4.5 | 3.4 | 73.2 |
| n² | 2 | 8.7 | 28.7 | 375.1 |
| 2^n | 0 | — (808) | **23.6** | — (697) |
| 2^n | 1 | 110.1 | **13.9** | — (781) |
| 2^n | 2 | not run (the night's time limit) | | |
| sum of (x + 1) | 0 | — (637) | — (651) | — (859) |

1. **The mined abstraction makes acquisition cheaper where the natural solution contains it.**
   - Triangular numbers: 4–20× faster in 3/3 seeds.
   - 2^n: solved where the plain search failed (seed 0), 8× faster in seed 1.
   - Every program acquired with the abstraction is exact far beyond training.
2. **It is not a universal speed-up.** On n² the abstraction forces a 3-node program where a 2-node
   solution with a different exit test exists. It is faster in 2 of 3 seeds and 3.3× slower in the
   third.
3. **The control is never faster than no constraint, and often much slower** (n²: 5–43×; 2^n:
   unsolved). So the gain is specific to the mined, recurring structure, not an effect of adding
   any structural constraint.
4. **It does not rescue a task that needs a larger program.** Sum of (x + 1) needs 4 nodes, and the
   4-node query times out in every arm. With the abstraction, 2-node programs were ruled out 15×
   faster (0.98 s against 14.7 s).

## What this shows, and what it doesn't

- **Shown:** a structure found by counting over independently acquired programs (never named or
  supplied) can be reused to acquire unseen programs faster, more than a matched control can.
  That is the first evidence in this programme of a learner getting better at acquiring
  computation because of computation it acquired earlier.
- **Not shown:**
  - that this generalises across many tasks (4 tasks, 3 seeds, a pilot);
  - that the learner decides when to apply the abstraction. Here it is applied to every unseen
    task, and n² shows that is sometimes wrong;
  - that the abstraction reduces stored size. This is a search constraint, not yet a stored
    reusable subgraph that programs call.

Solver times on a shared, heavily loaded machine vary up to about 2× between identical runs, so
only large ratios are meaningful.

## Reproduce

```sh
python3 mid/compute007.py C004_RESULTS.json [...] OUT.json          # tasks tri, sum_plus, seed 0
C007_TASKS=tri,square,pow2 C007_SEEDS=0,1,2 python3 mid/compute007.py C004_RESULTS.json [...] OUT.json
```
