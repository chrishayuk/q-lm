# MID-COMPUTE-009: native exact-execution acquisition, against the Z3 reference (2026-12-02)

**Status: DEVELOPMENT RESULT.**
- 5 seeds per task, on MID-COMPUTE-004's tasks, examples and extrapolation tests.
- The tests had been seen before one learner choice (§3) was made, so this is **not** a sealed
  confirmation.
- No neural network and no gradient: learning is search over executable graphs against
  observations.

## What runs where

- **Acquisition:** the engine (`qlm`, crate `qlm-synth`, branch `compute/propagate`). This harness,
  `mid/compute009.py`, builds the requests and scores the results.
- **Same evidence as MID-COMPUTE-004:**
  - the same generators, seeds, 4 smallest distinct-size starting examples and 90-example pool;
  - the same step bound T = 4·size + 6;
  - the same operation sets, MUL included for factorial, power and 3a + b + 1;
  - the same extrapolation tests, scored by the Python reference executor;
  - up to 4 nodes.
- **The search:**
  - The examples are executed on a partial program graph, and a choice is made only where an
    execution reaches something undefined: a new node's instruction, or a successor.
  - After every choice all examples are advanced, and the branch is abandoned as soon as any
    example fails.
  - **Each node's control is kept undecided,** as the set of controls still consistent with
    what the examples did there (exact; see `qlm-synth/src/partial.rs`). This is what made it
    fast: list maximum went from about 1 billion expansions per query to about 10 million.
  - Candidate instructions carry only provably redundant forms removed. Acceptance is on the exact
    engine; counterexamples are added smallest first, and fewer nodes are preferred.
  - A case no example observed stays an **empty cell**: at test time it counts as a failure,
    never a guess.

## Results (5 seeds each; `tables/compute009/`)

| task (operations) | Z3 reference, seed 0 | native: found | native: exact on every test | native: solver s, median (max) | nodes |
|---|---|---|---|---|---|
| multiplication from ADD/SUB | 83.5 s, solved | 5/5 | 5/5 | 0.03 (0.05) | 2 |
| a + b + 1 | 1.8 s | 5/5 | 5/5 | 0.00 | 2 |
| 2a − b | 4.0 s | 5/5 | 5/5 | 0.01 | 2 |
| 3a + b + 1 (ADD/SUB/MUL) | 807 s, 4 nodes | 5/5 | 5/5 | 1.0 (2.3) | **3** |
| list sum | 277 s | 5/5 | 5/5 | 1.2 (2.1) | 3 |
| pointer chasing | 314 s | 5/5 | 5/5 | 2.8 (12.0) | 3 |
| GCD (ADD/SUB/MOD) | 778 s | 5/5 | 4/5\* | 7.2 (17.5) | 3 |
| list maximum | 110 s | 5/5 | **4/5** (reuse-first) · 0/5 (halt-first) | 13.9 (21.9) | 3 |
| **factorial** (ADD/SUB/MUL) | **unsolved** (929 s) | **5/5** | 5/5 | 1.5 (1.7) | 3 |
| **power** (ADD/SUB/MUL) | **unsolved** (1,067 s) | **5/5** | 5/5 | 8.2 (11.7) | 3 |

Native timings are for the reuse-first prior (§3). The halt-first timings are within about 20%.
\* GCD seed 2 scores 0.95 at 10^12: one input exceeds the test's step budget, as with Z3's program
(the proof in `mid/lean/AcquiredGcd.lean` shows why such programs can take time linear in b).

1. **Every task, including factorial and power, is acquired from input/output alone in seconds.**
   - Z3 failed factorial and power because bit-blasting a multiplier over a long unrolling is
     expensive. Exact execution has no such cost: MUL is one machine operation.
   - That earlier failure was a property of the solver, not of the evidence or the representation.
2. **The native learner finds smaller programs where Z3 stopped at a larger one.** For 3a + b + 1 it
   finds 3 nodes against Z3's 4.
3. **Timings are not a controlled comparison:**
   - The Z3 runs were on a heavily loaded machine overnight, with one seed, and predate the fix to
     its symmetry breaking (`2f734f6`).
   - The ratios are large (from 10× to more than 1,000×), but only order of magnitude is claimed.

## 3. The prior matters where the evidence is thin: list maximum

- **The default order failed systematically.** The first order tried HALT first whenever the
  answer was already in place. Its maximum programs halted when the current element equals the
  running maximum, which is wrong on repeated values. That happened in all 5 seeds (0.55–0.90 at
  length 100).
- **Why the evidence didn't catch it.** The 90-example pool (lists of length ≤ 6, values 1–99)
  rarely contains a repeated maximum. Nothing in it contradicts halting there, so the order
  decided.
- **The change: a description-length prior.** Prefer a successor the node already uses (fewer
  distinct transitions), then HALT, then other nodes. It is an explicit, caller-supplied setting
  (`order`), and both orders are kept. With it:
  - list maximum is exact in 4/5 seeds;
  - every other task and seed is unchanged.
- **Seed 1 still fails:** its evidence is consistent with early halting under either prior.
  Evidence fixes that, not priors: MID-COMPUTE-003's discriminating queries, asking the oracle
  where consistent programs disagree, are the mechanism to port next.
- **The tests had been seen** when this change was made. A sealed run with fresh seeds is required
  before claiming it.

## What this changes

- **The search-cost bottleneck is gone for programs of this size.** The search now runs directly
  over executable graphs (what MID-COMPUTE-008 recommended), in the engine.
- **The next steps are the ones the search cost blocked:**
  - promoting acquired programs to reusable structure, for composition;
  - discriminating queries for thin evidence;
  - sealed confirmation.

## Reproduce

```sh
cargo build --release -p qlm-synth                     # in the qlm checkout (branch compute/propagate)
QLM_SYNTH=<qlm>/target/release/qlm-synth C009_SEEDS=0,1,2,3,4 C009_ORDER=reuse_first \
    python3 mid/compute009.py OUT.json mul_by_add sum max hop gcd inc_sum double_diff expr fact pow
```
