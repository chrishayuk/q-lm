# Overnight mid-training report, 2026-12-03 (02:15Z to 06:40Z; five hours allowed)

## 1. Summary

- **Main result (pilot):** programs that two learners acquired separately, put together unchanged, made two new tasks
  acquirable (5/5 and 4/5 seeds), with both operations needed. Either library alone, irrelevant capabilities and primitives:
  0/5 on both, all `out_of_budget`, not ruled out. ([merge-001](merge-001.md))
- **It does not scale as it stands.** With the useful operations listed last, search fails from 8 capabilities up; with them
  first, it holds to 16. The step budget is what stops it.
- **Sealed confirmation:** 8 of 10 tasks pass. List maximum and GCD fail. ([confirm-009](confirm-009.md))
- **COMPUTE-010:** factorial 5/5; power 2/5, which fails its mark.
- **Twelve engine defects** were reproduced or found by reading, and fixed; the earlier results re-run on the fixed engine are
  unchanged.

## 2. Experiments

| experiment | outcome | where |
|---|---|---|
| COMPUTE-010, five seeds | factorial 5/5 promoted (controls 0/5, found but wrong); power 2/5 (3 out of budget), controls 0/5 out of budget; all 10 multiplications qualified; factorial's seeds are nearly one experiment | `compute-010.md` |
| COMPUTE-011, call costs | below | `compute-011.md` |
| M3 part A | passes both tasks | `merge-001.md` |
| scaling | complete, 52 runs | `merge-001.md` |
| generations | partial: `farfar` 4/5 (one call of `far` suffices, two calls not tested); `farscale` not found, two seeds, incomplete | `merge-001.md` |
| CONFIRM-009 | 8/10 | `confirm-009.md` |

**Not run:** sealed confirmation of COMPUTE-010 (protocol not written; needs a budget fixed on development tasks), sealed M3,
other M3 domains, TinyStories.

## 3. Engine: defects and historical validity

Ten defects reproduced and fixed, two found by reading or review and fixed (table in
[compute-engine-contracts](compute-engine-contracts-2026-12-03.md)). Fixed in PR #17 (209 workspace tests passed, 0 failed, 4
ignored; the whole stack at #20: 234 passed, 0 failed, 4 ignored; clippy and fmt clean).

**Historical results.** COMPUTE-009 (100 runs) and COMPUTE-010 (40 runs) re-run on the fixed engine: every outcome identical; only
step totals moved (one unsuccessful power query ended one choice earlier). The spliced-reuse and early development runs
were not re-run. **Newly found here, not fixed:** the engine's `MOD` is Euclidean; the Python reference refuses negative
dividends. Only GCD, of the tasks used here, is affected (it changes no verdict).

## 4. Call costs and caching

Over 99.8% of calls repeat an earlier one; 0.1–0.2% of calls run to their allowance and take 67–74% of steps in calls. Call memory
at 2^18 slots: 94–96% of steps not executed, 5 to 9 times faster, 20 MB, and identical status, choices, steps and programs at every
size. It changes execution cost, not which searches succeed. Calls that read memory are not remembered.

## 5. Memory interface, identity, M1, M2

PRs #19 and #20. M1 and M2 hold on constructed libraries: 100 random pairs (both orders, re-merge, no rebinding, tampered or incomplete
documents refused), 12,000 canonical-against-original executions identical, 2,000 disguised programs given the same identity.
Merging in either order was identical in all five M3 seeds. Engineering checks, not evidence of learning.

## 6. Supplied and acquired

- **Supplied:** the operations ADD and SUB (and reads), the frame and constants, node limit, budgets, call allowance, interfaces,
  the search order, the examples' generators, and which capabilities are in a library and in which order.
- **Acquired from examples:** every program (multiplication, traversal, the tasks), and which operation is called where.
- **No neural network or backpropagation** in acquisition.

## 7. Hypotheses

| | |
|---|---|
| supported (pilot) | separately acquired operations combine into a new capability in the same budget; call memory is transparent |
| rejected | power by promotion in 4 of 5 seeds; a flat list of capabilities holding past 8–16 whatever the order; sealed GCD, sealed list maximum |
| unresolved | M3 on sealed or less favourable tasks; two-call generations; `farscale`; whether failing arms fail at three or four nodes for want of budget; selection; TinyStories |

## 8. Commits, binaries, reproduction

- qlm PRs, open, to merge in this order: #17 (1d65c93), #18 (a492657), #19 (0611c23), #20 (cf28354).
- Binaries (sha256): fixes 5548913b04b4, cache 94c1213d059f, memory d47cd864e1fb, capability 69f2c3b22378.
- q-lm commits: 34e81e6, 78deb36, 6131f94, 5b660ea, 5879b5d, 6ae97f1, aac6d0e, 6601095.
- Reproduce, with `QLM_SYNTH` set to the capability binary (built from cf28354 with `cargo build --release -p qlm-synth`):

```
python3 mid/merge001.py OUT.json m3
M001_SEEDS=0,1 python3 mid/merge001.py OUT.json scale
python3 mid/merge001.py OUT.json gen
python3 mid/confirm009.py acquire data/mid/confirm009 OUT.json
QLM_SYNTH=<a492657 build> PROBE=<instrumented build> python3 mid/compute011.py OUT.json
```

## 9. Resources

Two CPU cores at nice 10, no GPU; peak memory 20 MB per search (272 MB at the largest call memory). The M3 queue ran 03:36Z to 05:02Z.
One minute of queued work was discarded when the remaining jobs were reordered; compiles and development tests briefly
used more than two cores. All owned jobs stopped at 06:29Z.

## 10. Deviations

The frozen marks and budgets were not changed. Generations ran out of protocol order and partly (see its section); the sealed
acquisition ran before scaling, not after. One compute-011 measurement per cell.

## 11. Recommended next

1. **M3 with the tasks harder to favour** (two calls of the same acquired operation; more than two nodes), then sealed.
2. **A selection mechanism,** against the scaling table as baseline. It should beat order "last" without being told the order.
3. **One `MOD` contract** for the engine and the reference, and development examples covering ties (max).
4. Review and merge #17 to #20.
