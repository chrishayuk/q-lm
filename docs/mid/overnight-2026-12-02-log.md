# Overnight run log, 2026-12-02 (esoteric-35)

- **Window:** 00:58Z to 05:58Z. No new substantial experiments after 05:28Z.
- **Ownership:**
  - q-lm `mid/`, `docs/mid/`, `runs/mid/`.
  - The engine worktree `~/chris-source/qlm-alu` (`engine/alu`, PR #10 at 33cd2e2, not merged: merge blocked by permissions), and any new `engine/graph-*` worktree.
- **Compute:** at most 2 cores at nice 10, every job bounded with `perl alarm`, no GPU or MLX. Coordination messages go to esoteric-f0.

## Timeline
- 00:58 Start. Proposed the split of files and CPU to esoteric-f0.
- 01:02 COMPUTE-003 done (85f5976). Starting COMPUTE-004 (I/O-only acquisition).
- 01:17 COMPUTE-004: z3 bit-vector search over k-node rule graphs, CEGIS; two jobs launched (seed 0).
- 01:26 COMPUTE-004 relaunched: QF_BV encoding, symmetry breaking, 300s per k, 4 diverse start examples. Engine: enforced trace bound written (uncompiled).
- 01:27 COMPUTE-004: mul_by_add (ops ADD/SUB only) DISCOVERED from 4 I/O examples, 2 nodes, 83.5s; exact at n=100 and n=1000.
- 01:43 COMPUTE-004: expr solved (4 nodes, 807s); fact UNSOLVED (k=2..4 unknown at 300s after 1 counterexample). COMPUTE-005 (rebind by bijection search): direct 0.00-0.17 on permuted layouts (1.00 only where the task is symmetric), rebind 1.00 with 1-3 I/O queries, extrapolation exact; relearn reference 83.5s / 807s.
- 01:51 COMPUTE-004: sum (3 nodes), hop (3), max (3, branching) solved from I/O; exact at 100-1000. Library-building job (inc_sum, double_diff) launched.
- 02:01 pow UNSOLVED (MUL bit-blasting; sat at k=3/4 but overfit, then unknown). inc_sum, double_diff acquired (1.8s, 4.0s). COMPUTE-006 launched (seed 0).
- 02:14 gcd SOLVED from I/O (3 nodes, 8 examples, 778s): a correct non-Euclid mod+subtract hybrid; exact on all 59x59 small pairs; 1/20 budget exhaustion at 1e12 (resource, not wrong). pow_noMUL/none UNSOLVED 738s. COMPUTE-007 launched.
- 02:50 COMPUTE-007 run 1: tri none 7.9s / abstraction 0.4s / control 8.0s; sum_plus unsolved in all arms (k=4 times out). Run 2 launched: tri, square, pow2 x seeds 0-2.
- 03:45 COMPUTE-007 run 2: tri abstraction 4-20x faster (3/3), square mixed (abstraction forces 3 nodes), pow2 abstraction solves where none fails (seed 0) or 8x faster (seed 1), control never helps. COMPUTE-006 restarted (c): library probing + out-of-range sentinel.
- 04:18 Engine: trace-memory bound enforced (qlm-step Budget.trace_bits), 52 tests pass, branch engine/trace-bound (stacked on PR #10, no PR opened).
- 04:51 Lean: acquired multiplication program PROVED correct for all n (Nat), k (Int) (mid/lean/MulByAdd.lean, core Lean 4.36, no sorry); transcription checked against raw encoding.
- 05:22 All MID jobs stopped. COMPUTE-006 inconclusive (arms cut off). Final report: overnight-2026-12-02.md. Resources released.
