# R28 copy read and log-valued rows: portability check (source reading, 13 Dec evening)

**Target:** qlm main 18c05eb (#120): `qlm-block/src/copy_read/`, the distribution-step hooks `prepare`/`settle` (`cycle/distribution.rs`), and `qlm-wgraph` `declare_dense_log`.

**Method:** source reading only; nothing was built or run. There is no function named `apply_writes` on main. The graph writes are the operator's `prepare` and `settle`, each returning dense rows and at most one edge on a Token node (`Settlement`).

| Mechanism | Declared form | Representable? |
|---|---|---|
| Per-Token rows written by `prepare` (projection, address row) and `settle` (running evidences, gate) | One append region per row type, one row per Token | Yes |
| Candidates: earlier places of a listed origin, not the unknown word | Masks from shifted comparisons. The origin is the provenance gap of R30 | Yes, **except origin (R30 incompatibility 1)** |
| Address: softmax of −‖q_j − q_t‖², max-shifted | sub, square, contract, max, exp, sum | Yes |
| Copy distribution: weights summed onto follower words | group(Sum) keyed by the follower | Yes |
| Gate features: entropy with `l.max(floor)` (−∞ safe), log of the largest mass, matched-two | Existing maps and reductions; the floor keeps −∞ out of 0·(−∞) | Yes |
| **Gate above threshold → (1−g)p + g·d, else the input row bit for bit; no reading → the input row** | There is no conditional. Mask arithmetic would be wrong here, because a row holding −∞ gives 0·(−∞) = NaN. A faithful form: concat [row, mixed] and `take` the row chosen by bucket(gate − threshold), which is bit-exact. The tie (`>` vs the bucket's edge rule) must be fixed explicitly | Yes, with care; a declared select/where would be cleaner |
| Settle edge: one `read` edge from the new Token to the copied place, with its weight, only when the gate opened | No edges. It could be an append region of (destination index, weight) with an explicit absent marker. That is a typed relation flattened to rows | **Incompatibility 4:** typed edges (N2 row). Representable but not faithful |
| Log-valued dense rows (−∞ allowed, never summed) | f64 holds −∞, but there is no log-valued kind, so a sum is not refused | Semantic gap, noted 13 Dec in differences |
| Reductions: numpy pairwise; ordered matrix products | Ascending only | Tolerance parity, not bit parity (R30 incompatibility 2) |

**Conclusion:** the arithmetic and the per-Token state map onto existing operations. Three things fall short of faithful representation, all N2 typed-graph items and none built: per-token origin, typed edges, and log-valued kinds. The gate's either-or is representable bit-exactly with concat and take, but it is the first place where a declared conditional select would remove a trick. If the owner wants one, it is a candidate op for discussion, not proposed here.
