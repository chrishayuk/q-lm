# QLM-VINDEX-003 stage A5: DEL3-A5 through 3a-3c (frozen before any run, 13 Dec about 12:25)

**Target:** DEL3-A5, frozen and read-only at `qlm-archive/experiments/delivery-2026-12-12/del3/a5/ckpt` (checkpoint id 30d2be7e…; the native self-contained copy is `del3/native/a5-15facb9`, 92089c62…). Delivery (about 12:20) says it has A4's 91 array names and no new stage; only the exact-memory count arrays differ (counts rebuilt with 527 more answer pairs).
**Method:** the stage H composer (fitted parameters as operands), unchanged; the harness `declared_program` at larql 66b878b3a; native traces from `composed_reference` (qlm e955b97) on the same checkpoint.

| gate | passes if |
|---|---|
| A5-1 | at 3a, 3b and 3c, G1's criterion (the same choice as native at every position, every log-probability within 1e-12) on exact_inputs, and at 3c also on slot_inputs |
| A5-2 | at each cut, A5's `program` section equals DEL3-A4's (from stage H) as JSON: no new code, data only |
| A5-3 | at each cut, the operands that differ from A4's are only exact-memory data (names under `x.`) |

**Run after stage H** (it needs stage H's A4 artifacts and its composer). If stage H fails, A5 is not run until the cause is known.
**Not claimed:** slots stays partial (failure semantics and native state unqualified). Reading the checkpoint with the e955b97 reader is assumed; a read error is recorded, not worked around.
**Bounds:** through memrun; 2 threads, 10 GB, 60 minutes.

**Amendment 1 (12:20, before any gate ran):** the harness is `declared_program` built at 19cd553ed (scratch `dp3`), not 66b878b3a. The 66b878b3a build waited about 40 minutes for the shared build slot without being admitted. The two differ only in `write_at`'s cost accounting and the names of its refusals, and neither enters any gate here: no gate depends on a budget refusal or an error name. Gates, inputs and tolerances are unchanged.
