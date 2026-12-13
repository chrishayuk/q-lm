# QLM-VINDEX-003: stages E and F repeated on DEL3-A4 (portability check of the newest candidate)

**Frozen 2026-12-13 07:53, before any of it is run.** Delivery asked for it at 07:53. DEL3-A4 is `delivery-2026-12-12/del3/a4/ckpt`, checkpoint `f5887d41`.
It is research only and must not be copied out: every artifact goes to the scratchpad and is deleted after the run.

**How A4 differs from DEL1N.** Same arrays, same stage order, same vocabulary. Different data: the exact counts (ctx, next and count, orders 2 to 5), `readout_refit_w`, `slots_lam`/`slots_lam_keys`, and the mixture
(k_base 0.65, w 0.35; mask g_seen 0.5108…, g_unseen -2.7634…).

**Method:** the same tools without change. `export.py` and `export_exact.py` on A4; `compose_exact.py` (it reads the settings from the checkpoint); native `composed_reference` at e955b97 (likewise).
The program is unchanged and only the data differs, so stages E and F's controls are not rerun.

| gate | passes if |
|---|---|
| A4-E1 | the 3a cut: every position has the same choice, every log-probability within 1e-12 of native |
| A4-F1 | the 3b cut: the same |
| A4-id | the A4 programs' structure is the same as DEL1N's, with different operand payloads and therefore different model ids |

Harness: a copy of last night's `dp3` (`dp3-night`, built on 0559fabdf/ec3d3a4f4), so this check does not depend on the rebase.

## Addendum: A4 at 3c (frozen 09:32, before it runs)
The same method with the slot stage (`compose_exact.py ... slots` at q-lm-vindex 95487e6, harness dp3 at larql 19cd553ed). It runs on both input sets.
**A4-G1:** every position has the same choice, and every log-probability is within 1e-12 of native (`composed_reference ... array slots` on A4), on `exact_inputs.json` and on `slot_inputs.json`.
Controls are not rerun, because the program is stage G's. The artifacts stay in the scratchpad and are deleted afterwards.
