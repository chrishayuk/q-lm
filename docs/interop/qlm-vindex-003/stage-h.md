# QLM-VINDEX-003 stage H: fitted parameters as operands (frozen before any run, 13 Dec about 12:05)

**Owner decision (13 Dec about 11:25):** mixture weights and other learned parameters must be explicit operands. Refitting should change operand and artifact identity, not the identity of the computation.

**Change:** the composer (`compose_exact.py`, `slots_program.py`) stops writing model parameters into definitions as constants. Each one becomes a scalar f64 operand, passed to its definition as an argument:
- mix: `mix.k` (k_base), `mix.w` (w), `mix.floor` (floor);
- mask term: `m.g_unseen`, `m.g_seen`;
- slots: `g.recency`, `g.rho`, `g.a`, `g.b`, `g.post_k`.

**What stays a constant, and why:** 0, 1, −1, 2 (structural); 1e-300 (the engine's fixed floor in code, not a model setting); 1/C (derived from the class count, a shape); the label, question and END token ids (vocabulary facts, identical between DEL1N and DEL3-A4; recorded as an open question).

The controls become operand edits: exchanged (k ↔ w), product (k = 1), g_exchanged, and no_hop (rho = 0). no_hop no longer replaces a definition.

**Models:** DEL1N (`del1-nr7-em`) and DEL3-A4 (`del3/a4/ckpt`), at cuts 3a, 3b and 3c. The harness is `declared_program` at larql 66b878b3a.

| gate | passes if |
|---|---|
| H1 | at every cut, for both models: G1's criterion (the same choice as native at every position, every log-probability within 1e-12) on exact_inputs, and at 3c also on slot_inputs. Native traces are regenerated from the same checkpoints by `composed_reference` |
| H2 | at every cut, DEL1N's and DEL3-A4's `program` sections are equal as JSON. The model ids differ. The operands that differ are listed, and every fitted scalar above that differs between the models appears among them |
| H3 | the operands are read: the controls `product` (3a), `g_exchanged` (3b) and `no_hop` (3c), as operand edits, each fail H1 on DEL1N on exact_inputs |

**Not claimed:** H says nothing about slot failure semantics or native state, which stay unqualified (slots remains partial). G3 and Gb3 stand as reported.
**Bounds:** through memrun; 2 threads, 10 GB, 60 minutes for each job.
**Predictions:** H1 and H3 pass. H2 passes if nothing else in the program depends on the checkpoint; if it fails, the differing keys name what still does.

**Amendment 1 (12:20, before any gate ran):** the harness is `declared_program` built at 19cd553ed (scratch `dp3`), not 66b878b3a. The 66b878b3a build waited about 40 minutes for the shared build slot without being admitted. The two differ only in `write_at`'s cost accounting and the names of its refusals, and neither enters any gate here: no gate depends on a budget refusal or an error name. Gates, inputs and tolerances are unchanged.
