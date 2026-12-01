# Frozen bases for mid-training

Mid-training reads a base. It never writes to it, refits it or copies it. Each base is identified
by its checkpoint id: the sha256 of its manifest's canonical content (`v6/ckpt.py`). `load`
re-verifies every array's sha256. A mid-training result names the base it ran against.

| base | checkpoint | checkpoint id | vocab sha256 | engine | notes |
|---|---|---|---|---|---|
| **v1** (2026-12-01) | `ckpt/day-100k-BC-pen` | `a6ebad5b481a1346d3e5baf683a9b7336e5d88302908d293012a20098cfbc2c7` | `04c64ac6…cafbf3` (8,525 words) | qlm main bab53ad | F1 block, d 64, learned BC attention, penalised readout (λ_w 1e-6, λ_b 1e-5); 100k TinyStories sentences; select 4.6527 (EXPLORATORY, day report 2026-12-01). The pre-training session agreed to this choice. |

- manifest.json sha256: `45cd58044e69de1b9cd42642096e88f7d805d67e9eac814c2d80c0924c7961f3`.
- Later bases (v2, v3, …) are added when pre-training produces a better checkpoint. The
  mid-training suite is then rerun against each, filling the comparison matrix in
  [programme.md](programme.md).
- **Which parts of a base each experiment reads is stated per experiment.** MID-MATH-001 reads
  only `ein` (the input embeddings, 8,527 × 64) and `vocab.txt`. It does not read the contextual
  attention states or the readout.
