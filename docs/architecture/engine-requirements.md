# Engine requirements from the research tracks

The single list of engine changes the research tracks need. The convergence owner implements them in the engine
(`chrishayuk/qlm`); the research tracks add requirements here instead of building competing mechanisms.

| # | date | from | requirement | status |
|---|---|---|---|---|
| 1 | 2026-12-08 | pre-training (ARCH, qlm-d8) | Prompt encoding inserts END inside a single dialogue line (`" can i play ? " she asked .` gets END after the closing quote); training lines never contain it. Encoding must be line-level: one line is one sequence. Affects generation and benchmark prompts wherever a line is encoded (`v6/engine_candidate.py` words/encode; check the engine `TextLayer` path too). | open |
| 2 | 2026-12-08 | pre-training (ARCH, qlm-d8) | Engine vs numpy GenModel story read differ by up to ~0.08 nats per sentence with context (exact with empty context). A parity defect until explained. | open: diagnose |
| 3 | 2026-12-08 | mid-training (convergence) | Acquisition and library merge in-process through `qlm.capabilities` (no subprocess to the `qlm-synth` binary). | in progress (engine/acq) |
| 4 | 2026-12-08 | mid-training (convergence) | Execution-mode accounting through `qlm-python`, one vocabulary with graph provenance. | in progress (engine/modes) |

Do not clean (pre-training, as of 2026-12-08): `runs/pre/*`, `runs/archk/*`, `runs/explore/bnd005-archk-*.npz`,
`runs/archd/*`, `runs/explore/archd-*`, and the dv3 lineage files (`bnd005-dv3-ro100k.npz`, `bnd001-PREV@H2xLR.npy`,
`blk001-norm.npz`, `blk001-INT.npy`, `runs/pre/dv3ro-nostory.json`).
