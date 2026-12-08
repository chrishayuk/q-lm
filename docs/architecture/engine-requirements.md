# Engine requirements from the research tracks

The single list of engine changes the research tracks need. The convergence owner implements them in the engine
(`chrishayuk/qlm`); the research tracks add requirements here instead of building competing mechanisms.

| # | date | from | requirement | status |
|---|---|---|---|---|
| 1 | 2026-12-08 | pre-training (ARCH, qlm-d8) | Prompt encoding inserts END inside a single dialogue line (`" can i play ? " she asked .` gets END after the closing quote); training lines never contain it. Encoding must be line-level: one line is one sequence. Affects generation and benchmark prompts wherever a line is encoded (`v6/engine_candidate.py` words/encode; check the engine `TextLayer` path too). | open |
| 2 | 2026-12-08 | pre-training (ARCH, qlm-d8) | Engine vs numpy GenModel story read differ by up to ~0.08 nats per sentence with context (exact with empty context). A parity defect until explained. | resolved 2026-12-08: not the story read (base logits agree to 2.8e-14 with context). The residual was the checkpoint's sentence-opening operator, which the nostory spec could not switch off. Engine: `with_story_params(opening=)` (0 removes it; engine/integ). Research: `test_pre01.py` per-token parity at 1e-9 (6493915) |
| 3 | 2026-12-08 | mid-training (convergence) | Acquisition and library merge in-process through `qlm.capabilities` (no subprocess to the `qlm-synth` binary). | in progress (engine/acq) |
| 4 | 2026-12-08 | mid-training (convergence) | Execution-mode accounting through `qlm-python`, one vocabulary with graph provenance. | in progress (engine/modes) |
| 5 | 2026-12-08 | pre-training (ARCH, qlm-d8) | A frame's row t predicts token t (its current word is token t-1). `hist.Hist` src (ARCH-K contextual keys/values) and `GenModel.push`'s `Xs[keep]` use the state before each source word. Any engine port of contextual keys/values must take the row whose current word is w_j (ARCH-D uses row j+1). | noted (research-side; constrains a future port) |
| 6 | 2026-12-08 | pre-training (ARCH, qlm-d8) | A dense per-node feature vector (f64, fixed width per graph) on token nodes, written by a block pass; an `Address` that scores nodes by q·Kx over those vectors and a read that returns node vectors (not lexical rows). Evidence: ARCH-D (`docs/results/archd-2026-12-08.md`): reading block-1 output states with static addressing carries the whole second-read effect (ARCH-S causality 0.33→0.86 against a shuffled-state control's 0.00). Open for the user: the vector is the block-1 output written per token as the document is pushed. Sequenced after #70. A numpy spike with exact arithmetic and a parity fixture comes from pre-training. | open (research spike first) |

Do not clean (pre-training, as of 2026-12-08): `runs/pre/*`, `runs/archk/*`, `runs/explore/bnd005-archk-*.npz`,
`runs/archd/*`, `runs/explore/archd-*`, and the dv3 lineage files (`bnd005-dv3-ro100k.npz`, `bnd001-PREV@H2xLR.npy`,
`blk001-norm.npz`, `blk001-INT.npy`, `runs/pre/dv3ro-nostory.json`).
