# Engine repoint to qlm main, 2026-12-02

q-lm now uses the canonical engine checkout, `~/chris-source/qlm` main at a7755e3 (after PRs #9 and #10).
- **Python extension:** `target/pyrepr/qlm.so`, built with `PYO3_PYTHON=python3` and staged through
  `target/pyrepr-dev`, then copied and moved into place.
- **CLI:** `target/release/qlm`.

## Where the paths are set

- **One root:** `QLM_ENGINE`, default `~/chris-source/qlm`.
- **Overrides:** `QLM_REPR` for the extension directory and `QLM_BIN` for the CLI.
- **Files changed:**
  - `v6/qexp.py`, which defines `ENGINE_DIR`;
  - the engine-revision lookups in `lcurve.py`, `attnscale.py` and `tools/check_arch.py`;
  - the CLI and extension defaults in `derive_ctx.py`, `derive_ctx100k.py` and `story_gen_night.py`.
- **Historical records are unchanged.** Results and protocols still name the build they used (for example,
  `qlm-engine-track` at bab53ad).

## Parity, old build against new

The old builds were `qlm-engine-track` (bab53ad) for the extension and `qlm-ctx` (a1affc7) for the CLI. The check is
`tools/engine_parity.py`.

| check | 10k | 100k |
|---|---|---|
| native attention against the NumPy reference (states, loss, gradient; att, fit and select splits) | 2.2e-16 / 0 / 1.3e-14, identical in both builds | identical in both builds |
| select attention states, old against new | 0 (bit-identical) | 0 (bit-identical) |
| recorded model's select bits (native readout) | 5.193624813831, both builds (recorded 5.193624813830677) | 4.551671543321, both builds (recorded 4.551671543320948) |
| HMM occurrence roles: engine `qlm.Hmm.forward` against `v5/hmm.py` (300 select sentences) | 2.4e-15 | 5.9e-15 |
| HMM roles, old build against new | 0 | 0 |
| CLI `qlm block generate` (4 samples, seed 7) with checkpoints `day-100k-BCh40-pen-T`, `ctx100k-H1@10-T` (role block) and `ctx10k-H1@10` | – | byte-identical output from the old (`qlm-ctx`) and new CLI for all three |

The default path, with no environment variables set, loads the new build and reproduces 5.193624813831.
`tools/check_arch.py` passes against qlm main: no neural dependencies on the model path.

## Not done here

- **Consolidating the duplicate HMM:** the Python `v5/hmm.py`, `qlm-train::hmm` and `qlm-block` RoleFilter. The
  engine's `qlm.Hmm` now has a recorded parity check against the Python reference (above), which is the
  prerequisite.
- **Separating learning from inference** in the engine.
- **Prototype docstrings:** 77 of the 106 `v6` scripts do not yet name their qlm module.

## Update: rebuilt after the language-model cleanup (qlm PR #12, main 5a5a412)

PR #12 changed the engine's layout:
- `qlm-train` and `qlm-decode` are removed.
- The HMM is now `qlm-block::hmm`, the single forward filter, which the role block also uses.
- Learning code is in `qlm-block::fit` (`attention`, `values`, `hmm`).
- The readout objective is in `qlm-block::readout::linear`.
- The signed decoder is in `qlm-graph::decoder`.
- Provenance and intervention names replace trace and replay inside qlm-block.
- The Python names and the CLI are unchanged.

The canonical `target/pyrepr/qlm.so` and `target/release/qlm` were rebuilt from 5a5a412. Parity against the original
builds is again bit-identical:
- `engine_parity.py compare old main2` exits 0;
- the select bits are 5.193624813831 and 4.551671543321;
- CLI generation md5s are unchanged;
- the engine's own suite passes 169 tests, plus its Python parity tests.

The prototype-status tags and `docs/architecture/prototype-inventory.md` now use the new module paths.
