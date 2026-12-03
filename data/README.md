# Data

Not in git, except this file and the record of the sealed split.

**Old names.** Until 3 December 2026 each folder sat at the top level of the repository: `data-<x>`
is now `data/<x>`, and the original `data/` is `data/base/`. Results, logs, launch scripts in
`runs/` and checkpoint manifests keep the names of their time. Manifests still record the old names
(`ckpt.recorded` in `v6/ckpt.py`), because their content fixes the checkpoint id.

| folder | holds |
|---|---|
| `base` | the first corpus (constructed English) and the transformer baselines on it |
| `centre`, `left`, `right` | constructed recursion corpora and their baselines |
| `v3`, `sem1` to `sem6`, `-v3`, `-byperson` | constructed corpora for the knowledge and semantics experiments |
| `ts` | TinyStories, prepared by `tools/ts_prep.py`, with embeddings, HMMs and baselines |
| `ts-sel`, `ts-mp` | TinyStories selection stories; minimal pairs |
| `ts-c3`, `ts-c4`, `ts-c5` | TinyStories confirmation splits. **`ts-c5` is sealed:** use only `v6/splits.py`, at the protocol's confirmation step |
| `mid` | the mid-training data |
