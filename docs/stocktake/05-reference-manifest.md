# Frozen reference manifest (2026-12-08)

The references that must still reproduce after the consolidation. Nothing here may be changed. Each rerun is compared
against these numbers.

## R1: pre-training reference, cand-cr1-em (Python research stack over the engine)

- **Code:** q-lm-arch, tag `cand-cr1-em`, commit `acd9922` (tag created 2026-12-08).
- **Spec:** `docs/tables/explore/candidates/cr1-em.json`.
- **Frozen hashes:** `cr1-em.FROZEN.sha256`. All 7 files verified OK on 2026-12-08.
- **Spec chain:** dv3-ro100k-engine → kn5qa-w0.3 → kn5qa-ent → st-mix4em → ov-st-mix4em → nr7-em → cr1-em.
- **Untracked artifacts it needs:**
  - fitted files under `runs/explore/` (610 MB in total);
  - the q-lm checkpoint `ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR`.

  The hashes cover them. Git does not, so they need an archive copy (see the gaps below).
- **Scores:** bench `results/full/cand-cr1-em`. These results are uncommitted and come from a dirty tree, `0822dd6-dirty`.

| metric | value |
|---|---|
| TinyStories word perplexity (smoke, val 0–49) | 19.68 |
| bAbI generative, babi25 | 37.4% |
| bAbI-where 1/2/3 (forced choice) | .797 / .699 / .397 |
| arithmetic, pinned / fresh | 90.2% / 90.5% |
| SVAMP / GSM8K flexible | 17.0% / 1.29% |
| LAMBADA / ARC-Easy | 4.46% / 26.73% |
| PrOntoQA / CLUTRR (smoke) | .54 / .056 |

## R2: earlier frozen candidates (tags exist)

| tag | commit | status of the hashes |
|---|---|---|
| cand-nr7-em | fec6c71 | All files verify at the tag. The working tree's `lamdev.py` has changed since; it gained the collread dispatch. |
| cand-nr6-em | 75b5411 | Verify at the tag. |
| cand-nr3-em | ac95227 | Verify at the tag. |

To reproduce one of these, check out its tag. Do not use the working tree.

## R3: native engine reference

- **Model:** nr7-em loaded natively through `engine/compose-checkpoint`, commit 37da998 (draft #66). The checkpoint is in `qlm-nr7/target-ckpt/nr7-em` (260 MB).
- **Parity against R2 nr7-em:** every metric is equal except ARC-Easy, where the native run scores .2677 against .2673. That is one item, and `samples_sha256` differs, so the parity is not exact.
- **Published checkpoints:** qlm-bc and qlm-fr, through `qlm.pull`. Release v0.2.2 is at main `3fecaa7`.

## R4: mid-training reference

- **MID-CURRICULUM-001 library:** 42 qualified capabilities. The export is `q-lm-arch runs/integ/lib-c001.json`, sha256 `af675208…8772`.
- **Execution:** exact through `qlm.call_operation` on engine `engine/integ-call` 886eb1e, which is local and not pushed.
- **curriculum002:** 61 composites, recorded as research results only.

## R5: integration results (INTEG-002/003)

- **Report:** `q-lm-arch docs/results/integ-2026-12-07.md`.
- **Code:** `v6/integ/`.
- **Outputs:** `runs/integ/`.

## Gaps to close before the migration starts

These come from the bench lineage review and are only listed here; none has been fixed yet.

1. **Archive the untracked artifacts.** Copy the `runs/explore` files named in each FROZEN file and the q-lm checkpoint, with their hashes, to a durable location. Today they exist only on this disk.
2. **Commit the cr1-em bench results** from a clean tree, and re-run them if a clean `benchmarks_git` is required.
3. **Fix the bench record identity.** The record hashes only the loader and checkpoint, not the research code: nr6-em and nr7-em have identical `checkpoint_sha256`. Add the FROZEN manifest hash to every candidate record.
4. **Write manifests** for the numC, QA and collection corpora, the two dev files that have none (bAbI-where valid, LAMBADA dev), and SVAMP train. SVAMP train is read through a glob over the HF cache, so it is unpinned.
5. **Split the name "bAbI"** into two metrics, generative babi25 and forced-choice bAbI-where, in every table.
6. **Remove the overlap between the TinyStories smoke set and dev:** the smoke set scores val 0–49, which is inside dev.
