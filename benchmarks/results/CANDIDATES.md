# Research-code candidates: identity of the cand-* records (backfill, 2026-12-08)

Records written before 2026-12-08 identify a research-code candidate by `checkpoint_sha256` (the spec JSON) and
`loader_sha256` (the loader file) only. That is not enough: a candidate is its spec **and** the code and artifacts
listed in its q-lm-arch `FROZEN.sha256` manifest. From 2026-12-08 every record also carries
`candidate_manifest_sha256`, `candidate_git` and a re-verification of the manifest's files
(`qlm_bench.run.candidate_identity`). This table backfills that identity for the records already committed; the old
records themselves are not rewritten. Machine-readable form: `candidates-lineage.json`.

| candidate (record keys) | q-lm-arch tag → commit | FROZEN manifest committed | FROZEN manifest sha256 | spec sha256 (`checkpoint_sha256`) |
|---|---|---|---|---|
| nr3-em (`cand-nr3-em`, `-babi25`) | `cand-nr3-em` → ac95227 | ac95227, 16:04 | `ba7a11f26f2871800733d65b32bc11ca80b088f4629d0417eaab182f82edef6a` | `21aa1a4a…4330` |
| nr6-em (`cand-nr6-em`, `-babi25`, `-fresh`) | `cand-nr6-em` → 75b5411 | 75b5411, 16:23 | `6e36c783a879c1f03decd2450d4a3f1af0e07dc3b3473bb706a53fd2abd4c5d1` | `0e7d8677…c4bf2` |
| nr7-em (`cand-nr7-em`, `-babi25`, `-fresh`, `-native`, `-native-babi25`) | `cand-nr7-em` → fec6c71 (18:14) | d0e19e2, 16:38 | `121869bba71ab4522bbd10090fa198bb28a7f3d86d9b8ad02064aef89ba9ac61` | `0e7d8677…c4bf2` |
| cr1-em (`cand-cr1-em`, `-babi25`, `-fresh`) | `cand-cr1-em` → acd9922 | acd9922, 21:56:58 | `66ff9e715b19d874cf1c057e2899f27331632345ef8b011b0e25e47dab64a6c3` | `f7189f57…79a6` |
| ov-st-mix4 (`cand-ov-st-mix4`, `-babi25`) | none | 25e7961, 14:14 | `b40eca565fa224dedd2a2ddec1a1629cfb64f75140bd1567abffb8dd9bac6896` | `1f09a230…51c8f7` |
| ov-st-mix4em (`cand-ov-st-mix4em`, `-babi25`) | none | 0d81483, 15:06 | `d7bd4993ffe4c1fb4d320b1faee3f6c31d461cc7bca27fa70c332f23aaf44784` | `b4cf2e42…5a59` |
| ov-st-s5k (`cand-ov-st-s5k`, `-babi25`) | none | 9fa01d9, 14:44 | `d3681eec6aefe5b2f339dcddcdc922f3f190b91e7368525e4b32964aff96de35` | `b1096f61…b00` |

All times 2026-12-07 UTC. Earlier candidates (stack5*, kn*, eboost*, ekv*, dv3*) have no FROZEN manifest; their
records identify only the spec and loader.

## Findings

- **nr6-em and nr7-em records are otherwise indistinguishable.** Their spec files are byte-identical
  (`checkpoint_sha256` 0e7d8677…) and they share the loader (`loader_sha256` c3e30cbc…, v6/lamdev.py). The frame fix
  that separates them is in `v6/numread.py` (nr6-em 05faa113…, nr7-em 2cf7fd0b…), which only the FROZEN manifests
  record. Use the key and this table, never the record's hashes, to tell them apart.
- **cand-nr6-em-fresh** (18:20) loaded the candidate from a scratch checkout of q-lm-arch at 75b5411 (the record's
  `checkpoint` and `loader` paths are under a session scratchpad, not `~/chris-source`). Its spec and loader hashes
  match the frozen nr6-em. On 2026-12-08 that scratch copy still existed and its nr6-em manifest verified in full.
- **The cand-nr7-em tag is not the freeze commit.** The FROZEN manifest was committed at d0e19e2 (16:38). The tag
  points at fec6c71 (18:14), the commit that restored `v6/numop.py` to its frozen bytes after an edit (ISOLATION.md,
  18:14). The nr7-em records come from two sessions: full GSM8K, SVAMP and pinned arithmetic at 16:38 (benchmarks_git
  3c3969d, clean); smoke, babi25, full LAMBADA, ARC-Easy and bAbI-where at 18:15–18:18 (02518f0-dirty).
- **The q-lm-arch working tree no longer reproduces most of these candidates.** On 2026-12-08, re-hashing each
  manifest against the working tree (HEAD ebf98b4):
  - cr1-em, ov-st-mix4 and ov-st-mix4em verify in full;
  - nr3-em differs in v6/numop.py, v6/numread.py and v6/lamdev.py;
  - nr6-em differs in v6/numread.py and v6/lamdev.py;
  - nr7-em differs in v6/lamdev.py;
  - ov-st-s5k differs in v6/state.py.
  Re-run a candidate from its tag (or its manifest commit), not from the working tree.
- **The ov-st-* manifests do not list the loader** (v6/lamdev.py, `loader_sha256` abcf41e0…). For those three
  candidates, the loader's identity is the record's `loader_sha256`.
- **cand-cr1-em** records were produced from a dirty bench tree (0822dd6-dirty). The first record started at 21:57:16,
  18 seconds after the freeze commit (21:56:58); scoring was logged at 22:11 (ISOLATION.md).
- The `runs/explore` artifacts listed in the manifests are untracked in q-lm-arch and exist only on this disk
  (stocktake gap 1, not closed here).
