# Cleanup inventory: branches and worktrees (2026-12-08)

An inventory only. Nothing has been deleted, moved, pruned, fetched or pushed. It updates the plan in
`06-repository-cleanup.md` with what the repositories hold now.

Method: local refs, with no fetch. The engine's last fetch was at 01:12 today; `git ls-remote` (read-only) was used to
confirm the remote heads. Containment was checked with `git log A..B`, `git cherry` (patch-equivalence) and
`git range-diff` where cherry missed a rebased commit. PRs come from `gh pr list --head <branch> --state all`.
Processes were matched by command line (`ps`) and working directory (`lsof -d cwd`). Dirty counts ignore `.DS_Store`.
Ignored build output (`target/`, `.venv/`) is not counted as dirty, but `git worktree remove` deletes it with the
worktree, so the ignored data that matters (checkpoints, qualification output) is listed.

## Findings that change the earlier plan (06)

1. **`engine/graph-native` is not pushed.** There is no `origin/engine/graph-native`; its upstream is `origin/main`,
   which it leads by 28 commits (30 with the merges), and its working tree has 4 modified files. All the convergence
   work exists only on this machine. Three local branches (`docs/credit-audit`, `engine/python-api`,
   `engine/text-layer`) are contained only in graph-native, so removing them is safe only while graph-native survives.
   Push graph-native first.
2. Since 06 was written, `engine/compose-nr7` (#64), `engine/compose-checkpoint` (#66) and `engine/repro-fixes` (#67)
   have been **merged**. Local `main` is now 40 commits behind `origin/main`.
3. `engine/integ-call` has **landed** in graph-native as a048290, rebased; `range-diff` shows only context lines in
   `lib.rs` differing. `git cherry` does not report it as equivalent.
4. **q-lm has a `private` remote** (`chrishayuk/q-lm-research`). `pre/overnight-2026-12-07`,
   `mid/phase3-2026-12-06`, `archive/mid-phase2-2026-12-06-full` and the four `cand-*` tags are on it. The exception
   is `arch/2026-12-07-binding`, which is **8 commits ahead** of `private/arch/2026-12-07-binding`: the ARCH
   representation window and the G3 harness and result.
5. `training-corpus` now has a remote (`origin`), but `main` is 1 commit ahead (f2a432b, the manifests).
6. The `qlm-nr7` checkpoint (`target-ckpt/nr7-em`, 260 MB, ignored) is **in use now** by running processes
   (`test_compose_checkpoint.py`, and `qlm_run_checkpoint.py` from qlm-gn). It is also the default checkpoint in
   `python/tests/test_text_layer.py` and is named in `05-reference-manifest.md`.

## Engine: `~/chris-source/qlm` (all worktrees)

GN = `engine/graph-native`, OM = `origin/main`. In the "unique" column, `n/m` means n commits in `GN..branch` and m not
patch-equivalent in GN.

| class | worktree | branch | last commit | dirty | unique vs GN / OM | pushed | PR | process | note |
|---|---|---|---|---|---|---|---|---|---|
| keep | `~/chris-source/qlm` | main | 2026-12-06 3fecaa7 Merge #55 (v0.2.2) | clean | 0 / 0 | behind OM by 40 | - | many agent shells (cwd) | primary checkout; fast-forward main |
| A | `scratchpad/mergewt` (586850512694) | detached 37da998 | 2026-12-07 compose: nr7-em as checkpoint sections | clean (3.5 GB ignored target/.venv) | contained in GN and OM | n/a | - | none | |
| A | `scratchpad/wt-ib` (847784218095) | engine/interaction-block | 2026-12-06 7bdc68a merge heads-context | clean | 0 / 0 | 0/0 | #49 merged | none | |
| A | `scratchpad/wt-main` (847784218095) | detached 53fd420 | 2026-12-06 Merge #53 mid/window-offer | clean | contained | n/a | - | none | |
| A | `scratchpad/wt-sr` (847784218095) | engine/story-read | 2026-12-06 a99b17d merge interaction-block | clean | 0 / 0 | 0/0 | #50 merged | none | |
| A (GN only) | `qlm-audit` | docs/credit-audit | 2026-12-08 3964fcb credit audit | clean | 0 / 11 | no upstream | - | none | contained only in unpushed GN |
| C | `qlm-basesec` | engine/port-base-sections | 2026-12-07 6c311ec base-model parity test | 1 untracked: `libqlm.dylib.dSYM/` (build) | 0 / 0 | 0/0 | #65 merged | none | ignored `target-ckpt/ov-st-mix4em` (217 MB engine export) would be deleted |
| B | `qlm-bench` | bench/bench-001 | 2026-12-08 dc19ee8 ISOLATION: ov-st on BIND-T | clean | 46 / 46 | ahead 3 of origin | #56 open draft | none | the BENCH-001 track; 3 commits unpushed |
| A* | `qlm-compose` | engine/compose | 2026-12-07 ec0a6c2 native composed session | 1 untracked: `libqlm.dylib.dSYM/` (build) | 0 / 0 | behind 14 | #62 merged | none | needs `--force` (untracked build output only) |
| A | `qlm-compute` | engine/port-compute | 2026-12-07 284c42a counted gate keys | clean | 0 / 0 | behind 12 | #61 merged | none | |
| C | `qlm-ctxkeys` | engine/story-read-context-keys | 2026-12-07 2fd590d story read: optional contextual keys | clean | 1 / 1 | local only (upstream OM, ahead 1, behind 40) | none | none | unique: context-key read (QLM-BND-006/008, `context_q/k/mu/sd`), not in GN. Keep it as an experiment or archive it with a tag |
| A | `qlm-g3` | research/gen003-values | 2026-12-06 54d71dd merge origin/main | clean | 0 / 0 | 0/0 | #41 merged | none | |
| B | `qlm-gn` | engine/graph-native | 2026-12-08 392883c qlm-cli token ids by TextLayer | 4 modified: `compose/numeric.rs`, `compose/trace.rs`, `qlm-wgraph/src/graph.rs`, `docs/architecture/status.md` | 30 ahead of OM | **not pushed** | none | yes: shells, `qlm_run_checkpoint.py` | the convergence branch; work in progress |
| A | `qlm-heads` | engine/heads-context | 2026-12-06 534a612 merge gen003-values | clean | 0 / 0 | 0/0 | #42 merged | none | |
| A | `qlm-int` | engine/story-read-distance | 2026-12-06 be73313 merge story-read | clean | 0 / 0 | 0/0 | #54 merged | none | |
| C | `qlm-integ` | engine/integ-call | 2026-12-07 886eb1e call_operation | clean | 1 / 1 by cherry, but landed as a048290 (range-diff: context only) | local only (upstream OM, ahead 1) | none | none | content is in GN. `branch -d` refuses, because it is not merged into its upstream, so removing it needs `-D` (your call) |
| A* | `qlm-midq` | detached c8fc775 | 2026-12-06 synthesis JSON result | 1 untracked: `target-rel/` (1.5 GB cargo output) | contained | n/a | - | none | needs `--force` (untracked build output only) |
| C | `qlm-nr7` | engine/compose-checkpoint | 2026-12-07 37da998 compose: nr7-em checkpoint | clean | 0 / 0 | 0/0 | #66 merged | **in use**: processes read `target-ckpt/nr7-em` | the branch is merged, but the ignored `target-ckpt/nr7-em` (260 MB) is the reference checkpoint (manifest 05, `test_text_layer.py` default). Move or archive it before removing the worktree |
| A* | `qlm-port` | engine/port-openvocab | 2026-12-07 b3d3c8b merge port-reads | 1 untracked: `libqlm.dylib.dSYM/` (build) | 0 / 0 | 0/0 | #60 merged | none | needs `--force` |
| A (GN only) | `qlm-pyapi` | engine/python-api | 2026-12-08 37607b9 typed-state Graph methods | clean | 0 / 9 | no upstream | none | none | contained only in unpushed GN |
| B | `qlm-qual` | engine/qualify | 2026-12-08 ada98e7 qualify: quote env check | clean (ignored `qualify/` 494 MB: ckpt, logs, pkg-base, pkg-head, summary.json) | 2 / 12 | no upstream | none | **yes: `make qualify` running** (`scripts/qualify/run.py`) | unique: 9f2eec8 the qualification harness (`scripts/qualify/run.py`, `checkpoints.py`, `perf.py`, CI workflow) and ada98e7. The `qualify/` output is qualification evidence: keep it until it is recorded |
| A | `qlm-repro` | engine/repro-fixes | 2026-12-08 7e58e5b compose is transitional | clean | 0 / 0 | 0/0 | #67 merged | none | |
| C | `qlm-sections` | engine/port-sections | 2026-12-07 ee47b0f docs: checkpoint sections | 1 untracked: `libqlm.dylib.dSYM/` (build) | 0 / 0 | 0/0 | #63 merged | none | ignored `target-ckpt/` (399 MB: `ov-st-mix4em`, a `.partial` and others) would be deleted |
| C | `qlm-stocktake` | docs/stocktake-2026-12-08 | 2026-12-08 961cacc stocktake 09 | clean | 2 / **0** (both patch-equivalent in GN) | local only (upstream OM, ahead 2) | none | none | content is in GN. `branch -d` refuses, because the branch is only patch-equivalent, so removing it needs `-D`. The stocktake is still under review |
| A (GN only) | `qlm-text` | engine/text-layer | 2026-12-08 5e95038 Text layer sentences/1 | clean | 0 / 19 | no upstream | none | none | contained only in unpushed GN |

Branches with no worktree:

| class | branch | last commit | unique | pushed | PR | note |
|---|---|---|---|---|---|---|
| A | engine/compose-nr7 | 2026-12-07 7051feb | 0 / 0 | 0/0 | #64 merged | |
| A | engine/port-kn-memory | 2026-12-07 7972904 | 0 / 0 | 0/0 | #57 merged | |
| A | engine/port-reads | 2026-12-07 4b61f06 | 0 / 0 | 0/0 | #59 merged | |
| A | engine/port-state | 2026-12-07 e247365 | 0 / 0 | 0/0 | #58 merged | |
| C | docs/python-api | 2026-12-05 04dc853 API proposal | 1 / 1 | yes, 0/0 on origin | #36 closed | the remote keeps a copy. Fold it into the target API section (06), then delete the local branch (`-d` succeeds against its upstream) |

## Research: `chrishayuk/q-lm` (worktrees q-lm, q-lm-arch, q-lm-mid, scratchpad arch-nr6)

Remotes: `origin` (public q-lm) and `private` (q-lm-research). The private heads were confirmed with `ls-remote`.

| class | worktree | branch | last commit | dirty | unique vs origin/main | on a remote | process | note |
|---|---|---|---|---|---|---|---|---|
| keep / C | `esoteric/q-lm` | pre/overnight-2026-12-07 | 2026-12-07 cbcb32a Handover: ro100k-c | 1 untracked: `runs/corpus2/root/` (99 MB; contains ckpt, data, docs, runs, tools, v2..v6, so it looks like a nested copy of a repository tree) | 7 | private, equal | none | the main worktree, so it cannot be removed. Inspect `runs/corpus2/root/`, which looks accidental, and the untracked `ckpt/` artifacts (1.6 GB, see 05) |
| B | `esoteric/q-lm-arch` | arch/2026-12-07-binding | 2026-12-08 8211d9b G3 result: FAIL | 1 modified (`v6/pre01.py`); 9 untracked: `ckpt` (symlink), `docs/stories/arch-1207v/`, `docs/tables/explore/bnd005-archk-{kc,kcvc,smoke,vc,vcctrl}.json`, `runs/archk/`, `runs/pre/` | 94 | private, but **8 commits behind local** (ebf98b4..8211d9b: ARCH window, G3 harness, G3 result) | yes: shells and Python (cwd) | research results and notes: push the 8 commits to `private` and commit the ARCH-K tables and stories. They must be preserved |
| C | `esoteric/q-lm-mid` | mid/phase3-2026-12-06 | 2026-12-06 591d742 MID: SEM-011 development | 1 untracked: `ckpt` (symlink to ../q-lm/ckpt) | 2 | private, equal | none | the content is safe on private. It is the mid-training track's worktree, so remove it only with that track's agreement |
| A* | `scratchpad/arch-nr6` (586850512694) | detached 75b5411 (= tag cand-nr6-em) | 2026-12-07 ARCH-044..046 | 1 untracked: `ckpt` (symlink only) | tag on private | n/a | none | needs `--force` for the symlink; removing it deletes the link, not its target |

q-lm branches with no worktree:

| class | branch | note |
|---|---|---|
| keep | main | equals origin/main (4c03d2c) |
| A | mid/phase2-2026-12-06 | contained in origin/main; upstream 0/0 |
| C | archive/mid-phase2-2026-12-06-full | 24 commits beyond main, an archive by name; equal to `private/archive/...`. No upstream is set, so `-d` refuses: keep it, or delete it with `-D` since private holds it |

Tags `cand-cr1-em`, `cand-nr3-em`, `cand-nr6-em`, `cand-nr7-em`: all on private. Keep them.

## Other repositories

| class | repo | branch | state |
|---|---|---|---|
| (engine worktree) | `~/chris-source/qlm-bench` | bench/bench-001 | a worktree of the engine repository (see B above), not a separate repository |
| B | `~/chris-source/training-corpus` | main | clean; 1 commit ahead of origin (f2a432b "Manifests for the arch-track corpora, TinyStories v1, dev sets, SVAMP train and evaluation assets"). Push it. No other branches or worktrees |

## Class A: removal commands (not executed)

Run the engine commands from `qlm-gn`, so that `branch -d` checks against graph-native for the branches that have no
upstream. Do group A2 only after `engine/graph-native` has been pushed.

A1, contained in `origin/main`:

```sh
cd ~/chris-source/qlm-gn
git worktree remove /private/tmp/claude-501/s/586850512694/scratchpad/mergewt
git worktree remove /private/tmp/claude-501/s/847784218095/scratchpad/wt-ib
git branch -d engine/interaction-block
git worktree remove /private/tmp/claude-501/s/847784218095/scratchpad/wt-main
git worktree remove /private/tmp/claude-501/s/847784218095/scratchpad/wt-sr
git branch -d engine/story-read
git worktree remove ~/chris-source/qlm-compute
git branch -d engine/port-compute
git worktree remove ~/chris-source/qlm-g3
git branch -d research/gen003-values
git worktree remove ~/chris-source/qlm-heads
git branch -d engine/heads-context
git worktree remove ~/chris-source/qlm-int
git branch -d engine/story-read-distance
git worktree remove ~/chris-source/qlm-repro
git branch -d engine/repro-fixes
git branch -d engine/compose-nr7
git branch -d engine/port-kn-memory
git branch -d engine/port-reads
git branch -d engine/port-state
# A*: the only untracked content is build output (libqlm.dylib.dSYM/, target-rel/), so a plain remove refuses
git worktree remove --force ~/chris-source/qlm-compose
git branch -d engine/compose
git worktree remove --force ~/chris-source/qlm-port
git branch -d engine/port-openvocab
git worktree remove --force ~/chris-source/qlm-midq
```

A2, contained only in `engine/graph-native` (push graph-native first):

```sh
cd ~/chris-source/qlm-gn
git worktree remove ~/chris-source/qlm-audit
git branch -d docs/credit-audit
git worktree remove ~/chris-source/qlm-pyapi
git branch -d engine/python-api
git worktree remove ~/chris-source/qlm-text
git branch -d engine/text-layer
```

Research (q-lm):

```sh
cd ~/chris-source/esoteric/q-lm
git branch -d mid/phase2-2026-12-06
# A*: the only untracked file is the ckpt symlink
git worktree remove --force /private/tmp/claude-501/s/586850512694/scratchpad/arch-nr6
```

Removing A1 and A2 frees about 37 GB of ignored build output (`target/`, `.venv/`).
