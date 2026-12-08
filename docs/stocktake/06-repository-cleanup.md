# Repository, branch and worktree cleanup plan (2026-12-08)

This is a plan only. Nothing in it has been executed. No branch is deleted while it holds unique work, and nothing is
merged without the owner's word.

## Engine: `chrishayuk/qlm`

**Merged into origin/main.** The local branches below are fully contained in main and can be deleted together with
their worktrees:
- `engine/compose`
- `engine/heads-context`
- `engine/interaction-block`
- `engine/port-base-sections`
- `engine/port-compute`
- `engine/port-kn-memory`
- `engine/port-openvocab`
- `engine/port-reads`
- `engine/port-sections`
- `engine/port-state`
- `engine/story-read`
- `engine/story-read-distance`
- `research/gen003-values`

The worktrees to delete with them are:
- `qlm-basesec`
- `qlm-compose`
- `qlm-compute`
- `qlm-heads`
- `qlm-int`
- `qlm-port`
- `qlm-sections`
- `qlm-g3`
- the scratchpad worktrees `wt-ib`, `wt-sr` and `wt-main`

Local `main` is 26 commits behind origin; fast-forward it.

**Holding unique work:**

| branch | unique commits | state | proposal |
|---|---|---|---|
| bench/bench-001 (#56, draft) | 43 | active; the cr1-em results are uncommitted | Keep. Commit the results (see 05). |
| engine/compose-nr7 (#64, draft) | 7 | native nr7-em | Merge only with `compose/` marked transitional; it is the native reference R3. Needs your word. |
| engine/compose-checkpoint (#66, draft) | 8 | stacked on #64 | Same as #64. |
| engine/integ-call | 1, local | the call_operation bridge, qualified (518 tests, clippy, fmt) | Rebase it into the convergence branch as the first capability-execution path. It replaces the planned standalone draft PR. |
| engine/story-read-context-keys | 1 | 26 behind main; an optional context-key read | Decide whether to keep it as an experiment; otherwise archive it with a tag. |
| docs/python-api | 1 | an API proposal | Fold it into the target-architecture API section, then archive. |

**Detached worktrees.** `qlm-midq` (c8fc775) and the scratchpad worktree `mergewt` (37da998). Check them for
uncommitted files before removing them.

## Research: `chrishayuk/q-lm` (worktrees q-lm, q-lm-arch, q-lm-mid)

None of the branches below has been pushed. This is the biggest risk in the programme:

| branch | commits beyond main | proposal |
|---|---|---|
| arch/2026-12-07-binding | 86 (all ARCH and INTEG work, candidates, tags) | Push it, with its tags, to a private branch; your word is needed, because it is the q-lm remote. |
| pre/overnight-2026-12-07 | 7 | push |
| mid/phase3-2026-12-06 | 2 | Push; it is the mid-training agent's branch, so coordinate first. |
| archive/mid-phase2-2026-12-06-full | (archive) | push as an archive |

The scratchpad worktree `arch-nr6` (detached, 75b5411) is identical to tag cand-nr6-em and can be removed.

## Data

- **training-corpus** has no remote and 62 commits; it holds MidCorpus, the prompt pools and the manifests. It needs a remote or a backup.
- **midcorpus-vault**, the sealed sets: do not touch.
- **Untracked artifacts:** `runs/explore` (610 MB) and the `q-lm/ckpt` checkpoints (1.6 GB) need an archive with hashes (see 05).

## LARQL

These are separate programmes, out of scope for this cleanup and listed only for completeness:
- 20 worktrees, several of them locked;
- many feature branches.

Only its findings enter this stocktake.
