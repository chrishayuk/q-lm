# MID-ADDRESS-004: the frozen addressing mechanism on the corpus session's sealed deeper set (protocol, 2026-12-06)

Written and committed before the set `select-deep-001` was released to this session. Nothing of it has been read, searched for or run here; what is known is the description relayed by the lead:
48 tasks, 8 per template over 6 templates, three to five applications, three integer inputs, the operation pools of the 87-task benchmark without `gcd`; per task 64 training, 32 interpolation (inputs 0 to 6) and
32 extrapolation (0 to 30) examples; library the 33 programs of MID-CURRICULUM-001 (`runs/main.json` sha256 9b743bea…). Predecessor: [address-003.md](address-003.md), where the same mechanism got 22 of 24 on a
set of this kind generated on this side (set X). That set's templates were written by the mechanism's author; this one's were not. **This is the confirmation; ADDRESS-003's X is development from now on.**

## Frozen

- **Mechanism:** `mid/address002.py`, sha256 `e344c98f81e0d6ac3ffd2fc5d73c60a5009d2d74aaf84c0c0fdd168b6f138ab7` (class `Dyn`, unchanged since 00:52Z). Constants: row domain at most 256 wide, three backward steps,
  k = 4 for the fallback, no new round after two thirds of the expansions.
- **Adapter and static arms:** `mid/address003.py` at commit 8162c49 (sha256 0395e8bd…). The only change allowed is a reader for the released file's format (a function returning the same task records
  as `set_x`: name, defining capabilities, examples, reference term, applications), recorded with its diff. No constant, order, budget or arm may change after the file is seen.
- **Library on offer:** all 33, order shuffled per task with seed 330. Engine `qlm-synth-stages-caedca2` (c6222ff0…) for native searches, `qlm-synth-0f6f8ab` for identities. One seed.
- **Budget, one total per run, everything charged:** 12,000,000 expansions, 10^10 logical steps, 3,000,000 stored terms; guards 600 s (native) and 900 s (prototype), reported if they bind. Per example the caller's
  allowance is 64 + 16 x size; per call 6 + 4 x sum|arguments|, at most 16,384: the benchmark's.
- **Arms:** relevant (oracle), full, pair4, widen, **dyn**, as ADDRESS-003. `none` is run too if time allows, for every task or not at all. The `reference` arm (the defining composition scored) is run first as the ceiling;
  tasks whose defining composition is not exact are reported and kept in the denominators.
- **Scoring:** `found_exact`: every training, interpolation and extrapolation example right by `curriculum001/run.py: execute`. Execution: supplied ADD and SUB and acquired programs in their contracts; no native arithmetic.
- **Order:** tasks in the file's order, all arms per task; one run. If time runs out, tasks are dropped from the end for every arm alike.

## Marks (fixed now)

1. **Primary:** `dyn` exact on at least 80% of the `relevant` oracle's exact count, over the 48.
2. `dyn` above `full`, `widen` and `pair4`.
3. Reported, no mark: by number of applications and by template; derivations against forward hits against fallback search; tasks derived that the oracle misses and the reverse.
4. **Wrong programs** (found, wrong on any example under the scorer; "exact on interpolation, wrong on extrapolation" shown apart) per arm, never counted as successes. Stated now: one or two would not be a surprise
   (ADDRESS-002 had 2 of 18); more than 4 from `dyn` would mean the derivations are under-determined by 64 small-input examples and is to be reported as a failure of the mechanism as a learner, whatever mark 1 says.

## Expected failures, stated beforehand

- Templates whose top step has two arguments that are each two or more applications deep (ADDRESS-002's e5a; ADDRESS-003's x5a: 2 of 4 failed). If the sealed set has such a template, most of its tasks are expected to fail.
- Tasks whose intermediate values exceed the 256-wide row domain: every hypothesis is refuted and the run ends early with "no derivation".
- The fallback selector is expected to contribute nothing.
- The oracle itself runs out of 12M expansions on some five-application tasks; `dyn` may exceed it, which the primary mark does not reward beyond passing.

## Not claimed whatever the result

A library of 33, one seed, small inputs, straight-line composites over 11 operations' pools; exactness on finite examples. Loops and branches are not in this set; the graph synthesiser is untouched.
