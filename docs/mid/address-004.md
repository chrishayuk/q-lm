# MID-ADDRESS-004: the frozen addressing mechanism on the corpus session's sealed deeper set (results locked 2026-12-06; oracle arms pending)

Protocol: [address-004-protocol.md](address-004-protocol.md), committed (685cab0, now c80d6d0: see [tables/ARTIFACTS.md](tables/ARTIFACTS.md)) before the set's public part was released at 10:35Z.
Mechanism `mid/address002.py` unchanged (sha256 e344c98f…). One run, seed 330, started 10:36Z; 48 tasks, all arms that may not see the definitions. No guard bound in any cell.
Execution: supplied ADD and SUB plus acquired programs inside their contracts; no native arithmetic. Status: pilot, one run, one seed.

**This file locks the arms run on this side before the oracle (`relevant`) and `reference` arms are run.** Those need the defining capabilities, which were not released to this side; the corpus side runs them
with the adapter at this commit, the same budgets and seed, and reports the counts. Mark 1 is open until then.

| locked file (`tables/address004/`) | sha256 |
|---|---|
| `eval-d.json` (full, pair4, widen, dyn; 192 rows) | 8cdcdd2d1bd60403833903a19b862819fee5fededc604a6c997cea429ebe8f6a |
| `eval-d-none1.json` (none, tasks 0 to 23) | 8709570716a44026fd6edc07523886546f468dda2be14fbb5074b5b996771db1 |
| `eval-d-none2.json` (none, tasks 24 to 47) | 209dbf86b0b4090a8f752a89aff2b76fafd3f8dfe8a618409aa0794a98fb592e |

## Exact programs, of 48

| arm | 3 applications (16) | 4 (16) | 5 (16) | **all (48)** | wrong program | median expansions when exact |
|---|---|---|---|---|---|---|
| none | 4 | 0 | 0 | **4** | 2 | |
| full library | 12 | 5 | 0 | **17** | 0 | 927,397 |
| pair4 | 7 | 5 | 1 | **13** | 1 | 432,466 |
| widen | 10 | 7 | 0 | **17** | 0 | 1,917,283 |
| **dyn** | 16 | 15 | 7 | **38** | 0 | 189,780 |

By template, dyn: d3a 8 of 8, d3b 8, d4a 8, d4b 7, d5a 3, d5b 4.

- **Mark 2 (dyn above full, widen and pair4): passes**, 38 against 17, 17 and 13.
- **Mark 1 (dyn at least 80% of the oracle's exact count): open.** It passes if the oracle is exact on 47 or fewer of the 48 (80% of 47 is 37.6) and fails if the oracle gets all 48 (38.4). Written here before the
  oracle is run. The line "mark primary … PASS" in `score-d.txt` compares against an oracle count of zero and means nothing.
- **Wrong programs (mark 4): dyn 0.** pair4 one (`d3a_6`, by the graph search after selection: 64 of 64 training, 31 of 32 interpolation, 29 of 32 extrapolation). None from full or widen. The `none` arm returned two (both wrong on interpolation examples).
- **How dyn succeeds:** 36 derivations through sub-goals, 2 forward-table hits, 0 by the fallback search (as predicted). Its 10 failures all end "no derivation" with the expansions spent: 1 four-application
  task and 9 five-application tasks (d5a 5, d5b 4). Whether d5a or d5b is the shape named beforehand as outside the mechanism (a top step with two arguments each two or more applications deep) cannot be
  said from this side: the templates are in the unreleased file.
- **Cost:** dyn's median total is 255,518 expansions over all runs against 12,000,000 (the whole budget) for the three static arms, which exhaust it on most tasks. In logical steps when exact dyn is
  dearer than full (20.7M against 16.3M): it executes every one- and two-application value on all examples. Mean cost per dyn run, expansions: forward 123,346, tables 2,314, backward 296,022, match 1,434,262.

## Deviations from the protocol, all recorded before the oracle is run

- **The reader was not committed before the run.** The run used the working copy of `mid/address003.py`; its difference from the frozen adapter (sha256 0395e8bd…) is `tables/address004/set_d-reader.diff`: a reader
  for the released files (`set_d`, the `D` branch in `main`) and one guard so that recall is not computed when the defining capabilities are unknown (it would divide by zero). No constant, order, budget or arm
  changed. Audited after the run by the session that took the track over; the adapter as committed here has sha256 3bd112d2….
- **`relevant` and `reference` did not run first** (the protocol's order): the definitions were withheld until the other arms were committed, which is the stricter order.
- **The run outlived the session that started it** and was left untouched until it ended; nothing was restarted.

## Not claimed

As the protocol: a library of 33, one seed, small inputs, straight-line composites; exactness on finite examples. The set's author is the corpus session, not this one, and its templates are unseen here;
that is what this run adds to ADDRESS-003's set X.
