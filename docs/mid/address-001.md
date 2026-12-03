# MID-ADDRESS-001: selecting among acquired capabilities (results, 2026-12-03)

Protocol: [address-001-protocol.md](address-001-protocol.md), frozen before the first run (commit a46aad4). Data:
`tables/address001/evaluation.json`, 480 runs, all finished; script and engine hashes match the protocol. Scoring:
`mid/address001_score.py`, written after the freeze, part-way through the analysis; it applies the frozen marks and nothing else.
A tally of the first 301 runs was looked at while the rest ran; nothing was changed.

## Result

**The primary test passes: pair at size 64, 24 of 30** against the relevant-only oracle's 26 (mark: at least 80%, that is 21) and random's 0.

Successes (exact on 60/60 fresh inputs), out of 30:

| arm | size 16 | mark | size 64 | mark |
|---|---|---|---|---|
| **pair** | 26 | passes | **24** | **passes (primary)** |
| paircost | 24 | passes | 23 | passes |
| direct | 13 | fails | 7 | fails |
| intermediate | 13 | fails | 5 | fails |
| flat | 5 | fails | 1 | fails |
| random 4 | 4 | (control) | 0 | (control) |
| ordered (oracle: relevant first, all offered) | 24 | passes | 4 | fails |

Ceilings, run once per task and seed: **subset** (oracle, relevant only) 26/30; **none** 0/30 (28 out of budget, 2 found but wrong).
Subset is above the protocol's floor of 20. The same 30 draws are used in every arm, over five seeds, so runs are not independent.

By task, pair at 64 / subset, of 5: diffhop 4/5, maxmul 4/5, remmul 5/5, mul3 2/2, trimul 4/4, trihop 5/5.

## How runs failed

| arm | size | out of budget | found but wrong |
|---|---|---|---|
| subset | | 0 | 4 |
| pair | 16 / 64 | 1 / 2 | 3 / 4 |
| paircost | 16 / 64 | 1 / 2 | 5 / 5 |
| direct | 16 / 64 | 11 / 19 | 6 / 4 |
| intermediate | 16 / 64 | 13 / 23 | 4 / 2 |
| flat | 16 / 64 | 23 / 28 | 2 / 1 |
| random | 16 / 64 | 25 / 29 | 1 / 1 |
| ordered | 16 / 64 | 5 / 25 | 1 / 1 |

None was exhausted.

- **Pair at 64 lost two runs to selection.** maxmul seed 0 was offered mulplus, dec, max2 and min2 (no mul): relatives of the right
  operations. diffhop seed 2 was offered neither relevant operation, at either size. Both ran out of budget.
- **Its other four failures were not selection.** mul3 (seeds 0, 1, 2) and trimul (seed 2) were offered everything relevant and returned a
  program right on the training draws but wrong on 1 to 4 of 60 held-out inputs. Subset fails on the same four with the same
  scores. The examples do not settle these tasks, or the search returns the wrong fit first: not separated here.
- **paircost** fails on trihop seed 3 and maxmul seed 1 (58 and 59 of 60) at both sizes, with the relevant operations offered and
  subset right: which program is returned depends on what else is offered, or in what order.

## What it shows, and does not

- **On these tasks, cutting the library matters more than ordering it.** Ordered falls from 24 to 4 between 16 and 64 operations, with
  every relevant operation first. The development result (2 of 2 at 64) did not carry over.
- **Direct agreement and intermediate signatures mostly miss compositional usefulness:** all relevant operations offered in 8 and 5 of 30
  runs at 64, against 28 for pair. They suffice mainly on maxmul (5/5 and 4/5).
- **Probing was cheap:** at most 1.23M of the 100M steps set aside; about 0.2 s median at 64. Median search steps at 64: pair 1.2 billion,
  flat 41 billion. Cost weighting did not raise success (24 and 23, against 26 and 24); its median search steps were lower at 64,
  0.9 billion against 1.2.
- **Pair tests two-call chains, and every task is one.** This is cheap pre-search of the right shape, with the oracle's operation
  names unused. It is not evidence that relevance was inferred, or of tasks with loops or three calls.
- **mul3 calls one operation twice,** so it does not need two different operations to be selected together. Only five tasks do.
- **Tasks were chosen because subset solves them and none does;** summul, max3, fact, hopmax and remhop were dropped in development.
  The five three-call tasks tried were not acquired even by subset (one seed): search, not selection, limits those. sumpre was not acquired in
  any of the five evaluation seeds either, so the relevant set held six operations.
- A pilot on five seeds, by the author of the harness; not a sealed confirmation.
