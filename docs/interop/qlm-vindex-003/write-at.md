# Requirement: `write_at`, an indexed write into fixed state (experimental, 2026-12-13)

**Status:**
- Implemented on the experimental branch `research/vindex-003` (larql-program). Not merged, not in any specification.
- Version 5 stays experimental.
- The owner allowed a generic primitive at about 07:47 on 13 Dec ("Do not introduce a QLM-specific slots operator").
- **Owner ruling, relayed by Delivery at about 11:20 on 13 Dec:** approved in principle as a generic indexed write, with exact validation, refusal and atomicity semantics. The contract is to be agreed with the engine agent before anything goes further. Still experimental; no specification change.

## Why

QLM's slot memory (DEL1N 3c) is a keyed store. Key × slot class → (value, time), and a write replaces only the cells it names.
- **What the form had:** `write` (replace a whole region), `append` (grow by a row) and `clear`. None of them changes chosen cells.
- **The workaround:** without `write_at`, an update needs the region's whole V × 64 grid (545,664 cells) rebuilt every step. That means scattering positions with `group`, gathering, and blending with 0/1 masks.
- **Why not the workaround:** it is exact but costly. It is also hard to read, which is what the owner asked to avoid.

## Contract

`write_at(rows, values)` on a fixed region, with `conflict` in {`last`, `refuse`}.

| point | rule |
|---|---|
| target | a region declared `fixed` with at least one axis. Growing regions are refused at admission |
| rows | a vector of integers, positions on the region's first axis |
| values | one row for each index, of the region's dtype and row shape. Anything else is refused at admission, or at the step when the extent is known only then |
| bounds | every index is checked before anything changes. An index outside 0..n refuses the step |
| duplicates | `last`: rows are written in the order given, so the last one named wins. `refuse`: a row named twice refuses the step |
| atomicity | a refused step leaves the region, and all other state, as it was before the step |
| no rows | no change |
| visibility | later reads in the same step see the new rows, as after `write` |
| cost | rows × row size plus one copy of the region the first time a step changes it (the state before the step is kept) |
| identity | `conflict` is part of the statement, so it is part of the program id |

## Tests

`larql-program/tests/write_at.rs`:
- order, and the last one winning;
- `refuse` on duplicates;
- an out-of-range index refused before any row is written, including an in-range row named earlier;
- no rows;
- admission refuses a growing region, real indices, another row shape and another dtype;
- the policy enters identity.

Stage G (`stage-g.md`) is its first use.

## Other uses

Its scope is any state updated in place by key:
- working-memory graphs (node or edge tables addressed by id);
- the "seen" sets of evidence terms (stage F builds these with `group` and `max` instead);
- caches keyed by token;
- eventually, the state of a hybrid model where a capability's result is written back into one slot of a neural carrier.

It is not a loop and not a general scatter-reduce. A reducing write (sum or max into cells) would be a separate decision.

## Not decided

- Whether a `first` policy or a reducing write is wanted.
- Whether kernels may take `write_at` over. None does now.
- How a production specification would state it.

## Contract discussion with the engine agent (13 Dec, about 11:30; not yet agreed, no change made)

The engine agent says the semantics match qlm-wgraph's check-then-write and the slot store's latest-write-wins. Points, with what the experimental code does today:
- **a. Order:** rows are written **in the order given** (tensor `write_rows` iterates the index list), so with unsorted duplicates the last one listed wins. A message of mine said "index order"; that was wrong, the write-up was right.
- **b. Cost:** the code charges region size + values on **every** `write_at` (`spend(held_len + values.len())`), not only on the first change in a step as the table above says. Proposed contract: logical cost = rows × row size; the region copy is reported only as executed cost. This needs a code change and a rerun of the program tests.
- **c. Refusal causes:** the code refuses with a generic step error and a message. Proposed: explicit outcomes using R25 names: index out of range or shape mismatch → outside domain; duplicate under `refuse` → its own named cause; budget → exhausted.
- **d. Atomicity across regions:** the machine clones all regions at entry and restores them on any refusal (`run.rs`, the `before` snapshot), so a refusal anywhere in a step undoes every earlier write in that step. **Implemented, but only tested for one region**; a two-region test (the second write refuses, the first is undone) is to be added.
- No `first` or reducing variant now. Receipt per write: region id, rows named, distinct rows changed, policy, logical cost, refusal cause; no values.

**Engine finding:** at main 15facb9 the engine's `SlotMemory::commit` is not atomic on refusal (it advances the clock, then writes slot by slot). Stage G and G-b parity is unaffected: every native commit in those runs succeeded, and the refuse control ran only on the declared side. Until the engine is corrected, a refused commit must not be a parity case (or must be marked expected-different).
