# Spelling step and graph-write lists: portability check (source reading, 13 Dec evening)

**Targets** (engine branches, not merged):
- `engine/stage-retire` a185545, `compose/spell_step.rs` (`qlm-block/spell-step/1`)
- `engine/stage-slots` 89957a2, `cycle/writes.rs` (`apply_writes`)

**Method:** source reading only; nothing was built or run. Assessed against larql research/vindex-003 a8afc29de.

## Spelling step

| Mechanism | Declared form | Representable? |
|---|---|---|
| Per character as an input step; SPELL opens and EOW settles | Entries selected by `only` (SPELL, EOW) plus `step` | Yes; no cycle is needed, because the stream drives the loop |
| Goal node in a region open from SPELL to EOW, discarded at the end | Scratch regions, `clear` at the EOW entry; anything unfinished is reset with the sequence | Yes |
| Result nodes chained by `spell.next` (symbol, running n-gram log-probability) | An append region of rows in chain order | Yes, for a linear chain |
| `spell.word.<n>`: a row type per length, the width in the name | Regions have fixed row shapes: either one region per n ≤ max_len, or a padded [max_len] row with `spell.length` | **Representable, not faithful:** type-per-length is a typed-graph feature (N2) |
| `spell.key`: V-wide per spelled Token, f32 values exact in f64 | Append region [V] with a cast through f32 | Yes (large) |
| Remembered spellings grouped by equal symbol sequence | Pairwise equality of padded rows, then group | Yes, quadratic |
| Character n-gram with back-off | Tables as operands, indexed by computed context keys, unrolled to the bounded order | Yes if the order is bounded; otherwise a data-dependent cycle (N2) |
| Output width V → extended vocabulary; log-valued distribution | concat; f64 holds −∞ (no log kind, as for R28) | Yes, with the log-kind gap |

## `apply_writes` (generic graph-write list)

| Mechanism | Declared form | Representable? |
|---|---|---|
| Ensure an Entity node per word | A row per word in keyed regions (as in slots) | Yes |
| Edge add **beside** existing ones (multi-edges per from × relation) | An append log per relation; reads group by `from` | Representable as a log. No deletion. |
| Edge **replace** (overwrite every `relation` edge out of `from`) | `write_at` last-wins when there is one edge per (from, relation); with multi-edges, replacing needs tombstones by time | Partly: faithful only for single-edge relations |
| `Place::Node(NodeId)`: any node of any kind | Nodes have no identity across kinds, only row indices within one region | **Not faithful:** heterogeneous node identity is the N2 typed-graph gap |
| All or nothing, budget checked before the first write, refusal causes named | Step atomicity holds (qualified today on the slot cases). The budget-first check and named node/edge budget causes do not exist (N1 budgets) | Atomicity yes, budgets no |
| Non-finite weight refused | No check op; would need one (e.g. a refusing map) | Small gap |

## Conclusion

Spelling's arithmetic and its transient Goal region port with existing operations. Its row-type-per-length, and the generic graph-write list's node identity and edge replacement, are where the declared form's dense regions stop being faithful. These are the same N2 item seen in R28 (typed edges) and R30 (origin): **the declared form needs a typed graph state (nodes with kinds, attributes, typed edges), not more dense regions.** That is the destination the owner set ("do not make QLM conform to VINDEX3"). It is recorded here for the ladder; nothing has been built.
