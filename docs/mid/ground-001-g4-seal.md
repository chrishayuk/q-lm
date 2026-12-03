# MID-GROUND-001: G4 evaluation set, seal (2026-12-03)

- `data/mid/g4-sealed/items.jsonl` (not in git), 200 items, sha256 **04b4c80433ba332ff1f3881335b9899cb2632258636a95df9c361de995ef6031**. Brief: [ground-001-g4-brief.md](ground-001-g4-brief.md).
- Written by a fresh agent told to read only the brief and the vocabulary. It reports reading nothing else, and that some project memory notes were
  already in its context and not used. **Blindness is by instruction, not by isolation;** the brief was written by the author of the learner,
  so it fixes the operations, the number range and the shares of kinds.
- Author's report (not checked by reading items): 120 single (24 per operation), 80 double (15 operation pairs, always first result with a third
  quantity), 76 items with an unneeded quantity. The validator exits 0, run with its output discarded. Labels not independently audited.
- The learner must be frozen before the file is opened. Evaluated once; reported for single and double separately. Items are in kind and
  operation order.
- The learner as built handles one operation, so the 80 double items need two-operation composition first, or count as failures.
