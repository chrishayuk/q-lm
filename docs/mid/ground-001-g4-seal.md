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

## Independent audit (2026-12-03, before any learner was frozen or evaluated)

A second fresh agent solved every item from its text alone before seeing a label, then compared. Files in `data/mid/g4-audit/` (not in git, read-only).

- **Answers agree on 200/200**; expressions on 197/200 (the other three are equivalent forms). No wrong label, no arguable item, no text changed, none dropped.
- Three annotation fields corrected (two `answer_entity`, one owner); items reordered by a fixed shuffle. **Evaluate `items-v2.jsonl`, sha256
  26fa2b30bd9a999cb8e643974e41e4c9625a80e695c75ec2200aaafe7ff5f5ee**; the original (04b4c804…) is unchanged and kept.
- Eight items have a second fairly natural operation with the same answer, so **expression accuracy understates slightly**; the answer stays unique.
  59 items have some single operation on other quantities that hits the answer by coincidence, so **answer accuracy overstates**: report a random-candidate baseline.
- Wording, one reader's judgement: singles 24 explicit, 58 partial, 38 must be understood; doubles 2, 63, 15.
- **Limits.** Author and auditor are both Claude models, so agreement shows the text is clear to such a reader, not that it is hard or natural. The
  audit took under three minutes.
- **Exposure to the learner's author, from the audit report:** the counts above, the list of the 15 operation pairs, and two passing words about recurring plot types
  ("leftover", "slowest of two"). No item text. Neither the pairs nor those plots may be used to choose training clauses or held-out pairs. The first version of
  `mid/ground002.py` (clauses, seeds, held-out-pair rule) was written before the report arrived.

## Opened (2026-12-06)

G4 (`items-v2.jsonl`, 26fa2b30…f5f5ee) was opened once on 2026-12-06 at 09:24Z, on the user's decision, with the round-2 learner frozen beforehand ([freeze](ground-001-g4-freeze.md), [result](ground-001-g4.md)):
one operation 0.517 answers / 0.467 expressions, two operations 0.400 / 0.350. **The set is spent** and is development data from now on; a further integrated measurement needs a new sealed set by another author.
