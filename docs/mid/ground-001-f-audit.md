# MID-GROUND-001: independent audit of set F (2026-12-06)

Asked for by the user before G4 is opened ("audit set F independently without modifying the learner"). A fresh agent with no part in the learner solved all 200 items from their text alone,
from a file holding only id and text, and wrote its answers before any label was opened; then compared. Files: `data/mid/authored/f-audit/` (not in git): `audit.md`, `flagged.json`, `blind.jsonl`, `compare-output.json`.
It read set F only (items, brief, checksum); nothing of G4. The learner, its training and F were not touched.

## Result

| | count |
|---|---|
| answers agree | 200 of 200 |
| label wrong | 0 |
| arguable (answer agreed) | 2: f156 (labelled two-operation `add(max2(45,30),20)`; the text names the tall tree, so it reads as 45 + 20 with a needless 30), f004 ("came into the shop that week": a strict reader could answer 75, not 225) |
| expressions the same up to operand order | 199 of 200 (f156) |
| label fields | every expression evaluates to its answer, indices point at their tokens, `needed` equals the leaves; sha256 matches |

**No label is corrected, so the round-2 figures on F stand as reported: two-operation answers 0.583 and reference expressions 0.508, against marks of 0.44 and 0.25.** Counting f156 and f004 as failures
whatever the learner did would move the two-operation figures by at most 0.008 (f156 is the only two-operation one) and cannot bring either below its mark. The marks are not changed.

## The auditor's cautions about F (they limit what the marks mean; they do not unmeet them)

- **Shortcuts.** In 58 of the 120 two-operation items one operation on two of the item's quantities reaches the answer (every item with a maximum as one of its steps; three of four double remainders where the second
  divisor divides the first; 12 arithmetic coincidences). In 22 of 80 one-operation items another single operation hits the answer. The answer is a number printed in the text in 31 items.
  So answer accuracy on doubles overstates two-step ability; the expression mark is the one that carries weight, and it is the one met by the wider margin.
- **More than one right tree.** 13 doubles have a second natural expression with the same answer (z − (x + y) against (z − x) − y), 14 more differ in the bracketing of one associative operation:
  27 to 28 of 120 have more than one correct tree, so reference-expression accuracy undercounts.
- **Order leaks the operation.** f001 to f080 are single in blocks of 16 per operation, doubles in blocks by operation pair. The learner reads each story alone and never sees ids or order, so this does not reach it; it matters for any reader of the file.
- Operands are in text order in all but 7 leaf operations; the dividend precedes the divisor in 38 of 39 remainders; 87 items have a needless quantity, mostly ages and clock times; 48 answers are 10 or less.
- Wording, one reader's call: singles 48 explicit, 24 partial, 8 must be understood; doubles 18, 98, 4.
- **Limits.** The auditor is a Claude model like the author; agreement shows the labels are consistent with one careful reading, not that a panel of people would agree. The audit took about three and a half minutes.
