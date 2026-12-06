# MID-GROUND-001: G4, opened once (2026-12-06, 09:24Z to 09:29Z)

Freeze, committed before any process opened the file: [ground-001-g4-freeze.md](ground-001-g4-freeze.md) (commit 2f906e1). Audit of F beforehand: [ground-001-f-audit.md](ground-001-f-audit.md).
File `data/mid/g4-audit/items-v2.jsonl`, sha256 26fa2b30…f5f5ee verified before the run and recorded by the run. All 200 items loaded (120 single, 80 double): none dropped.
Tables: `tables/ground001/g4-primary.json`, `g4-acquired.json` (+ `.exec.json`), `g4-words.json`, and `g4-*.items.json` (ids and booleans; no text). **G4 is spent: development data from now on.**
No item text and no per-item result was read by the session; everything below is from aggregates.

## Primary: the frozen round-2 learner (h2xl+words, direct, lam_b 0.1), execution native as declared, seeds 1 to 5 (identical)

| | one operation (120): answer / expression | two operations (80): answer / expression |
|---|---|---|
| **G4** | **0.517 / 0.467** | **0.400 / 0.350** |
| standard error (binomial) | 0.046 / 0.046 | 0.055 / 0.053 |
| random candidate on G4 (report c) | 0.156 | 0.041 |
| the same learner on F (round 2, development) | 0.600 / 0.537 | 0.583 / 0.508 |
| round 1's learner on E (round 1, three training authors) | 0.588 / n.r. here | 0.300 / 0.275 |
| best earlier authored two-operation figures (other set, the marks' origin) | | 0.22 / 0.12 |

Other aggregates: number of operations right 0.84; first operation 0.64; second operation, doubles 0.537; set of quantities 0.785; binding with the operations given 0.885.

By operation (answer / expression, 24 each): absdiff .458 / .417, add .458 / .375, max2 .583 / .542, mul .542 / .542, rem .542 / .458.
By operation pair (first > second; n; answer / expression): rem>add 4 1.00/1.00; absdiff>rem 5 .80/.80; add>rem 6 .67/.50; mul>rem 6 .67/.67; absdiff>mul 6 .50/.50; mul>absdiff 8 .50/.375;
add>mul 7 .43/.43; max2>add 5 .40/.40; absdiff>absdiff 3 .33/.00; add>max2 4 .25/.00; max2>mul 5 .20/.20; add>absdiff 8 .125/.125; max2>absdiff 3 0/0; mul>add 7 0/0; mul>max2 3 0/0.
Three to eight items per pair: these are counts, not rates to compare.

## Reported separately (each run once; none is a candidate)

**(a) Acquired execution coverage** (same learner, seed 1, `exec_modes` order supplied then acquired, nothing substituted):

| | one: answer / expression | two: answer / expression |
|---|---|---|
| acquired-only execution | 0.508 / 0.458 | 0.375 / 0.325 |

Calls over training and G4: 106,465 supplied (ADD, 20.3%), 418,040 acquired (79.7%; 7.79 million steps, largest call 16,081), **46 refused** (23 distinct; 0.01%), 0 verified, 0 unverified-native, none beyond a
program's own contract. A refused call leaves its candidate without a value in training and in evaluation; that moves 3 G4 items (1 single, 2 double) from right to wrong. So the primary figures do not depend on
native arithmetic beyond those three items, but the primary run itself is native for every operation except ADD and is labelled so.

**(b) Lexical control** (words alone, direct, same training, seed 1, native; run on the user's instruction, an authorised deviation from "alternatives are not run on G4"):

| | one: answer / expression | two: answer / expression |
|---|---|---|
| words alone | 0.475 / 0.392 | 0.350 / 0.3125 |
| frozen learner minus words | +0.042 / +0.075 | +0.050 / +0.0375 |

Every difference is in the frozen learner's favour and every one is about one standard error or less (unpaired; 0.06 to 0.065 for a difference on singles, 0.075 on doubles). **G4 does not separate the pre-trained
representation from words**, as F and E did not. By operation the two disagree in both directions (words is ahead on absdiff and rem singles, behind on add, max2 and mul).

**(c) Random candidate:** 0.156 single, 0.041 double (a uniformly drawn candidate has the answer). The G4 audit's warning stands: 59 items have a coincidental single operation, so answers overstate; eight items have a
second natural operation, so expressions understate slightly. No rescoring was done.

## Reading, plainly

- **Mediocre.** The learner is far above chance (0.40 against 0.04 on doubles, 0.52 against 0.16 on singles) and about doubles the best earlier authored two-operation figures (0.22 / 0.12), on a set written and
  audited before the learner existed. It is also wrong on half the one-operation problems and three in five of the two-operation ones.
- **F flattered it.** Two-operation answers fall from 0.583 on F to 0.400 on G4, expressions from 0.508 to 0.350; singles from 0.600 to 0.517. F was written to nearly the same brief as training set E, in digits up to
  60 like three of the four training sets; G4 uses number words up to twenty and an earlier brief, a format only dev-authored shares. The freeze said beforehand that a lower figure was to be expected; its size
  (0.18 on doubles, three standard errors) is the measure of how much of F's score was closeness to the training briefs.
- For the record and not as a mark: G4's two-operation answers (0.400) are below the 0.44 that opened it; expressions (0.350) are above 0.25. The marks were the condition for opening and were met on F; they are not moved and not applied here.
- Expressions sit close to answers (0.35 against 0.40), so most right answers come from the reference expression and not from coincidence.
- The weakest step is still choosing operations (first operation 0.64, second 0.54); binding, once the operations are given, is 0.885.

## Supplied

Number words and digits to integers and which tokens are quantities; the five operations' executables (native in the primary run; acquired programs in report a); the candidate space (one operation on two
quantities, or a second on its result and a third); a count of words shared with the question; the frozen checkpoint's states. Supervision: answers only, on 1,000 stories by four authors.

## Limits

- G4's author and auditor are Claude models, as are all training authors; blindness was by instruction, not isolation; the brief was written by the learner's author. Agreement of 200 of 200 shows the items are clear
  to such a reader.
- The learner's gain over round 1 was mostly a fourth training author (round 2's post hoc table); nothing here shows progress in the mechanism.
- The pre-trained contribution is not separated from words (report b). The engine build behind the representation is an unmerged draft (heads/1) and the checkpoint is exploratory.
- One run, one set of 200; the five seeds are identical and add nothing. Per-pair figures rest on three to eight items.

## Deviations

- The lexical control (b), authorised and recorded in the freeze.
- The evaluation directory is a link under a neutral name (`data/mid/sealed-eval-v2`) because the frozen scripts refuse paths containing "g4"; recorded in the freeze. No format fix was needed; no command was rerun.
- Nothing was changed after the run.
