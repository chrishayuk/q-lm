# MID-SEM-008: evidence merging (protocol, frozen 2026-12-06 before sets S6 and S7 were read)

**Distinction (the user's, 2026-12-06).** *Capability merging*: documents about different operations put together (SEM-001/002/006: holds). *Evidence merging*: two documents about the same operation
put together (SEM-007: plain union added 0.031 on S5 and failed its marks). This experiment compares three ways of merging evidence. Every acquired effect, condition and binding is kept as it is;
only how an operation is recognised changes. Script `mid/sem008.py` (its docstring defines the arms); development table `tables/sem001/sem008-dev.json`.

**Which operations are the same is not supplied.** Two documents' operations are one capability when their acquired effects (term, roles, conditions) are identical. On the seven documents this
gives fifteen capabilities: twelve held by two documents each (A/A2, B/B2, D/D2), C's three by one.

| arm | what a document must carry | refit |
|---|---|---|
| merged | itself | none (SEM-007's baseline) |
| calibrated | itself, and a scale and shift per operation from its own cross-fitted log-odds against the shared background | none; no other document's data |
| stats | per operation: count, feature counts, sum and scatter of the dense sentence vector | none: statistics of one capability add; equals the same recogniser on pooled sentences by construction |
| local | its training sentences | one recogniser per family of documents that share a capability; others untouched |
| global | its training sentences | one recogniser over all documents (reference) |
| pooled, mixed | | full refits of four learners on 50 + 50 and 25 + 25 sentences (references: effects and bindings refitted too) |

Settings, fixed: emb+words, penalty 0.1, 50 sentences per operation and document, beam of 4, conditions on; stats recogniser smoothing 0.5, covariance shrinkage 0.1, scale 0.25 (one setting was run; not tuned).

## Development (sets S2 to S5, all spent; answers)

| arm | S5 | S4 | S3 | S2 |
|---|---|---|---|---|
| four documents | 0.394 | 0.381 | 0.988 | 0.912 |
| merged (seven) | 0.425 | 0.450 | 0.963 | 0.856 |
| calibrated | 0.163 | 0.163 | 0.588 | 0.444 |
| stats | 0.519 | 0.500 | 0.950 | 0.887 |
| stats, four documents only | 0.325 | 0.250 | 0.944 | 0.875 |
| local | 0.550 | 0.512 | 0.969 | 0.863 |
| global | 0.562 | 0.537 | 0.931 | 0.869 |
| mixed 25 + 25 | 0.494 | 0.463 | 0.969 | 0.900 |
| pooled 50 + 50 | 0.562 | 0.487 | 0.969 | 0.912 |
| local, words / shuffled embeddings + words | 0.438 / 0.456 | 0.400 / 0.400 | 0.975 / 0.963 | 0.838 / 0.787 |
| stats, words / shuffled embeddings + words | 0.450 / 0.438 | 0.369 / 0.388 | 0.756 / 0.637 | 0.675 / 0.594 |

- **Calibration against a document's own sentences makes things worse, and the first version was a flaw of mine.** As first written the calibration weighed an operation's 50 sentences against some 350 others, so a
  calibrated score of zero meant odds of one in eight: 0.113 on S5. With the two sides weighted equally: 0.163. The cause that remains is real: held-out sentences of the document's own author are separated almost
  perfectly, so the fitted scale is steep and the threshold high (gain: 4.1 x log-odds − 12.1), and wording by another author falls below it. Calibration on one's own distribution says nothing about another's.
  Kept as an arm; expected to fail.
- Development numbers on S5 and S4 are not evidence (both sets shaped SEM-007); they are why the marks below are what they are.

## Test and marks (fixed now)

**Set S6**: 160 stories, S5's brief with new ids ([briefs/sem-eval-s6.md](briefs/sem-eval-s6.md)), a new author (Claude Sonnet; S4 and S5's authors were other sessions), told to read only the brief, validator and vocabulary.
Scored once with `mid/sem008.py` as committed with this file. Primary measure: answers. Standard error near 0.5 with 160 stories: 0.04.

1. **Local consolidation adds breadth:** local exceeds merged by at least 0.05 on S6.
2. **Local consolidation costs nothing against refitting everything:** local within 0.05 of pooled on S6.
3. **Evidence can be merged with no retained sentences:** stats exceeds merged by at least 0.05 on S6.
4. **The frozen base's part:** local with emb+words exceeds local with shuffled embeddings + words by at least 0.05 on S6 (the earlier protocols' margin); reported, with words alone, whatever it is.
5. Retention is a development figure only (S3 above: local 0.969 and stats 0.950 against 0.988 for the four documents; S2: 0.863 and 0.887 against 0.912). Consolidation loses 0.02 to 0.05 on plain wording. Not a mark; stated.

**Set S7** (roles left unsaid, [briefs/sem-eval-s7.md](briefs/sem-eval-s7.md), author Claude Opus) is scored once with the same arms as a secondary table; SEM-008's readers require every role in its sentence, so S7
measures what that costs. Its primary use is SEM-009.

Not changed after scoring: anything. Reported whatever happens: every arm above on both sets, every state right, operations per sentence, execution modes.
All authors are Claude models; "hard" is hard in the way of that brief.
