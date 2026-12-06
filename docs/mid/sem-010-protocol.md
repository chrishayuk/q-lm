# MID-SEM-010: story-answer supervision at larger scale, with new authors (protocol, frozen 2026-12-06 before any new set exists)

Follows [sem-008-009.md](sem-008-009.md), where recognition refitted on 800 answered stories took the seven-document library from 0.613 to 0.762 on S6. The question here is whether that mechanism keeps
paying as answered stories and authors are added, with nothing else changed, and whether the frozen base's part holds on a second fresh set.

**System, unchanged:** `mid/sem009.py` as committed (library `seven`; systems `stories-2`, `+binder`, `+unsaid`; reader, search and penalties as there). No file under `mid/` changes for this experiment.
Effects, conditions and bindings of the seven documents are never refitted. Execution: supplied ADD and SUB and acquired programs; reported by mode.

**Training evidence (text and answer only; labels read only to measure the evidence):**

| arm | stories | sets |
|---|---|---|
| T0 | 800 | S, S2, S3, S4, S5 (SEM-009's training) |
| T1 | 1,120 | T0 + S6 + S7 (spent test sets) |
| T2 | 1,600 | T1 + TA + TB + TC (three new sets of 160, three author models, one brief with a different set of storytellers each) |

**Test set S8** (200 stories; one author, a model that has written no earlier set; about 70 stories with an unsaid role, listed by the author in `unsaid.json`; the rest with every role said). Scored once.
Briefs: `briefs/sem-trainta.md`, `sem-traintb.md`, `sem-traintc.md`, `sem-evals8.md` (S6's hard brief; the unsaid-role paragraph of S7 widened to "whatever natural ways occur to you"). Each author reads
only its brief, the validator and the vocabulary. The validator replays every story and checks its answer.

## Marks (fixed now). Answers; comparisons are paired over the same stories

1. **More answered stories help where every role is said:** `seven: stories-2` on S8's said-role stories, T2 exceeds T0 by at least 0.05.
2. **Unsaid roles are learned from more evidence:** `seven: +unsaid` on S8's unsaid-role stories, T2 exceeds T0 by at least 0.10.
3. **The evidence stays sound:** at least 0.95 of the sentences of verified readings carry the right operation, round 2, T2.
4. **The frozen base's part, second fresh set:** `seven: stories-2`, T2, said-role stories: emb+words exceeds shuffled embeddings + words by at least 0.05; words alone reported beside it.

Reported whatever happens: T1 between T0 and T2 (no mark; it separates "more of the same authors" from "new authors"); every system on all of S8 and on both parts; `+binder`; every state right; operations per
sentence; stories verified per round and per training set; paired counts (stories gained and lost between arms); sentences with an unsaid role in the training evidence; each author's own report and validator status.

## Known beforehand

- Every author is a Claude model. The new training sets and S8 share a brief, so T2 is nearer to S8 in kind than T0 is: mark 1 measures "more answered text of this kind, by other authors", not transfer to an
  unseen kind of text. A set that fails its validator is repaired by its author only; a set that cannot be made to pass is dropped and that is reported.
- With about 130 said-role and 70 unsaid-role stories, one standard error of a proportion is about 0.04 and 0.06; the paired counts are the sharper evidence.
- If T1 already equals T2, the gain is from S6 and S7 (same brief, other authors), which is still an answer to the question.
- Nothing is tuned on S8. S8 is spent once scored.
