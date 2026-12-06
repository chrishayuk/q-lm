# MID-SEM-009: recognition from stories with answers; roles left unsaid (protocol, frozen 2026-12-06 before sets S6 and S7 were read)

Script `mid/sem009.py` (its docstring defines the systems). Builds on SEM-008's consolidated recogniser. The further evidence is story text with its answer only: the library reads a training story keeping
sixteen readings (operations down to log-odds −3, five per sentence), and the best reading that **executes to the story's answer** gives its sentences as evidence. Recognition is refitted on the documents' retained
sentences plus that evidence, twice over. Effects and conditions never change. A further document, acquired from the verified readings, holds a binding per capability. Then roles left unsaid are allowed.

**Two libraries, measured separately** (the user's instruction: effect acquisition and recognition apart):
- `seven`: the seven state-supervised documents.
- `answers`: SEM-004's curriculum rerun: each effect from 50 lessons with answers, one document per operation (seed `own`/`q_count`, `some` and the reference part state-supervised, as in SEM-004).
  Effect acquisition here: all twelve effects and conditions are the right ones (lessons explained 0.96 to 1.00), as in SEM-004. q_diff and q_gap both come out as absdiff and so are one capability.

**Training stories:** the five spent sets S, S2, S3, S4, S5 (800 stories, five authors' sessions, two briefs). Text and answer only. Their labels are read only to measure the evidence.
**Supplied for unsaid roles:** that a role may be filled by the most recently mentioned person the sentence does not say (an interface convention like the reference convention; results are scoped to it). Not supplied: when.
The cost of doing so, per capability and role, is −log of how often verified readings needed it.

## Development: S5 held out (trained on S, S2, S3, S4: 640 stories); answers

| system | seven documents | answer-only library |
|---|---|---|
| own (plain union) | 0.425 | 0.388 |
| consolidated over retained sentences | 0.562 | 0.300 |
| stories, round 1 / round 2 | 0.656 / 0.675 | 0.500 / 0.500 |
| + binder document | 0.675 | 0.512 |
| + unsaid roles | 0.700 | 0.556 |

- Verified readings: 575, then 608 of 640 stories; 0.98 of their sentences carry the right operation (measured against the labels, which training does not see); 541 and 568 stories have every operation right.
- Consolidation alone makes the answer-only library worse (0.300): its retained sentences are lesson sentences with names substituted, 50 per operation, and one softmax over them is a poorer recogniser than the
  one-operation documents. Story evidence repairs it.
- **This development figure flatters.** S4 and S5 share a brief and an author model, and S4 is in the training stories. S6 and S7 have other authors.
- S5 has every role said; the gain of 0.025 from unsaid roles there is two to four stories and no evidence.

## Test (scored once, with `mid/sem009.py` as committed with this file; training on all five spent sets) and marks

Sets S6 (every role said; author Claude Sonnet) and S7 (105 of 160 stories with an unsaid role by its author's count; author Claude Opus). Answers; standard error about 0.04.

1. **Story evidence adds to consolidation:** `seven: stories-2` exceeds `seven: consolidated` by at least 0.05 on S6.
2. **The answer-only route:** `answers: stories-2` exceeds `answers: own` by at least 0.10 on S6.
3. **Unsaid roles:** on S7's stories listed in its `unsaid.json`, `seven: +unsaid` exceeds `seven: +binder` by at least 0.10; on S6 it is no more than 0.03 below it.
4. **The evidence is sound:** at least 0.95 of the sentences of verified readings carry the right operation, in round 2, for both libraries (measured on the training stories).
5. **The frozen base's part:** `seven: stories-2` with emb+words exceeds the same with shuffled embeddings + words by at least 0.05 on S6; words alone reported beside it.

Reported whatever happens: every system on both sets, every state right, operations per sentence, stories verified per round, sentences with an unsaid role, execution modes. Nothing is changed after scoring.
Limits known beforehand: every author is a Claude model; the training stories include two sets written to the hard brief that S6 and S7 extend; a reading can reach the right answer by a wrong route
(mark 4 measures how often on the training stories).
