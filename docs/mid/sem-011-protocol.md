# MID-SEM-011: failure-driven semantic acquisition (protocol and development record, 2026-12-06; development outcome NEGATIVE; no fresh set recommended)

Scripts `mid/sem011.py` (systems; its docstring defines the arms), `mid/sem011_core.py` (reader, measurement), `mid/sem011_diag.py` (measurement only). Follows [sem-010.md](sem-010.md).
Nothing under `mid/` that existed before was changed. Everything here is development on SPENT sets; no set S9 exists or was read.
**Status: the mechanism is built and frozen as described; in development it does not improve on SEM-009, and the Oracle arm says no mechanism of this kind can. Recommendation at the end.**

## Question

SEM-010: recognition refitted from answered stories saturates; 256 of 1,600 training stories never verify. Hypothesis tested here, not assumed: those stories hold the missing linguistic knowledge, and it can be
taken from them with text and answer only.

## Mechanism (as frozen)

Library `seven`, effects, conditions and document bindings never changed. Training evidence: story text and answer. Sentence labels are read only to measure, and by the Oracle arms.
Every arm starts from SEM-009's state after its round 2 and its binder document, and shares SEM-009's round-3 search (unsaid roles allowed at flat cost 2) as its round 1.

- **A**: `sem009.py`'s `seven` systems unchanged (`stories-2`, `+binder`, `+unsaid`). Parity checked: on S8, trained on all ten sets, the three systems give the same answer and operations as SEM-010's T2 run on
  200 of 200 stories; verified stories 1,220 / 1,344 / 1,509 as there.
- **A+**: the usual search and refit repeated for as many rounds as the other arms, nothing else. The control for "one more round of refitting", and for the unsaid-role readings entering recognition.
- **B wider search**: a story the usual search (16 readings, margin 3, 5 capabilities per sentence) does not verify is searched with 64 readings, margin 6, 10 capabilities per sentence. A reading that reaches the answer is evidence.
- **C localised repair**: for an unverified story, one sentence at a time is opened: any capability at any score; its roles bound to any position holding a person of the current state, a referring word, or a member
  document's own choice; or one role left unsaid under any convention (below). The sentences before it are read by the usual search (16 readings), those after it by the usual search keeping 4 readings per repair.
  Each (sentence, capability, people) that executes to the answer is a hypothesis, typed by what it changes: `operation` (capability outside the usual margin or top), `binding` (capability offered, other positions),
  `implicit` (a convention the usual search does not offer), `operation+implicit`. C takes the best-scoring hypothesis of each story as evidence. Two-sentence repairs were not built.
- **D qualification** of C's hypotheses:
  1. *Unique*: all of the story's hypotheses name the same (sentence, capability). Only unique hypotheses are lent to other stories.
  2. *General (leave-fold-out)*: the stories with hypotheses are cut into 4 folds (fixed seed). For each fold, recognition, the binder and the unsaid-role costs are refitted on the verified readings plus the unique
     hypotheses of the other three folds. A story qualifies when the usual search with that provisional fit, all conventions allowed at their learned cost, verifies it unforced. The reading so verified is the evidence.
     A story's own answer therefore never supports its own acceptance alone: other stories' hypotheses must make it readable.
  3. *Consistent*: after the round's refit with the accepted evidence, 400 previously verified stories (fixed sample) are read again; if more than 2% no longer verify, the round's accepted evidence is discarded.
     (Batch-level only; a per-item version was not built. It never triggered: 0 to 2 of 400 lost.)
  Otherwise the story is abstained on: `no hypothesis`, `ambiguous` (several items, none qualified), `not general` (unique, not qualified).
- **E combined**: B's reading as the story's hypothesis where B finds one, else C's hypotheses; all through D; 2 rounds.
- **Oracle**: labels as evidence beside A's verified readings: `Oracle(U2)` for the stories unverified in round 2 (the 256), `Oracle(U3)` for those unverified in round 3 (91). To locate the ceiling: `Oracle(all)`, labels
  of every training story and no reading; `Oracle(V3)`, labels of the stories A verifies in place of their readings, nothing from the unverified.
- **Inconsistent-story control**: 160 training stories (fixed sample, seed in `corrupt`) get a wrong answer within 10 of the right one that is neither a number of the text nor a count of the labelled states.
  As *probes* they are offered to every arm beside the real stories and never enter a fit. In the `+bad` arms (`A++bad`, `E+bad`) they replace the real stories from the arm's round 1 on.
- **Systems per arm**: `stories` (recognition only; compare with A's `stories-2`), `+binder`, `+unsaid`.

Constants: search 16 / 3 / 5 (SEM-009's); wide 64 / 6 / 10; 4 readings per repair; 4 folds; 2 rounds; 160 probes; 400 held-in stories, 2%; flat cost 2 and unseen cost 4 (SEM-009's). None was tuned: the first values were kept
(see the log).

### What is supplied / what is learned

Supplied: everything SEM-009 has (tokens, numbers, ADD and SUB, the state store, the operation interface, the seven documents with their per-sentence states, the reference convention, story answers), and three
conventions for a role the sentence does not say: the most recently mentioned person the sentence does not say (SEM-009's); the first role of the previous applied sentence; the first person of the story.
The inventory was chosen by me looking at spent sets. Learned: which capability a sentence expresses, where roles bind, and where each convention applies and at what cost (−log of its share in accepted evidence).
Measured on the training labels: of 351 unsaid roles in the ten sets, the first convention names the right person for 343, the second for 263, the third for 240. The added conventions have almost nothing to add.
Not built: a repair that resolves a referring word to another person (nothing in this pipeline refits the reference model, so such evidence could not be used).

## Development results (answers; said-role and unsaid-role stories apart; paired counts against A's corresponding system as +gained/−lost)

Hold-out 1: S8 (200 stories: 126 said, 74 unsaid), trained on all ten sets (1,600). Hold-out 2: TB (160: 119 said, 41 unsaid), trained on the other nine without S8 (1,440).
One standard error is about 0.04 on the said-role stories and 0.06 to 0.08 on the unsaid ones.

| system | S8 said `stories` | S8 said `+binder` | S8 unsaid `+unsaid` | TB said `stories` | TB said `+binder` | TB unsaid `+unsaid` |
|---|---|---|---|---|---|---|
| **A** | 0.595 | 0.651 | 0.189 | 0.697 | 0.723 | 0.122 |
| A+ | 0.627 (+7/−3) | 0.698 (+10/−4) | 0.203 (+2/−1) | 0.664 (+2/−6) | 0.681 (+4/−9) | 0.146 (+1/−0) |
| B | 0.643 (+8/−2) | 0.706 (+10/−3) | 0.203 (+2/−1) | 0.655 (+2/−7) | 0.689 (+5/−9) | 0.195 (+3/−0) |
| C | 0.635 (+10/−5) | 0.714 (+14/−6) | 0.257 (+6/−1) | 0.655 (+1/−6) | 0.681 (+3/−8) | 0.220 (+4/−0) |
| D | 0.619 (+6/−3) | 0.706 (+11/−4) | 0.216 (+3/−1) | 0.672 (+2/−5) | 0.697 (+5/−8) | 0.195 (+3/−0) |
| **E** | 0.603 (+6/−5) | 0.683 (+10/−6) | 0.230 (+4/−1) | 0.672 (+2/−5) | 0.689 (+4/−8) | 0.195 (+3/−0) |
| Oracle(U2) | 0.619 (+6/−3) | 0.690 (+8/−3) | 0.257 (+6/−1) | 0.723 (+5/−2) | 0.765 (+7/−2) | 0.171 (+2/−0) |
| Oracle(U3) | 0.627 (+8/−4) | 0.714 (+13/−5) | 0.203 (+2/−1) | 0.672 (+3/−6) | 0.697 (+6/−9) | 0.220 (+4/−0) |
| Oracle(V3) | not run (time limit) | | | 0.748 (+8/−2) | 0.832 (+15/−2) | 0.317 (+9/−1) |
| **Oracle(all)** | **0.714** (+16/−1) | **0.802** (+21/−2) | **0.405** (+17/−1) | **0.773** (+10/−1) | **0.832** (+15/−2) | **0.293** (+8/−1) |

- **No arm is separated from A on either hold-out, and the two hold-outs disagree in sign.** E against A on said-role stories: +0.008 on S8 (6 gained, 5 lost), −0.025 on TB (2 gained, 5 lost). Every difference between A, A+, B, C, D and E
  is inside one standard error. On S8 everything, including the do-nothing control A+, is a little above A; on TB everything is a little below. That is the size of the noise.
- A+ is as good as any repairing arm. Whatever B to E add over A on S8 is what one more round of the usual search adds.
- Unsaid-role stories: E 17 of 74 against A 14 (S8), 8 of 41 against 5 (TB). Inside one standard error on each; same sign on both. Not a result.

### The Oracle: do the rejected stories hold the missing knowledge?

**No.** Supplying the true sentence labels of every story A fails to verify changes said-role accuracy by +0.024 on S8 (6 gained, 3 lost) and +0.026 on TB (5 gained, 2 lost): inside one standard error both times.
With the round-3 set (`Oracle(U3)`) it is +0.032 and −0.025. A perfect failure-driven mechanism would get at most this. The bottleneck is not in the unverified stories.

**Labels for all stories do help**: +0.119 on S8 (16 gained, 1 lost) and +0.076 on TB (10 gained, 1 lost) for `stories`; +0.151 and +0.109 with the binder; unsaid-role stories 0.189 to 0.405 and 0.122 to 0.293.
Since the unverified stories' labels add about +0.025, most of that gain comes from the stories that DO verify: their verified readings are not their labelled readings often enough to matter. The run shows it directly:
of 1,509 stories verified in round 3 (S8 hold-out), 1,282 have every sentence right (operation and people); 227 verify by a reading that is wrong somewhere. So the missing knowledge is in the wrong and mis-bound readings of
stories counted as verified, and in binding and unsaid roles, not in unfamiliar wording that blocks verification. `Oracle(V3)` tests this: with labels for the verified stories only and nothing at all from the unverified, TB gives 0.748 / 0.832 / 0.317 against `Oracle(all)` 0.773 / 0.832 / 0.293: nearly the whole of the gain. On the S8 hold-out `Oracle(V3)` was not run (time limit), so this decomposition rests on one hold-out.

### Why the stories fail to verify (measurement against the labels)

Stories unverified in A's round 2, classed by replaying the labelled reading through the library and asking, per sentence, why the usual search does not offer that step.

| class by labels | S8 hold-out (256 stories) | TB hold-out (204) |
|---|---|---|
| unsaid role (capability offered) | 107 | 86 |
| reference (a referring word resolved to someone else) | 37 | 30 |
| binding (names said, capability offered, positions wrong) | 21 | 15 |
| unsaid role and capability outside the margin | 15 | 13 |
| operation (capability outside the margin or top 5; every role said) | 11 | 10 |
| several failing sentences, same class / mixed | 27 / 37 | 26 / 23 |
| outside the library (effect does not reproduce the step) | 1 | 1 |
| failing sentences: unsaid 181, unsaid+operation 40, reference 53, binding 33, operation 18, effect 1 | (S8 hold-out) | TB: 151, 26, 42, 22, 15, 1 |

**Unfamiliar wording of a known operation with its roles said, the case the hypothesis was about, is 11 of 256 stories (18 of 326 failing sentences).** The rest is roles: unsaid, referred to, or bound wrongly.
No story needs a capability the library lacks.

Mechanism's own diagnosis against the label class, S8 hold-out, arm E (D in brackets where it differs in kind):

| by labels | usual search, round 3 (unsaid role / after refit) | qualified: wide | qualified: repair | abstain: ambiguous | abstain: not general | abstain: no hypothesis |
|---|---|---|---|---|---|---|
| unsaid (107) | 77 / 0 | 11 | 1 implicit (D: 10 repairs, 1 other reading) | 4 (D 12) | 11 (D 3) | 3 (D 4) |
| reference (37) | 32 / 0 | 1 | 0 | 3 | 1 | 0 |
| binding (21) | 4 / 13 | 0 | 0 (D: 1 other reading) | 2 | 2 | 0 |
| unsaid+operation (15) | 8 / 0 | 2 | 0 (D: 3 operation+implicit) | 0 | 4 | 1 |
| operation (11) | 4 / 2 | 1 | 0 (D: 2 operation+implicit) | 0 | 3 | 1 |
| several, same (27) | 11 / 1 | 6 | 1 implicit | 2 | 3 | 3 |
| several, mixed (37) | 12 / 1 | 4 | 1 implicit, 1 other | 9 | 5 | 4 |
| effect (1) | 1 / 0 | | | | | |

The mechanism's typing does not track the label class: reference failures are read as unsaid roles (the convention stands in for the referring word); labelled operation failures are never accepted as an `operation` repair in E
(D accepts 2, as `operation+implicit`). Full tables for both hold-outs and both arms are in the result files (`unverified`).

### Where the TEST reader fails (measurement; TB hold-out, said-role stories A's `stories-2` gets wrong: 36)

13 `search` (every labelled step is offered from the labelled state, another reading is chosen or kept), 10 binding, 7 reference, 2 operation, 4 several. With `+unsaid`: 26 search, 5 binding, 2 operation, 1 several.
So on held-out stories too, the capability is nearly always offered; the reader loses on arbitration between readings, binding and reference. S8 hold-out, 51 said-role stories wrong under `stories-2`: 16 search, 9 binding, 7 reference, 4 operation, 15 several (failing sentences: 26 binding, 21 reference, 11 operation).

## Evidence purity (against the labels; share of sentences with the right operation AND the right people; S8 hold-out, round 1 / round 2 unless said)

| evidence | S8 hold-out | TB hold-out |
|---|---|---|
| A's verified readings, all sentences | 0.949 (9,606 sentences; 1,282 of 1,509 stories all right) | 0.948 (1,160 of 1,365) |
| B wide readings, all sentences | 0.730 (47 stories, 14 all right) | 0.825 / 0.875 (44 stories, 22 all right; 8, 6) |
| C repaired sentence | 0.321 (78) / 0.200 (20) | 0.469 (64) / 0.188 (16) |
| D repaired sentence | 0.650 (20) / 0.500 (10) | 0.818 (22) / 0.333 (6) |
| D accepted readings, all sentences | 0.866 / 0.880 | 0.948 / 0.830 |
| E repaired sentence | 1 of 3 / 1 of 3 | 1 of 2 / 1 of 2 |
| E accepted readings, all sentences | 0.831 (22 stories) / 0.843 (13) | 0.946 (29) / 0.889 (4) |

Reaching the answer by opening one sentence is close to uninformative: the best-scoring repair is right at its own sentence one time in three (S8) to one in two (TB). Qualification raises that (0.65, 0.82 in round 1) on
20 to 22 sentences, and does not hold in round 2. No arm's new evidence reaches the purity of A's verified readings.

## Inconsistent-story control (160 probes with a wrong answer)

| | S8 hold-out | TB hold-out |
|---|---|---|
| **verified by A's own usual search, round-3 form (unsaid roles allowed)** | **57 of 160 (0.36)** | **44 of 160 (0.28)** |
| verified by A's round-2 search (every role said) / by the 4-reading test reader | not run (time limit) | 36 (0.23) / 15 (0.09) |
| of the rest (103 / 116): accepted by B, round 1 | 28 | 49 |
| accepted by C, round 1 / 2 | 71 / 69 | 89 / 83 |
| accepted by D, round 1 / 2 | 2 / 1 | 4 / 3 |
| accepted by E, round 1 / 2 | 1 / 1 | 6 / 4 |

- **The baseline itself accepts a quarter to a third of stories whose answer is wrong.** Sixteen readings with unsaid roles allowed reach a nearby wrong number that often. This is the main unexpected finding and it is about SEM-009, not about this
  mechanism: "a reading executes to the answer" is much weaker evidence than its 0.95 sentence purity on consistent stories suggests.
- B and C accept wrong-answer stories freely (B 27% to 42% of the remaining probes, C 69% to 77%). D and E hold that to 1% to 5% of the remaining probes (1 to 6 stories).
- `+bad` arms (the 160 wrong answers in training from the arm's round 1; the usual search verifies 57 and 44 of them, E accepts 5 and 8 more over two rounds). Said-role `stories`:
  S8: A+ 0.627 to A++bad 0.556; E 0.603 to E+bad 0.571. TB: A+ 0.664 to A++bad 0.622; E 0.672 to E+bad 0.655. Ten percent wrong answers cost 0.02 to 0.07; E is not hurt more than A+ by them. Each difference is within
  two standard errors; the direction is the same in all four.

## Representation controls (A and E refitted with `SEM009_ARM=words` and `shuf+words`; said-role stories, `stories`)

| | S8: emb+words | words | shuffled + words | TB: emb+words | words | shuffled + words |
|---|---|---|---|---|---|---|
| A `stories-2` | 0.595 | 0.365 | 0.381 | 0.697 | 0.361 | 0.378 |
| A+ `stories` | 0.627 | 0.365 | 0.389 | 0.664 | 0.361 | 0.361 |
| E `stories` | 0.603 | 0.389 | 0.365 | 0.672 | 0.361 | 0.361 |

The frozen input embeddings are worth +0.24 (S8) and +0.31 (TB) over shuffled embeddings under E, as under A (+0.21, +0.32). That part of SEM-009/010 holds on TB as a third set (development, not a marked test).
With the controls, twice as many stories are unverified (187 to 202 on the S8 hold-out) and E accepts more (45 to 55 in round 1), with no gain either.

## Log of everything tried

| # | configuration | result |
|---|---|---|
| 0 | smoke: 200 training stories (S7, TA), 1 round | ran; showed at once that repairs are ambiguous (5 of 30 unique) and that probes verify |
| 1 | **v1 = the frozen configuration** (wide 64/6/10, lend unique, 4 folds, 2 rounds), both hold-outs, all arms | tables above |
| 2 | v1, `+bad` arms, both hold-outs | above |
| 3 | v1, `words` and `shuf+words`, arms A, A+, E, both hold-outs | above |
| 4 | lend the best hypothesis of every story instead of only unique ones (`SEM011_FEED=best`), arms D, E | TB: D `stories` 0.655, E 0.664 (v1: 0.672, 0.672); D lends 60 hypotheses per fold instead of about 5 and accepts 30 stories in round 1 (repaired sentence right 0.81 of 26), 7 and 5 probes; E accepts 6 and 7 probes. S8: D `stories` 0.619, E 0.635, E `+binder` 0.730 (v1: 0.619, 0.603, 0.683); E accepts 3 and 3 probes; D's repaired sentence right 0.59 of 22, 0.43 of 7. No better than v1; not adopted |
| 5 | smaller wide search (32 / 4.5 / 7), arms B, E | **not run** (stopped for the machine's time limit before it started) |
| 6 | a final rerun of v1 with the script as delivered | **not run** (time limit). Between run 1 and delivery `sem011.py` gained only a log entry for the `+bad` arms and the `Oracle(V3)` variant; no arm's computation changed, but the `code` hashes in the run-1 files are of the earlier text |

Nothing was tuned: v1 was the first configuration and was kept, because the Oracle result removed the reason to tune.

## Marks for a fresh set S9: what they would be, and why I do not propose commissioning it for this mechanism

If S9 (200 stories, new author, S8's brief) were scored with E as frozen, the marks would be:
1. E `stories` exceeds A `stories-2` on said-role stories by 0.05, paired counts reported. **Expected to fail**: development +0.008 and −0.025; Oracle(U2), the ceiling for this kind of mechanism, +0.024 and +0.026.
2. Probes accepted by E (beyond those the usual search verifies) at most 0.05 of the remaining probes per round. Expected to pass narrowly (0.01 to 0.05 in development).
3. Repaired-sentence purity (operation and people) at least 0.80 for D. **Expected to fail** (0.65, 0.50, 0.82, 0.33 on 6 to 22 sentences); E's is not measurable (2 or 3 sentences).
4. Oracle(U2) against A reported as the ceiling, with Oracle(all) beside it. Expected: Oracle(U2) inside one standard error of A; Oracle(all) clearly above.
5. E, emb+words over shuffled + words by 0.05 on said-role stories. Expected to pass (+0.24, +0.31), as it does for A without this mechanism.

**Recommendation: do not spend a fresh set on confirming E.** The development evidence does not support a mechanism worth confirming: its ceiling (Oracle on the unverified stories) is inside the noise on both hold-outs, the only
marks expected to pass are the ones A passes already or that measure caution rather than benefit. What the evidence does point at, each needing its own protocol:
- **The verified evidence, not the rejected stories**: 15% of verified stories verify by a wrong reading, and a quarter to a third of wrong-answer stories verify. Qualifying VERIFIED readings (the leave-fold-out test here,
  applied to every story rather than to the unverified; or requiring that no competing reading of comparable score reaches another answer) is the direct next experiment, and Oracle(all) says there is +0.08 to +0.15 to be had.
- **Arbitration, binding and reference at test time**, where the test reader's errors are; none of them is repaired by more recognition evidence.
- The inconsistent-story probe is cheap and should be kept as a standing control for any answer-supervised arm.

## Limits

One seed, one run per configuration; two development hold-outs, both spent or training sets, both by Claude models; TB's training does not include S8 but S8's includes TB. The label classes depend on my replay of the
register and on one definition of "offered". The consistency test is batch-level. Two-sentence repairs, reference repairs, and the similarity-based form of the generalisation test were not built. Runs 5 and 6 of the log were not run.
The `Oracle(all)` arm replaces readings by labels for the binder and the unsaid costs too, so its gain mixes cleaner recognition evidence with cleaner binding evidence.

## Commands

```
cd q-lm-mid; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 SEM011_CACHE=/tmp/sem011-cache
T10=evalS,evalS2,evalS3,evalS4,evalS5,evalS6,evalS7,trainTA,trainTB,trainTC; T9=evalS,evalS2,evalS3,evalS4,evalS5,evalS6,evalS7,trainTA,trainTC
SEM011_TRAIN=$T10 SEM011_ARMS=A,A+,Oracle,B,C,D,E python3 mid/sem011.py h8.json evalS8        # about 45 minutes
SEM011_TRAIN=$T9  SEM011_ARMS=A,A+,Oracle,B,C,D,E python3 mid/sem011.py hTB.json trainTB
SEM011_TRAIN=$T10 SEM011_ARMS=A++bad,E+bad python3 mid/sem011.py h8-bad.json evalS8          # likewise $T9 / trainTB
SEM011_TRAIN=$T10 SEM009_ARM=words SEM011_ARMS=A,A+,E python3 mid/sem011.py h8-words.json evalS8   # and SEM009_ARM=shuf+words; likewise TB
SEM011_TRAIN=$T10 SEM011_FEED=best SEM011_ARMS=D,E python3 mid/sem011.py h8-feedbest.json evalS8
SEM011_TRAIN=$T9 python3 mid/sem011_diag.py test diag.json trainTB; SEM011_TRAIN=$T9 python3 mid/sem011_diag.py probes probes.json
```
