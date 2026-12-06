# MID-GROUND-001 round 2 (development, 2026-12-06)

**G4 is still sealed.** Rule: [ground-001-stopping-rule.md](ground-001-stopping-rule.md). Round 1: [ground-001-round1.md](ground-001-round1.md). Representation comparison this round draws on:
[ground-repr-001.md](ground-repr-001.md). Script `mid/ground004.py` (ground003's learner imported unchanged; a representation parameter, leave-one-author-out over any sources, and an optional separate penalty
for the pre-trained columns).

## Declared before the fresh set F was scored or read

Written while F was still being authored; nobody on the learner's side had read F's text. F: `data/mid/authored/f`, a new independent author, brief
[briefs/ground-authored-f.md](briefs/ground-authored-f.md) (E's constraints, another variety paragraph). **Set E is development data now** and joins training.

**The round's batch of changes (all of them):**
1. Training on four authors: dev-authored (300), A (250), B (250), E (200): 1,000 stories.
2. The frozen representation joined to words is chosen among: none (words), input embeddings (round 1's choice), and the contextual checkpoints that did best joined to words in
   GROUND-REPR-001's leave-one-author-out table. No other representation is a candidate.
3. A separate L2 penalty for the pre-trained columns (round 1's `next` item): lam_b in {0.01, 0.1, 1}, the named features staying at 0.1. lam_b = 0.1 is round 1's learner.
4. Learner shape: direct or local (round 1's two leading shapes). Nothing else changes: candidates, supervision (answers only), features, optimiser and iterations are ground003's.

**Selection rule (round 1's, over four authors):** leave one author out (train on three of dev-authored, A, B, E; test on the fourth), mean over the four held-out authors of two-operation
reference-expression accuracy, then one-operation expression accuracy; ties to the candidate nearer round 1's learner (emb+words, local, lam_b 0.1). One learner is named by this rule
and only that learner counts for the stopping rule. The others are scored on F for the record and are not used for the rule.

**Marks (unchanged):** on F, two-operation exact answers at least 0.44 and two-operation reference expressions at least 0.25. The learner is deterministic; five seeds change only the order of the
training stories, and the mean of the five is what is compared with the marks. If the marks are met G4 is NOT opened in this session: it is reported.

**Execution mode of every number in this document: native.** Each candidate's value is computed by the operation's native arithmetic (`ground003.calc`), a supplied primitive, at every size; the
acquired programs are checked against it on a grid up to 60 at start and are not what executes. This is round 1's mode, stated rather than repeated silently.

**Candidates, fixed at 00:18Z from GROUND-REPR-001's three-author table (before any four-author fit):** {words; emb+words; ctx0+words; h2xl+words} x {direct, local} x lam_b {0.01, 0.1, 1}
(words has no pre-trained block: one fit per shape): 20 learners. ctx0 is `ckpt/ctx100k-H1@3+K4@3` (round 1's base); h2xl is the GEN-003 second-pass checkpoint
`ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL` (id 1d79f06a…), the two contextual checkpoints with the best two-operation expression accuracy joined to words (0.180 local, 0.179 direct).
Engine for every arm: the heads/1 build (`qlm.so` sha256 565614e2d43c8200…, a copy of the pre-training session's build of qlm branch engine/heads-context, draft PR #42), which reproduces round 1's
numbers exactly on the old checkpoint and the recorded story bits of the new ones (see GROUND-REPR-001). `mid/ground004.py` sha256 at this point: 56fb4bb9fd93fca1….

## Selection (four authors, leave one out; `tables/ground001/round2-selection-loao4.json`, 80 fits)

Mean over the four held-out authors; execution native.

| representation | shape | lam_b | one: answer / expression | two: answer / expression | two-op answers by author, low to high | second operation |
|---|---|---|---|---|---|---|
| **h2xl+words** | **direct** | **0.1** | .472 / .416 | **.375 / .288** | .300 .371 .386 .442 | .520 |
| ctx0+words | direct | 1 | .490 / .429 | .345 / .277 | .280 .350 .357 .392 | .517 |
| h2xl+words | local | 0.1 | .452 / .399 | .332 / .276 | .253 .336 .364 .375 | .489 |
| emb+words | local | 1 | .449 / .401 | .317 / .275 | .287 .317 .321 .343 | .494 |
| ctx0+words | direct | 0.1 | .464 / .399 | .351 / .271 | .307 .343 .371 .383 | .504 |
| emb+words | direct | 0.1 | .476 / .408 | .335 / .270 | .247 .314 .386 .392 | .534 |
| emb+words | local | 0.1 (round 1's learner) | .476 / .423 | .318 / .263 | .287 .300 .307 .379 | .473 |
| words | local | | .456 / .416 | .315 / .257 | .247 .293 .325 .393 | .482 |
| words | direct | | .469 / .380 | .293 / .250 | .207 .307 .307 .350 | .523 |
| every lam_b = 0.01 learner | | | .392 to .460 / .358 to .391 | .283 to .324 / .223 to .244 | | |

- **Named by the rule: h2xl+words, direct, lam_b 0.1** (two-operation expressions 0.288; next 0.277). Its margin over the next six learners (0.011 to 0.020) is far inside the spread between held-out authors
  (0.14 for the named learner), so the rule names a learner; it does not establish that this one is better.
- The separate penalty did not help: 0.01 is worse everywhere, 1 is within noise of 0.1. The named learner uses 0.1, i.e. one penalty as in round 1.
- Adding E to training moves every learner up against the three-author table (two-operation answers about 0.24 to 0.26 there, 0.29 to 0.375 here): more authors, and E is one of the held-out sets.

## Frozen at 01:02Z, before F was opened by the learner's side

- Learner: `mid/ground004.py` (sha256 56fb4bb9fd93fca1…) with ground003.py 1a3cbb6f52d2c4ac…, ground002.py a8a4162ff26ba7fb…, ground001.py b52e8970a583ce45…; `G004_REPS=h2xl+words G004_KINDS=direct G004_LAMB=0.1`, lam 0.1, 120 L-BFGS iterations.
- Representation: `ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL`, id 1d79f06acbeb0889…, states (192 per token); engine `qlm.so` 565614e2d43c8200… (heads/1 build, draft PR #42: an unmerged engine, exploratory checkpoint).
- Training: dev-authored 10a1fd0ed7b8a54d…, A bcccbc9b828c0123…, B 996f360995b662bd…, E b723ccb57ad02026… (1,000 stories; stories with more than five quantities are dropped by the loader, as in round 1).
- Seeds 1 to 5 (training order only). Evaluation: `data/mid/authored/f/items.jsonl`, sha256 86a89ec516554078… as its author recorded it. One evaluation; the other 19 candidates are scored once each for the record.

## Set F, scored once (`tables/ground001/round2-f-frozen.json`; 200 stories, 80 one-operation, 120 two-operation, none dropped)

| frozen learner: h2xl+words, direct, lam_b 0.1 | one: answer / expression | **two: answer / expression** | number of operations | second operation | binding, operations given |
|---|---|---|---|---|---|
| execution native (as declared), each of seeds 1 to 5 and their mean | .600 / .537 | **.583 / .508** | .780 | .658 | .875 |
| execution acquired-only (below), seed 1 | .600 / .525 | .567 / .508 | .805 | .650 | .880 |
| random candidate | .116 | .033 | | | |
| marks | | **.44 / .25** | | | |

- **Both marks are met** (0.583 against 0.44; 0.508 against 0.25), by more than three standard errors each (about 0.045 at 120 stories). **G4 has not been opened, read or hashed by this session**; opening it is the
  lead's and the user's decision under the stopping rule.
- The five seeds are identical to the last digit: with all the training stories used, their order does not change the L-BFGS fit. So "five seeds" adds no information here; the uncertainty is the 120 stories and the one author.
- **Execution.** The declared run computes every value natively (unverified-native for all but ADD). Rerun through `mid/exec_modes.py` with order (supplied, acquired), nothing substituted
  (`mid/ground004_acquired.py`, `round2-f-frozen-acquired-execution.json`): 112,275 supplied calls (ADD), 439,780 by the acquired programs inside their own contracts (9.4 million steps, largest call 16,081), 56 refused
  (0.01%; those candidates then have no value, in training and on F). The marks are met either way; two F stories change answer.

## Read this before treating the marks as progress in the learner

- **F is easier for every learner than E was, and words alone meet the marks.** For the record (`round2-f-record.json`, one fit each, native): words direct .533 / .483, words local .525 / .433, emb+words local lam_b 0.1 (round 1's
  learner, retrained on four authors) .558 / .508. All 20 candidates lie between .508 and .583 two-operation answers and .433 and .525 expressions. The named learner is the joint best on answers; it is not separated from words
  (+0.05, about one standard error).
- **Post hoc, after F was scored** (`round2-f-posthoc-leave-one-training-author.json`): the named learner trained WITHOUT E (round 1's 800 stories) gets .475 / .408 on F, against .442 / .375 on E under the same training. Leaving out
  dev-authored, A or B instead gives .517 / .475, .517 / .433, .542 / .467. So about 0.03 of the gap between E and F is the set, about 0.11 is the fourth author in training, and no single training author carries the result.
- **So what moved is the data, not the learner or the representation.** Round 1's own learner would have met the marks on this set with this training. The marks were "twice the best earlier figures" on another set; they were
  fixed targets and they are met, but the size of the step says that a fourth author is worth more than anything else tried.
- **Independence of F.** Same structure as E by construction (mean 3.05 quantities, 43% of stories with an unneeded one, 53% of values above 20, 25 operation pairs). Exact question sentences shared with training once numbers are
  masked: 2.5% (5 stories; 4 with E, 1 with B). Token coverage by training 98.5% (E by its training: 97.5%). F's brief is E's with one paragraph changed and was written by the lead session; its author is a Claude model like the
  others, told to read only the brief. Labels as its author validated them; not independently audited. A set written to nearly the same brief as a training set is the likeliest reason F is a little easier than E.
- F is development data from now on.

## What did not help (round 1's `next` list)

- A separate penalty for the pre-trained columns: no gain (0.01 worse on every held-out author; 1 within noise of 0.1).
- Contextual states joined to words: the rule named one, by 0.011; on F, h2xl+words, ctx0+words and emb+words are .583, .583, .567. See GROUND-REPR-001.
- Not tried this round: gold per-sentence steps as a supervised ceiling; entity grounding as its own measure; more authors (the one thing the post hoc table says would pay).
- The second operation is still the weakest step (0.58 to 0.69 on F; 0.49 to 0.53 across authors).

## Deviations

- The candidate list was fixed from the three-author table after the declaration's first paragraph was written, and before any four-author fit (noted with its time above).
- Fits were restarted single-threaded at 00:30Z on the lead's instruction; the repeated cells are identical.
- The acquired-execution rerun, the leave-one-training-author table and the overlap counts were made after F was scored. They change no declared number.
- `fit_secs` are from a heavily loaded machine.
