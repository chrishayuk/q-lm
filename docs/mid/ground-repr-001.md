# MID-GROUND-REPR-001: does a better frozen checkpoint ground better? (development, 2026-12-06)

**Status: exploratory, development data only.** One learner, one set of training stories, one selection procedure; only the frozen representation changes. Script `mid/ground004.py`
(ground003's learner imported unchanged), diagnostic blocks `mid/ground004_blocks.py`. Data: `tables/ground001/repr-loao.json` (120 fits), `repr-e.json` (26), `repr-verify.json`.
G4 was not opened. Explicit semantic state is MID-SEM-001's question, not this one's.

## Answer

**Not shown.** Across held-out authors no contextual checkpoint is distinguishable from another, alone or joined to words, and none joined to words is distinguishable from words alone.
On set E the newest checkpoint (second pass, H2xL) joined to words is the best arm of 26 (two-operation answers 0.442 against 0.350 for words), but E is one author, 120 two-operation stories
(standard error about 0.045), and that ordering does not appear in the cross-author table. What is established: pre-trained states carry real signal (every arm is far above its shuffled control), and
contextual states beat bare embeddings on authored language. What is not: that the pre-training gains of the last two days (learned cooperative attention, learned value tables, the second pass; 0.2 bits of
story loss) reach grounding. The block those changes alter, the attention's weighted read, is by itself at the level of the shuffled control here.

## Representations (all frozen; read, never fitted)

| arm | what the learner sees per token | checkpoint (id) | verified before use |
|---|---|---|---|
| words | word identities only, no base | none | |
| emb | input embedding (64), no context | `ctx100k-H1@3+K4@3` array `ein` (545f2672…); identical in every checkpoint below | array hashes on load |
| ctx0 | state after the first contextual pass (192) | `ctx100k-H1@3+K4@3` (545f2672…), round 1's base | reproduces round 1's table to three decimals in all 12 cells checked |
| fr | first pass with learned cooperative attention and refitted roles (192) | `ctx100k-ro30000-H1@3+K4@3-coopFR` (5082d7da…) | array hashes on load; FR-story-open (same sentence model, fa8beefa…): story bits 4.066132, recorded 4.0661 |
| g3c | first pass reading a learned VALUE table (192) | `…-coopFR-story-open-g3C` (0975537d…) | story bits 4.031944, recorded 4.0319 |
| h2xl | SECOND pass: contextual values and a second head (192) | `…-coopFR-story-open-g3H2xL` (1d79f06a…) | story bits 3.890449, recorded 3.890449 |
| shuf, shufh | ctx0 and h2xl with the vocabulary permuted (control) | as above | |

- A state is 192 numbers: columns 0-63 the token's embedding, 64-127 the attention's weighted read, 128-191 the role block. fr, g3c and h2xl differ ONLY in the read block (checked: the other two are
  identical to the last digit); ctx0 differs from fr in the read and role blocks.
- **H2xL+R (`…-g3H2xLR`, 60cba131…, story bits 3.871164 verified) is not a separate arm:** its states equal H2xL's exactly (0 difference on 50 random sequences). It refits the readout, which this learner never reads.
- **Story-memory state is not exposed as a vector** by the engine (a `StorySession` yields corrected log probabilities, not a state), so no story-memory arm was run. The whole story is read as one sequence in every
  arm, as in round 1.
- Engine for every arm: `qlm.so` sha256 565614e2d43c8200…, a private copy of the pre-training session's heads/1 build (qlm branch engine/heads-context, draft PR #42, not merged). It is the only build that
  loads all six checkpoints. g3c, h2xl are labelled exploratory by pre-training and are engine checkpoints of an unmerged branch: "qualified" here means only that the recorded bits reproduce.
- Numbers are shown to the base as one fixed number word (round 1's declaration). **Execution: native** (`ground003.calc`: unverified-native for every operation but ADD, in exec-limits-001's terms; that
  document shows the acquired programs give the same values on 99.99% of these sets' candidate calls). Same in every arm, so it does not bear on the comparison.

## Same everything else

Training stories dev-authored (300), A (250), B (250); answers only; ground003's candidates, features (`match` in every arm), penalty 0.1, 120 L-BFGS iterations; selection by leave one author out. One process, one thread
per fit (BLAS capped at one thread from 00:30Z; the earlier multi-threaded fits give identical numbers). Deterministic: no seeds.

## Leave one author out (mean of three held-out authors; 550 or 500 training stories)

Two-operation answers by author are listed low to high: that spread is the yardstick for every difference in the table.

| representation | shape | one: answer / expression | two: answer / expression | two-op answers by author | second operation | binding, operations given | fit s | parameters |
|---|---|---|---|---|---|---|---|---|
| words | direct | .372 / .282 | .240 / .185 | .200 .257 .264 | .455 | .779 | 19 | 53k |
| emb | direct | .315 / .261 | .170 / .112 | .150 .167 .193 | .367 | .734 | 15 | 6k |
| ctx0 | direct | .410 / .341 | .212 / .126 | .200 .200 .236 | .393 | .736 | 14 | 18k |
| fr | direct | .395 / .333 | .207 / .126 | .193 .193 .236 | .413 | .740 | 16 | 18k |
| g3c | direct | .409 / .328 | .177 / .110 | .147 .164 .221 | .364 | .730 | 13 | 18k |
| h2xl | direct | .399 / .327 | .198 / .110 | .173 .186 .236 | .369 | .746 | 10 | 18k |
| shuf / shufh | direct | .229 / .190, .242 / .165 | .113 / .065, .126 / .082 | .079 to .147 | .294, .313 | .630, .644 | 15 | 18k |
| emb+words | direct | .392 / .307 | .242 / .178 | .213 .250 .264 | .443 | .780 | 18 | 59k |
| ctx0+words | direct | .449 / .385 | .244 / .175 | .229 .250 .253 | .438 | .782 | 21 | 71k |
| fr+words | direct | .445 / .384 | .237 / .170 | .229 .236 .247 | .439 | .774 | 17 | 71k |
| g3c+words | direct | .455 / .373 | .249 / .170 | .243 .247 .257 | .439 | .767 | 16 | 71k |
| h2xl+words | direct | .449 / .388 | .245 / .179 | .227 .250 .257 | .441 | .802 | 14 | 71k |
| words | local | .362 / .292 | .241 / .190 | .173 .264 .286 | .444 | .781 | 54 | 49k |
| emb | local | .321 / .266 | .137 / .100 | .121 .140 .150 | .354 | .748 | 45 | 6k |
| ctx0 | local | .365 / .287 | .184 / .122 | .136 .173 .243 | .384 | .747 | 52 | 18k |
| fr | local | .355 / .266 | .171 / .118 | .127 .157 .229 | .349 | .736 | 45 | 18k |
| g3c | local | .368 / .282 | .191 / .121 | .164 .180 .229 | .364 | .718 | 39 | 18k |
| h2xl | local | .351 / .276 | .235 / .164 | .186 .213 .307 | .396 | .754 | 41 | 18k |
| shuf / shufh | local | .244 / .181, .244 / .199 | .132 / .084, .089 / .062 | .079 to .153 | .295, .307 | .642, .617 | 39 | 18k |
| emb+words | local | .381 / .280 | .260 / .205 | .257 .260 .264 | .451 | .792 | 53 | 55k |
| ctx0+words | local | .360 / .282 | .222 / .180 | .193 .193 .279 | .416 | .768 | 51 | 67k |
| fr+words | local | .381 / .291 | .212 / .166 | .193 .214 .229 | .414 | .773 | 43 | 67k |
| g3c+words | local | .395 / .311 | .219 / .171 | .180 .221 .257 | .409 | .773 | 41 | 67k |
| h2xl+words | local | .428 / .335 | .233 / .175 | .193 .236 .271 | .411 | .780 | 47 | 67k |

Random candidate: one operation 0.11 to 0.14, two operations 0.03 to 0.05. Fit seconds are from a loaded machine (the first rows multi-threaded): order of magnitude only. Feature extraction through the engine is
under a second for 800 stories in every arm, and identical in cost across checkpoints.

## Set E (one author; trained on all 800; development data since round 1)

| representation | direct: one, two (answer / expression) | local: one, two (answer / expression) |
|---|---|---|
| words | .550 / .475, .350 / .317 | .537 / .512, .325 / .283 |
| emb | .450 / .412, .192 / .158 | .438 / .400, .225 / .183 |
| ctx0 | .438 / .400, .367 / .325 | .375 / .350, .333 / .275 |
| fr | .525 / .463, .317 / .267 | .463 / .400, .300 / .258 |
| g3c | .512 / .475, .325 / .283 | .463 / .438, .342 / .292 |
| h2xl | .475 / .463, .375 / .317 | .487 / .450, .367 / .308 |
| shuf / shufh | .425 / .350, .200 / .142; .388 / .338, .150 / .125 | .338 / .325, .217 / .183; .325 / .300, .158 / .117 |
| emb+words | .550 / .487, .392 / .325 | .588 / .550, .300 / .275 (round 1's learner) |
| ctx0+words | .575 / .512, .383 / .308 | .562 / .525, .317 / .275 |
| fr+words | .562 / .512, .408 / .325 | .575 / .525, .342 / .308 |
| g3c+words | .562 / .512, .417 / .342 | .562 / .525, .333 / .300 |
| **h2xl+words** | **.588 / .537, .442 / .375** | .575 / .537, .375 / .358 |

Every round 1 cell (words, emb, ctx0 as `base`, shuf, emb+words) is reproduced exactly. Second operation and binding: `repr-e.json` (binding with operations given 0.78 to 0.84 for every unshuffled arm).

## What carried over, and what did not

- **Carried over: pre-training as such.** Every pre-trained arm is far above its shuffled control in every cell (two-operation answers 0.17 to 0.24 against 0.09 to 0.13 across authors; 0.19 to 0.375 against 0.15 to 0.22 on
  E). The control has the same dimensions and dynamics, so this is what the base knows about words, not capacity.
- **Carried over: context over bare embeddings, on authored language.** ctx0, fr, g3c and h2xl beat emb on one operation in every cell (+0.03 to +0.10 across authors) and on two operations in 7 of 8 cross-author cells and
  every E cell (+0.08 to +0.18 on E). Round 1 saw this; it holds for every later checkpoint.
- **Not carried over: the progression between checkpoints.** ctx0, fr, g3c, h2xl span 0.177 to 0.212 (direct) and 0.171 to 0.235 (local) in two-operation answers across authors, against a spread between held-out
  authors of 0.04 to 0.12 within each arm. The one cell that stands out (h2xl, local, 0.235) comes from one author (0.307) and is absent in the direct shape (0.198, below ctx0 and fr). The older base ctx0 is as good as FR.
- **Not carried over: any pre-trained state beyond words.** Joined to words, the five arms span 0.237 to 0.249 (direct) and 0.212 to 0.260 (local) against words at 0.240 and 0.241: nothing. One-operation answers gain
  about +0.07 with a contextual state in the direct shape (0.445 to 0.455 against 0.372), in all three authors for ctx0 and h2xl: the only consistent addition, and not specific to a checkpoint.
- **A hint, not a result:** on E, joined to words, the direct arms order as the checkpoints do (ctx0 .383, fr .408, g3c .417, h2xl .442 two-operation answers; expressions .308, .325, .342, .375). Four points on one
  author's 120 stories, steps of about half a standard error each, on a set that has guided earlier choices.

## Why (diagnostic): the block that pre-training improved is the weak one here

One 64-column block at a time, across authors (`mid/ground004_blocks.py`):

| block | direct: one, two answers | local: one, two answers |
|---|---|---|
| embedding (emb) | .315, .170 | .321, .137 |
| read, ctx0 / fr / g3c / h2xl | .369 / .315 / .306 / .343, .128 / .128 / .109 / .131 | .327 / .303 / .310 / .303, .127 / .130 / .131 / .131 |
| roles, ctx0 / fr (= g3c = h2xl) | .314 / .333, .188 / .153 | .339 / .332, .156 / .130 |
| shuffled whole state | .229 to .242, .113 to .126 | .244, .089 to .132 |

- **The attention's read, alone, is at the shuffled control's level for two-operation stories** (0.11 to 0.13 against 0.09 to 0.13), in all four checkpoints, and a little above it on one operation. Learned attention,
  learned value tables and the second pass all act on that block. So the last two days of pre-training improved a part of the state this learner gets almost nothing from, however good it has become at predicting the next word.
- **The role block alone is near the embedding's level** (two-operation answers 0.13 to 0.19 against 0.14 to 0.17), and the three blocks together (0.17 to 0.24) are better than any one: what context adds over
  embeddings comes from combining them, mostly on one-operation stories. The refitted roles of FR are not better than ctx0's here (0.153 against 0.188 direct, by author 0.10 to 0.19 against 0.15 to 0.21).

## Set F (fresh author, scored once for round 2; all 1,000 stories in training; direct shape)

Recorded with [round 2](ground-001-round2.md), not used to choose anything. Two-operation answers / expressions: words .533 / .483; emb .442 / .408; ctx0 .525 / .425; fr .508 / .442; g3c .467 / .400; h2xl .475 / .417;
shuffled h2xl .283 / .225; emb+words .567 / .525; ctx0+words .583 / .483; h2xl+words .583 / .508. The same picture on a third evaluation: contextual states above embeddings (+0.03 to +0.08) and far above
shuffled, no order among checkpoints (the oldest is the best alone), and nothing reliable over words (+0.03 to +0.05, about one standard error).

## Limits

- Three authors (four with E), all Claude models, briefs by the learner's author; the unit of evidence is the author, and there are three. No difference between pre-trained arms would survive a correction for the 26 arms.
- One learner. It pools a story or a sentence by averaging states and reads a quantity's own state and its neighbour's: a learner that addresses into the story (reads the state at the position a relation is expressed) might
  use the read block where this one cannot. That is the next thing to try, not a conclusion that the newer states are useless for reasoning.
- The base saw 100k TinyStories sentences; numbers above 20 and several authors' vocabulary are far from that. All checkpoints share embeddings and (fr onward) roles, so the comparison is narrow by construction.
- Binding weaknesses in pre-training (GEN-002, GEN-003: the copy decision) are not measured by this task: quantities are bound by position and the `match` features here, not by the base.
