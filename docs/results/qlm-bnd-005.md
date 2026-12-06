# QLM-BND-005: a distance-aware story read, cooperative fitting, and what fresh prompts show

Status: EXPLORATORY, 2026-12-06 (afternoon). Development data and development prompts only. Select and confirm5 were not
read, and no checkpoint was written or changed. Companion studies in this document: QLM-COHERENCE-003 (minimal pairs),
QLM-AGR-001 (agreement across intervening words), QLM-CORPUS-002 (the corrected corpus).

## Summary

1. **A story read that knows how far back a word was said** (`v6/hist.py`, 14,211 parameters) takes dev from 4.0489 to
   **3.9496** bits. In blind reading it keeps the prompt's characters and adds progression, without the restatement loops
   the undistanced three-sentence read brought this morning. The horizon moves little.
2. **Fresh prompts change the picture.** On a new pool of 47 distinct prompts the baseline's horizon is **1.56**
   sentences, not the 2.55 it has on the 30 prompts used since yesterday, and 29% of stories break at the first
   sentence. The old prompts (two thirds of them the stock "little girl named lily" opening) flattered every arm. The
   distance-aware read's gains replicate in direction on the new pool, at about a third of the size.
3. **Cooperative refit of the INT block lowers bits and does not help reading.** Refitting INT on the new read's states
   gives 3.9005 (−0.049), and in blind reading it gives back what the read gained. Lower loss was again not better
   generation.
4. **A stage fitted through downstream stages on the sentences those stages were fitted on overfits at once.** The same
   read fitted on training sentences 0-29,999 (where the readout and INT were fitted) never improves dev; fitted on
   30,000-59,999 it gains 0.099 bits.
5. **The model does not prefer nonsense, but it fails agreement across intervening words** (0% with a prepositional
   distractor). The subject's number is fully available in the state at the verb; the readout uses it about four times
   too weakly against the adjacent word.
6. **State transitions are a negative result:** a learned map from the previous sentence's mean state is worth 0.009
   bits and nothing in reading.
7. **The corrected corpus (version 2)** is built and lives in `training-corpus/pretrain`. Its controlled retraining is
   not finished (see below).

## 1. The mechanism (`v6/hist.py`, `v6/bnd005.py`)

COHERENCE-002 found that a read over the last three sentences (PREV values, PQC addressing) halves character breaks and
buys them back as restatement loops. The value of a word said what was mentioned, not how long ago. Here:

    r_t += Σ_j b_tj · VP[w_j] (I + M_d(j))             j over the tokens of the last 3 sentences; d(j) = sentences back
    b_tj = softmax_j( (q_t Q)·(e(w_j) K) + q_t·U[:, d(j)] + β[d(j)] )

- **M_d** (64 × 64 per distance): the value's map depends on the distance. A readout refit cannot absorb it, because each
  distance has its own map inside one sum.
- **U, β**: the addressing may prefer a distance, by context and overall.
- VP is BND-001's table, frozen. Q and K start from this morning's fitted three-sentence addressing.
- The INT block (blk001-INT) is **downstream** during the fit: credit is the chain rule through INT's bilinear form and
  the frozen readout, in closed form. Gradients were checked against finite differences (1e-7 to 7e-7).
- The generation path (`hist.GenModel`) matches the fit frame to 1.4e-14 on 40 dev sentences.

A second form, **state transitions** (T_d, 192 × 64 per distance: a learned map from the mean first-block state of an
earlier sentence), was fitted alone and with the read.

## 2. Fits (dev sentences 0-999, bits per token)

| configuration | fitted on training sentences | parameters fitted | dev bits |
|---|---|---|---|
| H2xL+R + PQC (previous sentence) + INT: this morning's leading model | 0-29,999 | | 4.0489 |
| the same with this morning's fitted 3-sentence addressing (INT not refitted) | | | 4.0133 |
| + distance-aware read (Q, K, U, β, M), fitted on **0-29,999** | 0-29,999 | 14,211 | 4.0133 (never improves: 4.018, 4.020, 4.028) |
| + distance-aware read, fitted on **30,000-59,999** ("dv3") | 30,000-59,999 | 14,211 | **3.9496** (deadline at iteration 40, still improving) |
| + read and transitions together | 30,000-59,999 | 51,075 | 3.9960 (the transition maps slow the joint fit) |
| transitions alone on the 1-sentence model ("tr1") | 30,000-59,999 | 12,288 | 4.0402 (−0.009) |
| dv3 + INT refitted at its states ("dv3-int") | 60,000-89,999 | 16,384 | **3.9005** |
| dv3-int + readout refitted ("dv3-int-R") | 0-29,999 | readout | **not completed**: the refit did not return within its 70-minute deadline and was stopped after 88 minutes; no state was saved |

Where the read moves the bits (dev 0-999; cross1: a content word of the previous sentence; cross2: of the two before):

| class | INT, 3-sentence addressing | dv3 | dv3-int |
|---|---|---|---|
| function words | 2.185 | 2.154 | 2.140 |
| copies within the sentence | 6.495 | 6.316 | 6.310 |
| cross1 | 7.041 | 6.716 | 6.561 |
| cross2 | 6.961 | 6.735 | 6.576 |
| new content words | 6.301 | 6.244 | 6.163 |

The fitted distance preference is β = (+0.51, −0.26, −0.25): the previous sentence is preferred, and the maps M_d have
norms near 12, so the value of a word does change with its distance.

### The fitting lesson: disjoint training slices

The readout (+R) and INT were fitted on training sentences 0-29,999. A new stage fitted *through* them on the same
sentences sees their residuals on text they have already fitted; its gradient there is not the gradient on new text. All
three first fits (read, read + transitions, transitions) got worse on dev from the first evaluation. Moving each new
stage to its own slice fixed it. This is one controlled pair (same parameters, same start, same number of sentences),
not a study:

| the distance-aware read | sentences | dev after 5 / 10 / 15 iterations |
|---|---|---|
| shared slice (0-29,999) | 30,000 | 4.018 / 4.020 / 4.028 (start 4.013) |
| its own slice (30,000-59,999) | 30,000 | 3.970 / 3.961 / 3.957 |

Caveats: the value tables (H2xL, PREV) saw sentences 0-99,999, so no slice is unseen by every stage. A shared-slice INT
refit for comparison was started and stopped (machine load); it is owed. Cumulative exposure and compute are in
"Costs".

## 3. Blind reading

Decoding is the same for every arm (T 0.6, top-p 0.8, story cache content 0, cache cap 3). Readers are AI agents in
private directories with no access to the key; one reads in order and one in reverse. The tool (`v6/blind.py`) now rejects
duplicate, missing, malformed or out-of-range judgements, uses a centred prompt-clustered standard error, separates
complete stories from truncated prefixes, and records the sha256 of every model file behind an arm (`blind/arms.json`).
New reader measures: *same character* (through sentence 5 the story stays with the prompt's characters) and *progress*
(of the first 8 sentences, how many add a new event).

### (a) The earlier prompts (`docs/stories/bnd-005/`; rows 49-81 of the old prompt file, seeds 501-502, 66 stories an arm)

Read with the dv3 state at iteration 25 (dev 3.9546). Readers A, B: 89% exact agreement.

| | INT (baseline) | dv3 | tr1 |
|---|---|---|---|
| horizon (sentences) | 2.55 | 2.75 | 2.73 |
| first-sentence breaks | 4.5% | 6.8% | 7.6% |
| well-formed of first 5 | 83.2% | 85.8% | 82.1% |
| same character through sentence 5 | 48% | **87%** | 64% |
| progress (of 8) | 2.99 | **3.58** | 3.12 |
| first breaks: character / loop / nonsense (two readers) | 35 / 15 / 55 | 20 / 23 / 66 | 29 / 17 / 65 |

Paired with the baseline: dv3 same character +0.39 (se 0.07; 31 better, 4 worse), progress +0.60 (se 0.16), horizon
+0.21 (se 0.24). tr1: same character +0.17 (se 0.06), horizon +0.18 (se 0.27), progress +0.14 (se 0.17).

### (b) Fresh prompts (`docs/stories/bnd-005b/`; development prompt pool 1, rows 0-63, the 47 distinct prompts, seeds 601-602, 94 stories an arm)

Final fitted states. Readers C, D: 85% exact agreement, 94% within one sentence.

| | INT (baseline) | dv3 (3.9496) | dv3-int (3.9005) |
|---|---|---|---|
| horizon (sentences) | **1.56** | 1.73 | 1.56 |
| first-sentence breaks | 28.7% | 26.1% | 31.9% |
| well-formed of first 5 | 76.6% | 81.2% | 76.5% |
| same character through sentence 5 | 56% | 69% | 57% |
| progress (of 8) | 2.62 | 3.00 | 2.82 |
| first breaks: character / loop / nonsense (two readers) | 46 / 42 / 79 | 30 / 54 / 78 | 49 / 37 / 88 |
| coherent complete stories | 0 | 0 | 0 |

Paired with the baseline:

| | dv3 | dv3-int |
|---|---|---|
| horizon | +0.18 (se 0.22; 36 better, 38 worse) | +0.01 (se 0.22) |
| well-formed (share of 5) | +0.046 (se 0.031) | −0.001 (se 0.033) |
| progress (of 8) | **+0.38 (se 0.17)** | +0.20 (se 0.16) |
| same character | **+0.13 (se 0.07; 24 better, 11 worse)** | +0.01 (se 0.07) |

The readout refit did not complete (see the fits table), so the final cooperative configuration was not read.

Readings:

1. **The old prompt set overstated every arm.** The same baseline, same decoding: 2.55 on the old prompts, 1.56 on the
   new. The new pool is 47 different openings (animals, groups, two named children, objects); the old was 30 prompts of
   which most were one stock opening, read many times since 5 December. First-sentence breaks on the new pool are 26-32%
   (4-8% on the old). All earlier horizon figures (2.22, 2.74) belong to the old prompts and are not estimates for
   prompts in general.
2. **The distance-aware read's gains hold in direction**: characters and progression improve on both prompt sets; on the
   new one the sizes are about a third (same character +0.13 against +0.39). Loops rise (42 → 54 first breaks), less
   than the undistanced read's this morning (7 → 39), but the trade is not gone.
3. **The cooperative INT refit is negative in reading.** It has the best bits of any model so far and reads like the
   baseline. By prompt kind (reader C): on prompts that name a character its horizon is 2.31 against the baseline's
   1.85; on prompts that do not, 1.22 against 1.53. INT refitted on the read's states leans on the read, and where the
   prompt gives the read little (no name) the sentence form suffers. This is one reading; the split was made after
   seeing the result.
4. No story is coherent to its end in any arm.

Automatic measures on (b) (`v6/storygen_score.py`, with three new text measures):

| measure | INT | dv3 | dv3-int |
|---|---|---|---|
| name recall | 0.089 | 0.209 | 0.299 |
| name intrusion | 0.099 | 0.071 | 0.090 |
| pronoun agreement | 0.872 | 0.851 | 0.799 |
| copies an earlier sentence | 0.201 | 0.243 | 0.199 |
| restates an earlier sentence (new) | 0.108 | 0.132 | 0.162 |
| sentences with new content (new) | 0.551 | 0.551 | 0.586 |
| prompt content persisting late (new) | 0.020 | 0.034 | 0.090 |
| J1 bits per token | 3.081 | 3.051 | 3.247 |

The automatic measures again rank dv3-int first on names and persistence, and the readers do not. Pronoun agreement,
0.97-1.00 on the old prompts, is 0.87 on the new ones for the baseline.

## 4. Does the model prefer nonsense? (QLM-COHERENCE-003; `v6/coh003_mp.py`)

COHERENCE-002 reported that the model gives its own generated nonsense fewer bits than real sentences. Generated text is
drawn from the model's own distribution, so that does not show a preference for nonsense. Matched pairs do: a pair is
correct when the valid sentence has the higher total log-probability. Real sentences are dev 2000-2499 (never used in
fitting), each against one generic corruption of itself.

| pairs | n | H2xL+R correct | + INT correct | margin with INT (bits) |
|---|---|---|---|---|
| real vs two adjacent words swapped | 428 | 98.8% | 99.1% | 22.7 |
| real vs a window of 4 words shuffled | 407 | 99.5% | 100% | 31.2 |
| real vs one content word replaced (frequency-matched) | 408 | 94.6% | 94.6% | 13.8 |
| real vs one word deleted | 428 | 75.2% (90.4% per token) | 81.3% (91.6%) | 6.2 |
| agreement, adjacent ("the dog is / are happy") | 240 | 91.7% | 91.2% | 5.9 |
| agreement across a prepositional phrase | 120 | **0%** | **0%** | −4.6 |
| agreement across a relative clause | 120 | 50% | 52.5% | 0.2 |
| has / have | 100 | 65% | 64% | 1.6 |
| verb form after "wanted to" | 40 | 100% | 100% | 11.9 |
| pronoun case after "gave" | 50 | 100% | 100% | 11.4 |

The model does **not** systematically prefer invalid language: local corruptions lose by 14 to 31 bits. COHERENCE-002's
statement should be read as "generated nonsense is high-probability text under the model", which is true of any model's
samples. What it cannot do is hold a grammatical relation across intervening words. INT widens every margin and changes
no verdict.

## 5. Agreement across intervening words (QLM-AGR-001; `v6/agr001.py`)

At the verb's position of each agreement pair, with the readout's logit difference (correct verb − wrong verb)
decomposed exactly by block of the state (the readout is linear), probes for number, and activation patching against a
counterpart sentence with one noun's number flipped. No grammar is given to any model: the templates and labels are
measurement only.

| | adjacent | prepositional distractor | relative clause |
|---|---|---|---|
| correct | 92.5% | 0% | 50% |
| margin (nats) | +3.67 | −3.34 | +0.15 |
| of which e(cur), the word before the verb | +3.53 | **−2.46** | 0.00 |
| the read r | 0.00 | −0.24 | +0.01 |
| H1 / K4 / INT | +0.04 / 0 / +0.10 | −0.60 / +0.16 / −0.21 | 0 / +0.15 / −0.01 |
| read weight on the subject noun, head 1 / head 2 | (no candidate) | 0.27 / 0.05 | 0.00 / 0.00 |
| probe, subject's number from the whole state (held-out nouns) | 95% | **100%** | **100%** |
| probe from the read r alone | 50% | 100% | 100% |
| patching: total effect of flipping the SUBJECT's number (nats) | 7.34 | **1.09** | 0.38 |
| ... carried by the read r | 0 | 0.86 | 0.38 |
| patching: total effect of flipping the DISTRACTOR's number | | **4.79** | 0.76 |
| ... carried by e(cur) | | 4.29 | 0.02 |

1. **The information is there.** The subject's number is linearly decodable at the verb from the read alone, on nouns
   the probe never saw. Head 1 puts 27% of its weight on the subject across a prepositional phrase.
2. **It is used, in the right direction, far too weakly.** Flipping the subject moves the verb by 1.09 nats, through the
   read. Flipping the distractor moves it by 4.79 nats, through the current-word pathway (the readout's bigram: "trees
   are"). The model is a strong bigram with a weak correction, and agreement needs the reverse when a noun phrase
   intervenes.
3. **Across a relative clause** the word before the verb ("garden") carries no number, the subject's effect is 0.38
   nats, and the model always chooses the singular: 50%.
4. **INT does not repair it** (−0.21 nats on the distractor pairs). The interaction that is needed is "the current word
   is a noun inside a modifier, so take number from the read"; nothing in the fit made INT learn it, and the
   construction is rare in the 30,000 sentences INT saw.

This is the same shape as the story-level failure: retrieval works, and the decision to *use* the retrieved value over
the local continuation is too weak. It gives a measurable target (the subject-flip effect against the distractor-flip
effect, 1.09 : 4.79) for any mechanism meant to fix binding, grammatical or semantic.

## 6. The corrected corpus (QLM-CORPUS-002)

Version 2 of the TinyStories preparation lives in `~/chris-source/training-corpus/pretrain` (generator
`tinystories/prep.py`, manifests in `releases/`); q-lm reads it through the link `data/ts2`. Version 1 (`data/ts`) is
unchanged. A sentence now ends after its closing quote, never inside an open quotation, and nothing is dropped.

| training stories 0-19,999 | version 1 | version 2 |
|---|---|---|
| sentences | 346,098 | 347,067 |
| tokens kept of the source | 97.5% | 100% |
| stories with a dropped piece | 9.3% | 0 |
| sentences with unbalanced quotation marks | 10.4% | 1.4% |
| sentences starting mid-dialogue | 2.1% | 0.2% |
| adjacent sentences adjacent in the source | 99.5% | 100% |
| mean / 99th percentile length | 12.0 / 31 | 12.3 / 34 |
| word types / unknown-token rate | 10,804 / 0.055% | 10,863 / 0.057% |

**Development prompt pool 1** (`pretrain/data/devprompts-v1`): validation stories 10,000-10,999 that are not copies of a
training story or of validation stories 0-3,999: 483 stories, 311 distinct prompts. About half of TinyStories'
validation stories are exact copies of training stories (511 of that thousand). Rows 0-63 were read here; uses are logged
in `pretrain/releases/devprompts-v1-use.tsv`. The old prompt file is spent.

**Controlled retraining: not finished.** A full rebuild (embeddings, HMM, attention) costs about 12 hours by the version 1
records, so the comparison is a *tail tier*: version 1's representations, attention and FR readout held fixed, and the
learned tail (H2x, H2xL, +R, PREV, PQC, INT) refitted on version 2 text (`runs/corpus2/retrain.sh`, shadow root
`runs/corpus2/root`). The first run was starved by machine load and reached only an under-trained H2xL+R:

| stage | version 2 tail (truncated) | version 1 recorded |
|---|---|---|
| H2x (30k sentences) | 4.3720 at iteration 20 (deadline) | 4.3485 at iteration 20; best 4.3468 |
| H2xL (100k) | 4.3228 at iteration 10 (deadline) | 4.3034 at iteration 10; best 4.2482 at 60 |
| H2xL+R | 4.2890 after 67 readout iterations (deadline) | 4.2287 after 546 |
| PREV, PQC, INT | not fitted | 4.1594, 4.1289, 4.0489 |

Each model's bits above are on its own corpus's dev text. On the **same** text (dev sentences 0-999):

| model | version 2 dev, all | version 2 dev, the 868 sentences identical in both | version 1 dev, all |
|---|---|---|---|
| version 1 H2xL+R (converged) | 4.2950 | 4.1516 | 4.2287 |
| version 2 tail H2xL+R (truncated) | 4.2890 | 4.2455 | 4.3777 |
| version 1 + PQC | 4.1978 | 4.0417 | 4.1289 |
| version 1 + PQC + INT | 4.1300 | 3.9616 | 4.0489 |

The version 1 model loses 0.07-0.08 bits moving to the version 2 dev text (the dialogue it never saw whole). The
under-trained version 2 tail already equals it there, while being 0.09 worse on the identical sentences, so its gain is
on the sentences version 2 changed. That is suggestive and no more: the tail is truncated (10 of 60 value iterations,
67 of 546 readout iterations) and nothing was generated from it. To finish:
`INIT_H2xL=H2xL M_H2xL=100 M_R=80 M_PREV=40 M_PQC=45 M_INT=60 sh runs/corpus2/retrain.sh tail H2xL H2xL+R PREV PQC INT`,
then `runs/corpus2/compare.py`, then both models on identical prompts from the pool.

## 7. Engine

Engine repository `chrishayuk/qlm`, main at 53fd420. Nothing was merged, tagged or published.

| PR | branch | head | state | what |
|---|---|---|---|---|
| #41 | `research/gen003-values` | 54d71dd | open, mergeable | learned value tables; `log_probs_from` |
| #42 | `engine/heads-context` (on #41) | 534a612 | open, mergeable | further heads, contextual values, read plans |
| #49 | `engine/interaction-block` (on #42) | 7bdc68a | draft | the INT block: outputs, credit for P, R, O and for its input |
| #50 | `engine/story-read` (on #49) | a99b17d | draft | PREV / PQC as a story read in `StorySession` and `score_story` |
| #54 | `engine/story-read-distance` (on #50) | be73313 | draft | this document's distance parts (M, U, β); T is not ported |

- **Qualification** (`scripts/qualify.sh`: fmt, clippy, Rust tests, every Python parity suite): #50's tip passed on main
  53fd420 (438 tests) and #54 on the same (440). #41, #42 and #49 passed on main 6a1f4f1; their pushed heads add the
  merge of 53fd420 (`qlm-synth` only) and were not re-qualified one by one.
- **Pinned CLI output** (BC explain and predict, FR predict, explain and generate, story generate): byte-identical
  between main's build and #50's, compared with `cmp`.
- **Parity with the numpy reference** (dev 0-999): previous-sentence reads 4.4e-16; Q, K, VP credit 5e-15 to 3e-14; INT
  outputs 3.7e-16 and credit 1.4e-14; generation logits 3.0e-14 over 1,497 positions of 20 stories. Distance-aware read
  (`tools/story_read_distance_parity.py`): reads 1.6e-15; credit for Q, K, U, β, M at most 1.0e-14; logits against
  `hist.GenModel` 4.3e-14 (1,738 positions); the numpy dev bits reproduce 3.9496 and 3.9005.
- **Native generation** of H2xL+R + PREV/PQC + INT works (about 345 tokens/s, one session).

Gaps between native support and this document's model:

1. No checkpoint format or capability names for the story read, its distance parts, or the interaction block: models
   are assembled in Python, so the `qlm` CLI cannot load them.
2. The fit loop (optimiser, early stopping, alternation, slices) is still numpy (`v6/bnd005.py`); the engine has the
   forward and credit kernels.
3. `storygen.py` still generates through `hist.GenModel`, not the engine model.
4. A sentence with no tokens is skipped by `GenModel.push` and counted by the engine and by `Hist`.
5. `explain` and interventions refuse models with a story read or an interaction block.
6. The distance parity ran on a build of the uncommitted tree with the same code as the pushed commit; it should be
   re-run on the committed build.

Merge order when decided: #41, #42, #49, #50, #54.

## Costs

| fit | training sentences | positions | iterations | wall (contended machine, 3-4 threads) |
|---|---|---|---|---|
| distance-aware read (dv3) | 30,000 (30,000-59,999) | 392k, 13.0M read candidates | 40 | 3,129 s |
| INT refit (dv3-int) | 30,000 (60,000-89,999) | | 35 | 2,400 s |
| readout refit (dv3-int-R) | 30,000 (0-29,999) | 397k | not completed | stopped at 5,400 s |

Cumulative exposure of the leading research model: representations and value tables 100,000 sentences; attention
15,000; readout and first INT 30,000; the read 30,000 more; the INT refit 30,000 more. Generation with the 3-sentence
read ran at about the same speed as the baseline on the same loaded machine (the three arms of (b) finished together).

## Not done, and limits

- **Readers are AI agents**, not people. No human review was done.
- **Prompt sets.** Reading (a) reused 30 prompts read many times before; (b) is the first on fresh prompts, and it
  lowers every earlier figure. Further readings should use unread rows of the pool.
- **The dv3 fit stopped at its deadline** still improving; the stories of (a) used its iteration-25 state.
- **The cooperative readout refit did not complete**, so "read, INT and readout fitted together" is still untested;
  the machine was needed back and heavily loaded (load 25-130 through the afternoon).
- **Staged fitting** is shown by one controlled pair for one stage. The shared-slice INT comparison, rotating slices and
  a full-corpus cooperative refinement are owed, with exposure and compute matched.
- **Version 2 retraining** is unfinished, and when finished is a tail tier, not a rebuild from the embeddings up.
- **Agreement**: diagnosis only. No mechanism was fitted for it.

## Next

1. **Evaluate on the new pool from now on**, and treat 1.6 sentences and 29% first-sentence breaks as the baseline to
   beat. The first sentence after a varied prompt is now the largest single failure.
2. **Keep the distance-aware read; do not adopt the INT refit as fitted.** Fit INT and the read *jointly* on a slice
   neither has seen, with the readout refit after, and read it blind before believing its bits.
3. **Strength of use.** The agreement study gives a target: the read's information is present and under-weighted
   against the current word. A gate-like interaction between the current word's class and the read (which INT has the
   form for) fitted on far more than 30,000 sentences is the general candidate; measure it on the subject-flip /
   distractor-flip ratio and on story-level character breaks together.
4. **Finish the version 2 tail** and read both models on identical prompts.
