# QLM-STORY-CONTEXT-001, INTERIM (transformers only): reading earlier sentences helps names and the next sentence, but costs new words and later sentences

**INTERIM.** These are the transformer readings only: 0a, 0b, 1, 3 and 6. The Q-LM arms wait for
the penalised readout's qualification (step 4, the research session). Generation (reading 4) and
the human reading (5) are not run. The final results go to `docs/results/story-context-001.md`.

**Protocol:** `docs/qlm-story-context-001-protocol.md`, frozen at 0bd48f3. Amendments:
- 7ceae42: reading 6;
- c3e6a7d: the default-path check on CPU, and counting corrections;
- cb379d9: reading 0 restated as 0a and 0b.

**Run:**
- ST training 2026-11-30T23:36:11Z to 2026-12-01T00:03:05Z, on MPS with one CPU thread.
- Scoring 00:03:12Z to 00:04:10Z, rerun 00:04:35Z to 00:05:40Z (see the amendment at the end).
- Logs: `docs/tables/story001-step3.{log,json}`. Harness: `v6/story001.py`. ST mode: `transformer/train.py` with `STORY=1 BATCH=5`.

**Order, stated plainly:**
- The cb379d9 amendment (reading 0 → 0a/0b) arrived after ST training had started.
- Before it arrived, I had seen the first ST model's per-index bits, which `train.py` prints at the end of training (TF-ATT-1 s1, index 1: 1.4786).
- I had also run a diagnostic on that model, below.
- No reading had been computed by the scorer. The scorer was changed to the amended reading 0 before its first run.

## Setup

**Models:**
- S is the existing sentence-level checkpoints `llama-L1-nomlp{-H1}-sel-100000-s{1,2,3}`.
- ST is new: `llama-L1-nomlp{-H1}-story-b5-st5891-sel-100000-s{1,2,3}`.
- Both use the llama arm with the MLP ablated: one layer, width 128, 1 or 4 heads.
- ST has one extra output class, the story-end token. It is a target only and excluded from every bits figure, which gives 1,157,632 parameters against 1,157,504.

**Token matching:** S's 6,000 × 64 presentations were replayed from `train.py`'s seeds. ST used 5,891 steps × 5 chunks. The presented counts in each ST `.bits` file equal the plan exactly.

| seed | S targets | ST targets, story-end excluded | difference | ST incl. story-end | ST with padding | S with padding |
|---|---|---|---|---|---|---|
| 1 | 5,264,992 | 5,262,853 | −0.041% | 5,288,521 | 6,902,876 | 12,839,344 |
| 2 | 5,259,271 | 5,262,519 | +0.062% | 5,288,137 | 6,910,312 | 12,798,128 |
| 3 | 5,262,881 | 5,260,374 | −0.048% | 5,285,936 | 6,913,925 | 12,834,448 |

**ST holdback:** 668 of the 6,685 stories in every seed (752 to 778 chunks). Same optimiser, learning rate and early-stopping rule as S.

**Structural checks** are asserted in `train.py` before training and passed in all six runs:
- START is the input after every END, and END is never an input;
- each input is the previous target otherwise;
- targets minus the story-end token are exactly the chunk's words and ENDs, in order;
- the story-end token comes last, with START as its input;
- the holdback shares no story with training;
- select is 25,781 tokens.

**Evaluation:**
- The story-level select set is 121 stories, 1,993 sentences, 25,781 tokens in 145 chunks.
- S is scored on the same tokens, each sentence in isolation: the saved S dumps, sliced. Re-scoring alone reproduced them with a maximum gap of 0.0.
- Paired bootstrap over the 121 stories: 95%, 10,000 resamples, seeds pooled per family (Σ bits / Σ tokens).
- A difference counts at an interval excluding 0 and |diff| ≥ 0.05.

## Per arm: bits per token on story-level select, by sentence index in the story

| arm | all | index 1 | index 2 | index 3-5 | index 6+ |
|---|---|---|---|---|---|
| TF-ATT-1 s1 S / ST | 4.4742 / 4.5517 | 1.6063 / 1.4786 | 4.1994 / 3.9482 | 4.4026 / 4.4688 | 4.7984 / 4.9276 |
| TF-ATT-1 s2 S / ST | 4.4961 / 4.5320 | 1.6124 / 1.5267 | 4.2351 / 3.9071 | 4.4419 / 4.4333 | 4.8152 / 4.9080 |
| TF-ATT-1 s3 S / ST | 4.4458 / 4.5520 | 1.5914 / 1.5373 | 4.1542 / 3.9190 | 4.3656 / 4.4626 | 4.7727 / 4.9267 |
| TF-ATT-4 s1 S / ST | 4.1850 / 4.1994 | 1.4823 / 1.2860 | 3.8398 / 3.5651 | 4.0861 / 4.0907 | 4.5076 / 4.5704 |
| TF-ATT-4 s2 S / ST | 4.1807 / 4.1638 | 1.4885 / 1.2596 | 3.8482 / 3.4847 | 4.1055 / 4.0615 | 4.4938 / 4.5357 |
| TF-ATT-4 s3 S / ST | 4.1652 / 4.1554 | 1.4542 / 1.2635 | 3.8350 / 3.4982 | 4.0778 / 4.0520 | 4.4837 / 4.5246 |
| tokens | 25,781 | 1,678 | 1,488 | 5,329 | 17,286 |

## Reading 0

**0a, the gate: PASS in all six ST checkpoints.**
- Each story's first sentence (121 sentences, 1,678 tokens) was scored twice with the same checkpoint: within its chunk (the ST dump) and as an isolated sentence (S execution).
- The two agree exactly: max 0.0 and mean 0.0 bits, against the gate of ≤ 1e-4 and ≤ 1e-5.
- A causality probe on TF-ATT-1 s1 agrees: randomising every token after a cut point changed no earlier cost (0.0, 30 chunks).

**0b, descriptive: the training-regime effect at sentence index 1.** This is ST − S between the independently trained models.

| | ST − S at index 1 |
|---|---|
| TF-ATT-1 | −0.089 [−0.133, −0.039] (s1 −0.128, s2 −0.086, s3 −0.054) |
| TF-ATT-4 | −0.205 [−0.231, −0.178] (s1 −0.196, s2 −0.229, s3 −0.191) |

Where 0b comes from (diagnostic, TF-ATT-1 s1):
- **It sits on the first word.** At position 0 the cost is 4.41 bits under S and 1.56 under ST. Positions 1 to 7 are within ±0.3.
- **ST has learned that a lone START opens a story.** 62.5% of training stories begin "once upon a time", against 4.2% of all sentences; 106 of the 121 select first sentences do. S sees every sentence start the same way.
- **The same prior hurts ST on a sentence presented alone.** Index ≥ 2 sentences scored by ST in isolation cost 5.643, against 4.766 in their chunks and 4.674 under S.

## Reading 1: ST − S at sentence index ≥ 2

| | ST − S (as registered) | net of 0b (ST − S at ≥ 2, minus at 1) |
|---|---|---|
| **TF-ATT-1, index ≥ 2** (24,103 tokens) | **+0.085 [+0.056, +0.112]: counts (worse)** | +0.174 [+0.125, +0.219]: counts |
| **TF-ATT-4, index ≥ 2** | +0.010 [−0.021, +0.038]: does not count | +0.215 [+0.170, +0.257]: counts |
| TF-ATT-1, index 2 (1,488) | −0.272 [−0.352, −0.192]: counts | −0.182 [−0.262, −0.105]: counts |
| TF-ATT-4, index 2 | −0.325 [−0.396, −0.256]: counts | −0.120 [−0.189, −0.052]: counts |
| TF-ATT-1, index 3-5 (5,329) | +0.052 [+0.015, +0.088]: counts | +0.141 [+0.079, +0.198]: counts |
| TF-ATT-4, index 3-5 | −0.022 [−0.060, +0.014] | +0.184 [+0.136, +0.229]: counts |
| TF-ATT-1, index 6+ (17,286) | +0.125 [+0.095, +0.156]: counts | +0.215 [+0.158, +0.268]: counts |
| TF-ATT-4, index 6+ | +0.049 [+0.012, +0.084] (under 0.05) | +0.254 [+0.200, +0.303]: counts |

**Reading:** a one-block transformer given the earlier sentences gains on the second sentence (−0.27 and −0.33) but not overall.
- From the sixth sentence on it is worse than reading each sentence alone: +0.125 for TF-ATT-1; +0.049 for TF-ATT-4, which does not reach 0.05.
- Net of the regime effect, every index from 3 is worse.
- Over all of index ≥ 2, TF-ATT-1 is worse (counts) and TF-ATT-4 is level.

## Reading 3: where it helps (retrieval class; END excluded from the classes)

| class (tokens) | TF-ATT-1 ST − S | TF-ATT-4 ST − S | net of 0b, TF-ATT-1 / TF-ATT-4 |
|---|---|---|---|
| (a) earlier in the same sentence (1,511) | −0.124 [−0.227, −0.029]: counts | +0.037 [−0.022, +0.097] | −0.034 [−0.152, +0.072] / +0.243 [+0.177, +0.309]: counts |
| **(b) only in an earlier sentence (10,943)** | **−0.146 [−0.192, −0.097]: counts** | **−0.256 [−0.297, −0.215]: counts** | −0.057 [−0.116, +0.002] / −0.051 [−0.105, +0.002] |
| (c) new (11,334) | +0.321 [+0.279, +0.361]: counts | +0.228 [+0.189, +0.267]: counts | +0.410 [+0.375, +0.444] / +0.433 [+0.390, +0.472]: count |
| END (1,993) | +0.018 [+0.003, +0.033] | +0.032 [+0.019, +0.045] | |

**Reading:** context is used for retrieval.
- Words seen only in an earlier sentence get cheaper: −0.15 and −0.26, both count.
- Words not seen before get dearer by about as much: +0.32 and +0.23.
- Net of 0b, the class (b) gain is −0.05 to −0.06, and its interval just includes 0.

### Names (reading 3, names part)

The name lexicon (57 words, after "named" ≥ 5 times) contains the flagged false positive "the".
- The rule was fixed in advance, so it stays in.
- **"the" dominates the name tokens:** 888 of the 1,808 name tokens in select are "the". So are 733 of the 1,468 "names in an earlier sentence".
- The without-"the" rows are the interpretable reading for character recall and are the reading of interest. Both are reported, labelled.

| | TF-ATT-1 ST − S | TF-ATT-4 ST − S |
|---|---|---|
| **names in an earlier sentence, without "the" (735)** | **−2.006 [−2.366, −1.673]: counts** (S 6.870, ST 4.864) | **−2.310 [−2.632, −1.992]: counts** (S 6.657, ST 4.347) |
| names, first mention, without "the" (185) | +0.103 [−0.159, +0.342] | +0.221 [+0.011, +0.410]: counts |
| names in an earlier sentence, with "the" (1,468, as registered) | −0.910 [−1.125, −0.721]: counts | −1.077 [−1.293, −0.882]: counts |
| names, first mention, with "the" (325, as registered) | +0.308 [+0.155, +0.449]: counts | +0.366 [+0.239, +0.487]: counts |
| net of 0b, earlier sentence, without "the" | −1.917 [−2.242, −1.613] | −2.105 [−2.421, −1.804] |
| net of 0b, earlier sentence, with "the" | −0.820 [−1.009, −0.648] | −0.871 [−1.085, −0.689] |

What the "the" tokens contribute to the "with" row, by token-weighted subtraction: about +0.19 bits (TF-ATT-1) and +0.16 (TF-ATT-4) on their 733 tokens. That is, ST makes "the" slightly dearer, and those tokens halve the registered names reading.

## Reading 6: name recall by sentence distance k to the previous mention (amendment 7ceae42)

Buckets under 100 tokens are **descriptive only** (marked *). The without-"the" rows are the reading of interest.

| k | tokens, without / with "the" | TF-ATT-1 ST − S, without "the" | TF-ATT-4 ST − S, without "the" | TF-ATT-1 / TF-ATT-4, with "the" |
|---|---|---|---|---|
| 0 (same sentence) | 21* / 208 | −2.235 [−3.019, −1.456]* | −2.205 [−2.942, −1.397]* | −0.168 [−0.347, +0.006] / −0.156 [−0.338, +0.018] |
| 1 | 283 / 584 | **−2.707 [−3.125, −2.288]** | **−2.996 [−3.376, −2.612]** | −1.245 [−1.555, −0.956] / −1.400 [−1.713, −1.098] |
| 2 | 196 / 323 | **−2.088 [−2.418, −1.767]** | **−2.472 [−2.763, −2.200]** | −1.198 [−1.469, −0.952] / −1.455 [−1.720, −1.201] |
| 3-4 | 133 / 221 | **−1.645 [−2.008, −1.310]** | **−2.001 [−2.324, −1.698]** | −0.730 [−1.064, −0.400] / −0.986 [−1.240, −0.741] |
| 5-9 | 78* / 120 | −0.425 [−0.691, −0.110]* | −0.717 [−1.167, −0.288]* | −0.194 [−0.372, +0.046] / −0.390 [−0.694, −0.065] |
| 10+ | 24* / 27* | −0.013 [−0.630, +0.713]* | +0.129 [−0.339, +0.672]* | +0.076 [−0.517, +0.836]* / +0.219 [−0.211, +0.780]* |

**Reading:** both transformers recall a name from an earlier sentence strongly: −2.7 and −3.0 bits at k = 1.
- The gain falls with distance: about −2.1 to −2.5 at k = 2 and −1.6 to −2.0 at k = 3-4.
- It is small at 5-9 (descriptive only).
- At 10+ there is none (24 tokens, descriptive only).
- TF-ATT-4 is ahead of TF-ATT-1 at every k from 1 to 9.

## What the interim says

- **The transformers do use earlier sentences.** Name recall is large and distance-graded, and words from earlier sentences get cheaper.
- **The net effect on select is nil (4 heads) or negative (1 head).** New words and sentences 6+ get dearer.
- **Net of the first-sentence regime effect (0b),** index ≥ 2 is worse for both families. Only the second sentence and names gain.
- **The Q-LM readings (2, and its parts of 3 and 6) wait.**

## Amendment

**2026-12-01T00:05Z, analysis defect after results were visible (no reading changed).**
- In the first scoring run, the bootstrap interval for reading 6, k = 10+ without "the", TF-ATT-4 (24 tokens), was NaN: one of the 10,000 resamples drew no token of that bucket.
- Resamples with no token are now dropped and counted (`empty_resamples` in the JSON), and scoring was rerun with the same RNG draws.
- That interval is now [−0.339, +0.672], from 9,999 resamples. Every other point estimate and interval is identical to the first run. The bucket is descriptive only (under 100 tokens) either way.
