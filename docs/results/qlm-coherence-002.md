# QLM-COHERENCE-002: sentence-internal coherence, and a second contextual block (QLM-BLK-001)

Status: EXPLORATORY, 2026-12-06 (a 150-minute session). Development data and development prompts only. Select and
confirm5 were not read, and no checkpoint was written or changed. (COHERENCE-001's "follow-up: decoding diagnostic"
section was provisionally also called COHERENCE-002. This document is the sentence-internal study the 2026-12-06 review
named QLM-COHERENCE-002.)

## Summary

1. **Diagnosis.** The model rates its own nonsense as *more* probable than real sentences (2.89 vs 4.11 bits per
   token), and separates nonsense from good sentences by only 0.40 bits where J1 separates them by 1.05. The cause is
   representation and readout, not sampling. Separately, the corpus's segmentation breaks dialogue: 10.4% of training
   sentences have unbalanced quotes, and dialogue turns are dropped.
2. **A second contextual block of explicit second-order interactions (INT, 16k parameters)** takes dev from 4.1289 to
   **4.0489**, the largest step since H2x. In blind reading over four seeds and four readers it raises well-formed
   sentences from 3.72 to **4.20 of 5** (+0.48, se 0.14) and the horizon from 2.22 to **2.74 sentences** (+0.52,
   se 0.21).
3. **Negative results.**
   - A second attention (ATT) fails (−0.006, then worse).
   - Stacking a second INT stage gains nothing.
   - Rank 128 is barely better than rank 32.
   - Half the story cache does not restore names.
   - A 3-sentence read window trades character breaks for restatement loops: unfitted, horizon −0.22. With the
     addressing fitted (dev 4.0925, the best first block), the horizon is neutral (+0.03), with character breaks
     31 → 14 and loops 7 → 39.
4. **Cost of INT.** Character first breaks rise from 39 to 64: stock names intrude. The next target is cross-sentence,
   not sentence form.

## Starting point

The best configuration from BND-004 is H2xL+R + PQC, T 0.6 / top-p 0.8, story cache_content 0. Its blind horizon is
about 1.8 sentences. Within-sentence nonsense is the first failure in about 65% of its stories. The configuration is
preserved with sha256 hashes of every artifact, the fitting provenance, the decoding settings and the exact command in
`docs/tables/explore/coherence-candidate-bnd004.json`.

## 1. Diagnosis

### Training-data segmentation (a data cause)

`tools/ts_prep.py` splits sentences at `.`, `!` or `?` followed by whitespace, and keeps pieces of 2 to 40 tokens. In
dialogue, the closing quote stands between the punctuation and the space (`shirt?" Her mom`), so the split does not
happen there. It happens inside the quotation instead (`said, "Mom, I found this needle. Can you ...`). Merged pieces
over 40 tokens are **dropped**, so whole dialogue turns disappear from stories, and the pieces that remain are
half-quotes. The first training story shows both: `lily went to her mom and said , " mom , i found this needle .` has
its quotation opened and never closed, and the next three sentences of the original story are missing.

| | share |
|---|---|
| training sentences with a quotation mark | 16.8% |
| training sentences with an **odd** number of quotation marks (unbalanced) | **10.4%** |
| training sentences starting mid-dialogue (a closing quote or punctuation first) | 6.1% |
| generated sentences (BND-004 best) with an odd number of quotation marks | 16.6% |
| reader-flagged nonsense first breaks (BND-004 best) that contain a quotation mark | 12 of 40 (30%) |

The model reproduces the corpus's broken dialogue faithfully. Readers' examples such as `tim says sam .` and
`" ben says .` are the shape of the training fragments. **Fix (not done here; it changes every artifact):** split after
the closing quote as well (`[.!?]"?\s`), keep each dialogue turn whole, and record dropped pieces rather than silently
removing them. Every model would then need refitting on the new segmentation. Recommended before the next large refit.

### Teacher-forced: does the model know its nonsense is nonsense? (`v6/coh002_tf.py`, `docs/tables/explore/coherence-002-tf.json`)

The BND-004 best arm's sentences (seed 301) are split by the two blind readers into PASSED (before both readers' first
break, 44 sentences) and NONSENSE (a first break typed nonsense, 22). Each is scored alone, teacher-forced, by the
sentence model (H2xL+R) and by the external J1 judge, with 300 real dev sentences for reference (dev 2000-2299).

| sentences | model bits per token | J1 bits per token |
|---|---|---|
| passed | 2.49 | 2.74 |
| nonsense | 2.89 | 3.79 |
| real (dev) | 4.11 | 3.68 |

J1 puts nonsense 1.05 bits per token above passed sentences; the model puts it only 0.40 above. The model also rates
its own nonsense as **more** probable than real sentences (2.89 vs 4.11). Sampling did not choose the nonsense against
the model's judgement: the model assigns it high probability. **So the cause is representation and readout, not
decoding**, which is why this session went to an architectural change rather than a sampler.

## 2. A second contextual block (QLM-BLK-001; `v6/block2.py`, `v6/blk001.py`)

The first block's state is s = [e(cur) | r | H1 | K4] (192 columns; r includes the PQC previous-sentence read). The
readout is purely **additive** in it. No term lets the context change what the current word predicts, or the current
word change what the read means. The second block reads the whole standardised state and adds its output to the
[e(cur) | r] columns, so the frozen readout decodes it:

- **ATT:** a second attention over the sentence's earlier states, with contextual queries and keys, b_tj =
  softmax((s_t Qa)·(s_j Ka)), and contextual values v_j = s_j Va (27,648 parameters).
- **INT:** explicit second-order interactions of the named quantities, o_t = ((s_t P) ⊙ (s_t R)) O. This is a factorised
  bilinear form with rank m: no activation and no hidden stack (AGENTS.md: "explicit feature interactions and
  conjunctions"). With m = 32 it has 16,384 parameters.

Both are learned by local credit through the frozen readout. Training sentences 0-29,999 (continuous), L-BFGS, early
stopping on dev 0-999. Gradients were checked against finite differences (6e-8 to 4e-5).

| arm | parameters | best dev bits | vs H2xL+R + PQC (4.1289) | best iteration |
|---|---|---|---|---|
| ATT | 27,648 | 4.1229 | −0.006 | 5 (then 4.137; stopped at 15) |
| ATT + INT | 44,032 | 4.1228 | −0.006 | 5 (then 4.137; stopped at 10) |
| **INT, m = 32** | **16,384** | **4.0489** | **−0.080** | 85 |
| INT, m = 128 | 65,536 | 4.0463 | −0.083 | 50 (overfits after) |
| INT stage 2 (stacked on INT m = 32) | 16,384 | 4.0489 | 0.000 | 0 |

Where INT (m = 32) moves the bits (dev 0-999):

| class | base | INT | Δ |
|---|---|---|---|
| function words | 2.276 | 2.186 | −0.090 |
| new content words | 6.546 | 6.472 | −0.074 |
| cross-sentence words | 7.130 | 7.106 | −0.024 |
| in-sentence copies | 6.523 | 6.567 | +0.044 |
| END (sentence completion) | 0.037 | 0.034 | −0.003 |
| positions 0-1 | 4.738 | 4.515 | −0.223 |
| positions 2-4 | 3.854 | 3.794 | −0.060 |
| positions 5-8 | 4.236 | 4.178 | −0.058 |
| positions 9+ | 3.982 | 3.928 | −0.054 |

Findings:

1. **Interactions, not more attention.** 16k interaction parameters give 2.6× PQC's gain and the largest step since H2x.
   This is 4.0489 against the series' 4.41 (FR). The second attention overfits or misfits after five iterations, alone
   and combined with INT (combined it drags INT down). The first block's information is largely there; the additive
   readout could not combine it.
> **Correction (2026-12-08, ARCH-I in `docs/results/archd-2026-12-08.md`).** Finding 2 below is most likely a fitting
> artefact. A stacked INT stage starts at O = 0, where P and R receive no gradient, so a penalty pulls them to zero
> before O grows: the fit sits at the zero saddle and reports "best iteration 0". That is this table's signature, and
> ARCH-I reproduced it at λ = 1. Refitted at λ = 1e-6 on the current base (bnd005-dv3-ro100k: story read and INT), a
> second INT stage on the block's output gives **−0.045 dev bits** (3.7253 → 3.6804); with ARCH-D's second read
> (D4) it gives −0.055. The credit is class B, through the frozen readout only.

2. **One stage is enough at this state.** Stacking a second INT stage gains nothing: its products add no new
   information. Rank 128 is only 0.003 better than rank 32 and overfits. More depth needs new information
   (a new read, or a wider state), not more products of the same quantities.
3. **The attention arm's failure is not diagnosed.** Possible causes are the 24k value map overfitting through a
   near-uniform softmax, or L-BFGS steps too large for the softmax. Next would be a stronger penalty on Va, or
   addressing only with a frozen value (GEN-004's design).

## 3. Generation (fresh prompts, two seeds, blind)

Prompts are prompts.tsv rows 49-78 (never used in generation before; `--prompts dev`, so no suite prompt and no
"Lily" suite story), seeds 401-402. Both arms use the identical configuration (BND-004 best: T 0.6, top-p 0.8, cache
content 0) and differ only by the block. There are 60 stories per arm, read blind by two new readers (A in order,
B reversed) in private directories. Agreement is 86% exact and 92% within one sentence. Readers also counted how many
of generated sentences 1-5 are, on their own, grammatically complete and meaningful.

| | base (H2xL+R + PQC) | + INT block |
|---|---|---|
| horizon (sentences), A / B | 1.93 / 2.10 | **2.53 / 2.47** |
| first-sentence breaks, A / B | 2% / 2% | 10% / 8% |
| well-formed of first 5, A / B | 0.723 / 0.720 | **0.850 / 0.833** |
| first breaks: nonsense (A + B) | 87 | 72 |
| first breaks: character (A + B) | 14 | 28 |
| first breaks: drift (A + B) | 4 | 15 |

Paired by prompt and seed, readers averaged (se clustered by prompt):
- **Well-formed sentences: +0.60 of 5 (se 0.17; 38 better, 13 worse).** This is the sentence-internal improvement.
- **Horizon: +0.48 sentences (se 0.27; 30 better, 18 worse).** It points the right way but is not significant alone.

Automatic measures (`v6/storygen_score.py`):

| measure | base | INT | INT + cache content 0.5 |
|---|---|---|---|
| J1 bits per token (sentence alone) | 3.205 | **2.975** | 3.064 |
| copies an earlier sentence | 0.215 | **0.144** | 0.231 |
| distinct-2 | 0.554 | **0.642** | 0.557 |
| top content-word share | 0.277 | **0.203** | 0.309 |
| name intrusion | 0.103 | 0.177 | 0.155 |
| name recall | 0.231 | 0.178 | 0.185 |
| pronoun agreement | 0.971 | 0.972 | 0.968 |

**The trade-off:** INT makes sentences well-formed and less repetitive, but character breaks double, and names from the
corpus's stock (ben, tom, lily) intrude. Restoring half the story cache's content boost barely helps (0.177 → 0.155)
and brings the loops back. So this is not a missing cache. The likely cause: INT sharpens the *generic* continuation
("lily and ___"), and the generic answer is a stock name. Entity persistence still rests on a one-sentence read.

### Replication: two more seeds, two more readers (`docs/stories/blk-001b/`)

Same prompts, seeds 403-404, the same two arms, and two further blind readers (C in order, D reversed; agreement 84%
exact, 93% within one).

| | base | + INT |
|---|---|---|
| horizon, C / D | 2.28 / 2.55 | **2.92 / 3.03** |
| well-formed of first 5, C / D | 0.767 / 0.767 | **0.840 / 0.840** |

**Pooled over four seeds and four readers (120 paired prompt-seed units; `docs/stories/blk-001b/blind/horizon-pooled.json`):**

| | base | + INT | paired difference |
|---|---|---|---|
| horizon (sentences) | 2.22 | **2.74** | **+0.52 (se 0.21; 58 better, 37 worse)** |
| well-formed of first 5 | 3.72 | **4.20** | **+0.48 (se 0.14; 64 better, 31 worse)** |

Character first breaks over all four readers rise from 39 to 64, the cost noted above.

## 4. Longer history: a read over the last three sentences (negative; `docs/stories/blk-002/`)

The PQC read sees only the previous sentence, so the prompt's names are out of reach after one sentence. Zero-fit test:
the same PREV values and PQC addressing, applied to the tokens of the last three sentences (`storygen.py`
`prev_window`; window 1 reproduces the INT stories exactly, checked). Seeds 401-402, three arms read blind by two new
readers (E in order, F reversed; agreement 84% exact, 93% within one):

| | INT | INT + window 3 | base + window 3 |
|---|---|---|---|
| horizon, E / F | 2.35 / 2.40 | 2.07 / 2.25 | 1.75 / 1.85 |
| well-formed of first 5, E / F | 0.827 / 0.867 | 0.857 / 0.880 | 0.777 / 0.800 |
| first breaks: character (E + F) | 37 | 23 | 12 |
| first breaks: **loop** (E + F) | 6 | **47** | **65** |

Paired: window 3 vs INT, horizon −0.22 (se 0.20). **The window cuts character breaks and buys them back as early
restatements.** "timmy loved to play with his toys" returns as sentence 2 or 3, which the exact-copy measure does not
count. The automatic measures looked excellent for the window: name intrusion 0.177 → 0.083, pronoun agreement 0.999,
exact copies 0.144 → 0.079, J1 2.975 → 2.795. Only the readers found the loops. This repeats COHERENCE-001's
lesson: reuse of story content and loops are one mechanism, and an unfitted read of more history strengthens both. A
history read must be *fitted* (its addressing learns what to continue rather than restate) before it can be judged.


### Fitted: the PQC addressing refitted over the last three sentences (`docs/stories/blk-003/`)

`BND_BASE=H2xL+R BND_WIN=3 v6/bnd002.py PQC`: the same PREV values (frozen) and the same addressing form, with the
addressing fitted over the last three sentences of the story. Training sentences 0-29,999; early stopping on dev
0-999; stopped at the 30-minute deadline (iteration 85). INT stays as fitted on window-1 states.

| read | dev bits | cross-sentence words |
|---|---|---|
| PQC, previous sentence | 4.1289 | 7.13 |
| uniform over the last 3 sentences (unfitted) | 4.1381 | 7.72 |
| **PQC fitted over the last 3 sentences** | **4.0925** | **7.09** |

The fitted history read is the best first block in bits (−0.036 against the 1-sentence PQC). In generation (INT on top,
seeds 401-402, two new readers G in order and H reversed; agreement 80% exact, 93% within one):

| | INT | INT + fitted 3-sentence read |
|---|---|---|
| horizon, G / H | 2.55 / 2.63 | 2.53 / 2.72 |
| well-formed of first 5, G / H | 0.843 / 0.857 | 0.833 / 0.843 |
| first breaks: character (G + H) | 31 | **14** |
| first breaks: loop (G + H) | 7 | **39** |

Paired horizon +0.03 (se 0.24): **neutral**. Fitting the addressing halves character breaks, as the unfitted window
did, and restatement loops replace them almost one for one. Automatic measures again favoured it (name recall
0.18 → 0.32, intrusion 0.18 → 0.13). The loop is not cured by fitting the addressing alone, because predictive loss
rewards re-reading earlier content. Two untested remedies:

1. A **cooperative refit** of INT and the readout at the new read's states. INT was fitted with window-1 states.
2. Making the read **distinguish "mentioned" from "just said"**. The read's value could carry the sentence distance (a
   per-distance value table, the same form as PREV), so the readout can learn that restating the last sentence is
   unlikely while reusing its entities is likely.

The second is the general mechanism a transformer gets from position-aware values. It is the recommended next
experiment.

## Representative unedited generations (seeds 401-402; readers A, B)

INT's two best stories, its median and its worst, each beside the base story for the same prompt and seed (first eight
generated sentences):

#### prompt 10, seed 402: INT first break [('nonsense', 8), ('nonsense', 8)]; base [('nonsense', 5), ('nonsense', 5)]

PROMPT: once upon a time , there was a little girl named lily .

- **int32:** she loved to play outside and explore . one day , she found something in the garden . she was so excited ! she grabbed the rake and ran to her garden . she was so excited to see what it was . she was so happy to have a surprise . she was so proud of her work . she was so happy and thanked her for the kind man .

- **base:** she loved to play outside . one day , she saw a big tree in the garden . she was so excited to see the sky . she took the deep breath and then she heard a loud noise . she was a beautiful thing she saw it and her brother . she was so excited to see it and the sun . she saw a big garden with her . she was very happy and the girl .


#### prompt 3, seed 401: INT first break [('nonsense', 8), ('loop', 6)]; base [('nonsense', 2), ('nonsense', 2)]

PROMPT: once upon a time , there was a little girl named lily .

- **int32:** she loved to play with her toys all day long . one day , she saw a big dog . she wanted to play with the ball . she wanted to play with it . she started to play with her toys . she ran to her room and saw a big dog . the dog was very sad and scared . the dog smiled and said , " why are you ? " the dog thought for a moment .

- **base:** she loved to play with her toys . one day , lily ' s mom asked her to ben . lily said , " mom , i ' m sorry for ben . lily said , " i ' m sorry for ben . they said sorry . they said sorry . they said sorry . they said sorry .


#### prompt 18, seed 402: INT first break [('character', 3), ('drift', 3)]; base [('nonsense', 3), ('loop', 9)]

PROMPT: once upon a time , there was a jolly rabbit named benny .

- **int32:** benny loved to hop in the forest near his house . one day , he found a big red key in the grass . he was so happy to meet the new friend . he ran back to his friend . he was so happy ! he thanked the frog and ran away from his friend , he said goodbye . he said , " i will help you . i will help you . " the man smiled and said , " thank you to me !

- **base:** he loved to hop in the forest . one day , he saw a big rabbit hopping around in the forest . he was so excited to see the rabbit hopped up and down . he hopped closer and saw the rabbit hopping around . he was so excited to hop around the lake . he was so happy and he hopped around the garden . he saw a big pond with his family . he was so happy .


#### prompt 8, seed 401: INT first break [('character', 1), ('drift', 1)]; base [('loop', 2), ('loop', 2)]

PROMPT: once upon a time , there was a big , strong robot made of steel .

- **int32:** he was so happy and thanked the kind man . he thanked the man and continued his journey . he was happy to help his friend . he ran to the dog and came back from his friend . he was happy and grateful . he thanked his mom and dad smiled . he was happy and thanked the man . he thanked his dad for helping him .

- **base:** he wanted to play with the ball . he wanted to play with the ball . he wanted to play with his ball . he started to play with his ball , but max didn ' t have any fun . he said , " i ' m sorry , lily . i ' m sorry , lily . i ' m sorry , lily . lily was sad .


## Costs

- **Fit:** INT (m = 32) took 2,114 s for 85 L-BFGS iterations on 396,605 positions, numpy. The machine was contended
  (load 2-110, with other agents' jobs).
- **Parameters:** 16,384, against 545k for each GEN-003 value table.
- **Generation:** 242 tokens/s with INT against 249 without (−3%), run together on the same machine; peak memory 7.5 GB
  for both. INT is three small matrix products per position.

## Not done, and limits

- **No cooperative fit.** INT was fitted with the readout and PQC frozen, and the story memory was not refitted with it.
  A readout refit (+R) at INT's state, and alternating INT, PQC and readout, are the obvious next fits (about 1 h each at
  this scale).
- **Second attention undiagnosed.** The second attention (ATT) failed and the cause is not known. It is not evidence
  that contextual attention cannot help.
- **No retraining on fixed segmentation.** The segmentation defect is measured, not fixed. A fixed corpus needs every
  stage refitted.
- **Evaluation limits.** Readers are AI agents (six in total, each in a private directory), not humans. Prompts are
  development prompts; many dev prompts are TinyStories' stock "little girl named lily" opening, which is the data, not a
  choice. No story is coherent throughout; the best INT stories hold 7 sentences.
- **Numpy only.** INT runs in the numpy research model and is not in the engine.

## Recommended engine additions (Rust, after the PR #41/#42 consolidation)

1. **A second-stage interaction block in `qlm-block`:** o = ((s P) ⊙ (s R)) O on the standardised full state, added to
   the readout's input. It is a fixed, small, bilinear stage and needs parity tests against `v6/block2.py`
   (forward and gradient). The ReadPlan's compiled states are exactly its input, so credit for P, R and O is one
   product over the plan's states.
2. **The story-level previous-sentence read (PREV + PQC)** as a general story attention head over earlier sentences:
   window, value table and contextual addressing, with the window as data, not a rule.
3. **Segmentation in `ts_prep` / `qlm-cli`'s text path:** split after closing quotes, keep dialogue turns whole, and
   report dropped pieces.

## Next highest-value experiment

**A distance-aware story read over a longer history, fitted cooperatively with the INT block in place** (see the
fitted-window result: fitted addressing alone moves character breaks into loops). Refit PREV and PQC on a window of
the last 2-3 sentences, with INT downstream (the chain rule through INT's bilinear form is closed-form), then refit
INT and the readout. Today's evidence is that INT fixes sentence form (+0.48 well-formed sentences of 5) and the
remaining first breaks are characters (stock names) and, given more history, restatement loops. Both are
cross-sentence decisions that only a *fitted* longer read can learn. Retrain on fixed segmentation next.
