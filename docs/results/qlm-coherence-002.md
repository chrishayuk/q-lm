# QLM-COHERENCE-002: sentence-internal coherence, and a second contextual block (QLM-BLK-001)

Status: EXPLORATORY, 2026-12-06 (a 150-minute session). Development data and development prompts only. Select and
confirm5 were not read, and no checkpoint was written or changed. (COHERENCE-001's "follow-up: decoding diagnostic"
section was provisionally also called COHERENCE-002. This document is the sentence-internal study the 2026-12-06 review
named QLM-COHERENCE-002.)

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
