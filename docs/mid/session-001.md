# Mid-training session 001: exact arithmetic from TinyStories-style problems (2026-12-01)

Autonomous session, 20:50Z to 22:30Z. **Status: EXPLORATORY.** Three seeds per cell; ranges in
brackets are seed min–max, not confidence intervals. No pre-training run, checkpoint or path was
touched. Base v1 still verifies (`ckpt.load(verify=True)`, id `a6ebad5b…`) at the end of the
session.

## 0. In one paragraph

Q-LM can learn, from **50 stories (logistic) or 250 (counting)**, to map each sentence of a story
to an exact operation frame. A frame is a choice among add, subtract, multiply, divide or copy,
plus a binding to the sentence's entities and quantities. Executed over exact integer and rational
state, those frames answer 100% of held-out stories with:
- numbers up to 10^30 (training numbers were 1 to 12);
- exact fractional answers;
- chains of 3 to 6 events (training had 1 or 2);
- distracting quantities.

When trained on one-event stories only, it answers 3-to-6-event chains at 100% from 100 stories.
An answer-as-token control gets 2–4% at every size, and 0% on large or fractional answers.

**But the composition and the exactness come from the architecture, not from learning.**
- The executor is sequential and typed by design.
- What is learned is a 17-way per-sentence frame choice. That choice transfers because it does
  not depend on context.

**Unseen phrasings of the same operations are the real failure.**
- Measured over 16 leave-families-out partitions (§2.7), accuracy is about 0.5. It swings from 0.01
  to 0.81 depending on which phrasings are held out. Single held-out sets mislead: three sets gave
  three different rankings (§2.4, §2.6).
- **The frozen base helps here only when it replaces word identities, not when it is added to
  them.**
  - A learner given only base v1's input embeddings plus the slot pattern (`emb`) scores 0.57 at
    n = 1000.
  - Word features score 0.33 (+0.24 [+0.12, +0.37]), and the slot pattern alone 0.06 (+0.51
    [+0.46, +0.57], 16/16 partitions).
  - Word-feature learners get *worse* with more data; `emb` gets better.
  - Adding base embeddings to word features gains only +0.06.
- **More pre-training gives better grounding.** For that learner, held-out phrasing accuracy rises
  monotonically with the sentences behind the base's embeddings: 0.32 (1k), 0.46 (10k), 0.57 (100k).
  Each step is credible; 100k beats 1k in 16/16 partitions. It has not levelled off.
- **The base's contextual (attention) state does not beat its input embeddings** as used here (a
  sentence mean): −0.06 [−0.11, −0.02].
- **The base also lets the learner recognise names it has never seen as entities:** 0% without
  it, 94–100% with it. This rises from 0.17 to 0.71 to 1.00 as the embeddings' pre-training data
  grows from 1k to 10k to 100k sentences.
- **The one consistent failure,** in every arm and on every set, is the verb's effect on a
  quantity:
  - "less" read as more (the base puts **less** next to **more**);
  - "kept"/"owned" read as *lose*;
  - "took … from" / "was given … by" read as *give*.
- 20 to 50 stories that use the new phrasings repair them (94–100%) without hurting the phrasings
  already learned.

## 1. Setup

**Programme and base:**
- Programme: [programme.md](programme.md).
- Base: [bases.md](bases.md). Base v1 = `ckpt/day-100k-BC-pen`. This session reads only its `ein`
  (input embeddings) and vocabulary.
- That `ein` is byte-identical to `fblock-F1-100k`'s (sha `9afecfc3…`): base v1's attention and
  readout are not used here.

**Data:** `mid/mathstories.py`, seed 0, regenerated exactly with
`python3 mid/mathstories.py data-mid/math001`.
- Stories are in data-ts token format.
- Each story's answer is computed twice, independently: by simulating the events and by running
  the program on numbers read back out of the text. A story is kept only if the two agree.
- That check caught a real ambiguity during development: in "four times as many", the word
  "four" is a quantity mention.
- Split hashes were committed before any fitting (`docs/mid/tables/math001-data-manifest.json`,
  commit d63c691).
- `templates2` was written and sealed (c21a778) *before* the per-template diagnosis of
  `templates`.
- Training stories are sampled from `train[:4000]`. `train[4000:]` is dev. No choice was made on a
  held-out split.

| split | differs from train by |
|---|---|
| iid | nothing (fresh stories) |
| templates / templates2 | unseen phrasings of the same operations (two independent sets) |
| lexical | unseen names and objects |
| depth | 3 to 6 events (train 1 to 2) |
| distract | 2 to 3 irrelevant quantities in every story |
| rational | answers are non-integer fractions |
| numbers, num1e3 … num1e30 | operands up to 10^9, …, 10^30 (train 1 to 12) |
| train1 | training pool with exactly one event per story (for composition) |

**Supplied, not learned** (each is a stated prior):
1. the number reader: digit strings and the words zero to ten;
2. the five exact operations over Python `Fraction`;
3. the sequential executor, which applies each sentence's frame to persistent per-entity state.

**Learned:**
1. which tokens are entities;
2. the frame for each sentence: operations, destinations and operand bindings over slots (E1, E2,
   Q1, Q2, constants).

**Arms** (`mid/learn.py`):

| arm | frame learner | unseen words |
|---|---|---|
| oracle | gold frames | n/a |
| nb | counting (naive Bayes over unigrams and bigrams of the abstracted sentence) | dropped; unseen tokens never entities |
| nb+base | nb | mapped to the nearest seen word in base `ein` space; entity if nearer a seen entity |
| lr | logistic regression, same features | dropped |
| lr+base | lr + mean base embedding | entity detection as nb+base |
| tok | answer predicted as a token (class) from the story's words | can only emit seen answers |

**Not run:**
- the transformer arms: CPU was shared with pre-training (13 of 16 cores), and the GPU arms were
  out of scope for the time;
- "frozen base without mid-training" scoring the answer with its readout. Only its ceiling was
  measured (§2.8).

## 2. Results

Exact-answer accuracy, mean of 3 seeds, 500 held-out stories per split. Full tables are in
`docs/mid/tables/session001/`.

### 2.1 MID-MATH-001: operation grounding, learning curve

| n training stories | 10 | 25 | 50 | 100 | 250 | 1000 |
|---|---|---|---|---|---|---|
| lr, iid | 0.45 | 0.90 | **1.00** | 1.00 | 1.00 | 1.00 |
| lr+base, iid | 0.56 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 |
| nb, iid | 0.37 | 0.70 | 0.91 | 0.95 | **1.00** | 1.00 |
| tok (answer as token), iid | 0.02 | 0.03 | 0.03 | 0.02 | 0.03 | 0.03 |
| oracle | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- Trace correctness (every sentence's frame right, so every intermediate state exact) equals
  answer accuracy within 0.01 on iid.
- On `templates`, 2.5% of stories get the right answer from a wrong trace. Scoring answers alone
  would overstate accuracy.

**Cost.** Fitting takes 0.01 s (nb, n = 100) to 0.3 s (lr+base, n = 1000) of CPU. Solving takes
0.4 to 1.4 ms per story. The model is a 17-frame table or classifier over about 10² features.

### 2.2 MID-MATH-002: numbers

From n = 50 (lr) or 250 (nb) on, **every number split is 1.000**: up to 10^9, 10^12 and 10^30, and
exact fractions like `31/2`. The answer-token control is 0.000 on all of them.

- This is by construction. Numbers enter as typed values, so magnitude cannot matter once frames
  are right. Accuracy equals iid accuracy at every n.
- What is shown is that nothing in frame selection depends on the numbers.
- No parsing failures occurred. The reader is supplied and was not stressed: "twenty", "a dozen",
  "1,000" and negative numbers are untested.

### 2.3 MID-MATH-003: composition and depth

**Train on one-event stories only (`train1`), test on 3-to-6-event chains:**

| n | 10 | 25 | 50 | 100 | 250 |
|---|---|---|---|---|---|
| lr | 0.19 | 0.81 | 0.98 | **1.00** | 1.00 |
| nb | 0.12 | 0.58 | 0.59 | 0.86 | **1.00** |

**Add and subtract learned separately, composed untrained.** The training stories each contain one
add *or* one subtract event; the test chains mix both. That gives 98% at n = 25 (lr+base) and
100% at n = 100. The test has only 72 such chains, so this is a small result.

**What this does and does not show.**
- The composition is the executor's: state persists between sentences by design.
- The finding is that frames learned in isolation are context-free enough to be chained. No frame
  learned from short stories broke in long ones.
- It is *not* evidence that composition itself was learned. A learner that had to discover
  sequencing would be the real test (§4).

### 2.4 MID-MATH-004: does the frozen TinyStories base support grounding?

**(a) Unseen names and objects (`lexical`).**
- Without the base: **0.000** at every n. Every failure is entity detection; the operations are
  98–100% right.
- With base v1: 0.94 (nb) and **1.00 (lr)** from n = 50.

**(b) Unseen phrasings.**

| | templates n=100 | templates n=1000 | templates2 n=100 | templates2 n=1000 |
|---|---|---|---|---|
| nb | 0.23 | 0.15 | 0.19 | 0.15 |
| nb+base | 0.19 | 0.09 | 0.16 | 0.11 |
| lr | 0.17 | 0.11 | 0.57 | 0.53 |
| lr+base | 0.22 | 0.21 | 0.58 | 0.57 |

- On these two sets the base adds nothing to phrasing generalisation, and for counting it
  subtracts. On a third set (`templates3`, §2.6) it adds +0.13 to +0.17 for lr.
- Counting declines as data grows: the trained cues become more confident and override the
  unfamiliar words.
- About 80% of `templates` stories fail at operation selection, not binding. Each held-out
  phrasing is either always right or always wrong (`mid/diag_templates.py`):

| phrasing (held out) | read as |
|---|---|
| "E2 had Q less O than E1" | *add* (the base puts **less** nearest **more**, cos 0.58) |
| "E1 owned Q O" | *subtract* (**owned** nearest **lost**) |
| "E1 took Q O from E2" | transfer with giver and receiver swapped |
| "E1 had Q boxes , and each box had Q O" | copy, not multiply |
| "put … into Q boxes with the same number in each" | multiply, not divide |
| "E1 had Q friends at the park" (a distractor) | initialise the story's count |
| "dropped", "broke", "got", "kept", "a friend gave" | **right** (100%) |

**The frame-inventory ceiling is not the cause.**
- Only 3.7% of `templates` sentences (all "took … from") need a frame absent from training. That
  caps story accuracy at 0.86 (`templates2`: 0.94, "got … from").
- Observed accuracy is far below both.

**(c) Does a better base give better grounding?** Swept over the embeddings of the F1 checkpoints
pre-trained on 1k, 10k and 100k sentences (lr+base, n = 100):

| base embeddings | lexical | templates | templates2 |
|---|---|---|---|
| 1k | 0.17 | 0.21 | 0.32 |
| 10k | 0.71 | 0.41 | 0.50 |
| 100k (= base v1) | **1.00** | 0.22 | 0.58 |
| no base (lr) | 0.00 | 0.17 | 0.57 |

- **For entity grounding, yes: monotone and large.**
- For phrasing, as measured here, no: weaker bases *hurt* (0.32 and 0.50 against 0.57 with no
  base), and the 100k base only stops hurting.
- **Superseded by §2.7.** These are single held-out sets and a learner that also sees word
  identities. Measured over 16 family partitions with a learner that reads the base *instead of*
  word identities, phrasing grounding does rise monotonically with pre-training data (0.32 / 0.46 /
  0.57). The conclusion above, that pre-training helps entities but not operations, does not
  stand.

### 2.5 Phrasing repair, and retention

Stories from `templates` were added to the training set (k of them), then the learners were scored
on the rest of `templates`, on `templates2` (still unseen) and on `iid`:

| | k=0 | 5 | 20 | 50 |
|---|---|---|---|---|
| templates_rest, lr+base, n=1000 | 0.22 | 0.73 | **0.99** | 1.00 |
| templates2, lr+base, n=1000 | 0.56 | 0.71 | 0.72 | 0.73 |
| templates2, lr, n=1000 | 0.50 | 0.60 | 0.63 | 0.63 |
| templates2, nb+base, n=100 | 0.20 | 0.43 | 0.58 | 0.69 |
| templates2, nb, n=100 | 0.26 | 0.40 | 0.40 | 0.42 |
| iid, lr / lr+base, any n | 1.00 | 1.00 | 1.00 | 1.00 |

- 20 stories that use new phrasings repair them.
- Trained phrasings are retained: lr stays at 100%; nb at n = 100 moves within 0.93–0.97, its
  seed range.
- **Lead (exploratory):** once the training phrasings are more varied, the base starts to help a
  third, unseen set (+0.10 for lr+base over lr; +0.27 for nb+base over nb). Base value may grow
  with phrasing diversity.

### 2.6 Contextual base states (added 21:10Z, after the first report draft)

These arms were added after the first draft. They were scored on the same sealed splits with no
tuning: one configuration, logistic C = 10 as everywhere else.
- Base v1 runs through the engine (`qlm.BlockModel`, main bab53ad), one sentence at a time.
- Its 128-wide state at each token is the input embedding plus the attention read. The arm takes
  the mean over the sentence.
- `ctx`: state + E/Q slot pattern, no word identities.
- `read`: the attention-read half only.
- `emb`, the control: mean *input* embedding + slot pattern; no words, no context.
- `lr+ctx`: word features + state.

| arm | templates n=100 | templates n=1000 | templates2 n=100 | templates2 n=1000 | iid n=50 |
|---|---|---|---|---|---|
| lr (word features) | 0.17 | 0.11 | 0.57 [0.55,0.60] | 0.53 [0.48,0.60] | 1.00 |
| lr+ctx | 0.16 | 0.11 | 0.59 | 0.52 | 1.00 |
| emb (input embedding, no words) | **0.44** [0.43,0.46] | **0.43** | 0.48 [0.47,0.49] | 0.53 [0.53,0.53] | 0.85 |
| ctx (contextual state, no words) | 0.41 [0.37,0.44] | 0.33 | 0.64 [0.55,0.72] | 0.68 [0.65,0.72] | 0.95 |
| read (attention read only) | 0.42 [0.41,0.44] | 0.34 | **0.70** [0.64,0.78] | **0.73** [0.70,0.75] | 0.89 |

- **Word identities hurt transfer.** When they are present (lr, lr+ctx), the learner keys on the
  training verbs and ignores everything else. Adding the state to them changes nothing.
- **Without word identities, the two phrasing sets disagree on what context adds.**
  - On `templates`, context adds nothing over input embeddings.
  - On `templates2`, the attention read beats input embeddings by +0.22 (n = 100) and +0.20
    (n = 1000), with seed ranges that do not overlap.
  - So the contextual states carry *some* operation-relevant structure that the embeddings do not,
    but not on every phrasing set. With two sets and three seeds this is a lead, not a finding.
- **The cost is in-distribution sample efficiency.** Without word identities, 100% needs about 250
  stories instead of 50.
- **What context fixes and what it does not** (`ctx`, n = 1000, `templates`):
  - Fixed: groups ("each box had"), division into boxes, the "friends at the park" distractor, and
    "times the O that E2 had". All are 100%.
  - Still wrong: "less" (read as add), "took … from" (roles swapped; also outside the frame
    inventory), and the state verbs "kept" (0/211) and "owned" (87/207). Both state verbs are read
    as *subtract*.
  - Every remaining failure is the verb's effect on the quantity: its sign, or whether it changes
    the quantity at all.

**A third phrasing set reverses the ranking.** `templates3` was written at 21:18Z, *after* the
diagnoses above, so it may be biased by them. It varies every kind in both construction and verb,
and was sealed (6995355) before scoring. Exact-answer accuracy:

| arm | n=100 | n=250 | n=1000 |
|---|---|---|---|
| nb | 0.61 | 0.65 | 0.64 |
| nb+base | 0.50 | 0.32 | 0.29 |
| lr | 0.63 | 0.68 | 0.68 [0.68,0.68] |
| **lr+base** | **0.81** | **0.84** | **0.81** [0.75,0.84] |
| lr+ctx | 0.44 | 0.40 | 0.40 |
| emb | 0.22 | 0.19 | 0.16 |
| ctx | 0.13 | 0.08 | 0.08 |
| read | 0.13 | 0.08 | 0.08 |

- The contextual arms fail on added material. "at first , E1 had Q O" becomes *multiply* (0/232).
  "in E1 's room there were Q O" becomes nothing (0/238). "as he had before" binds a second entity
  that is not there (0/217), so execution fails.
- The sentence-mean state with a bare slot pattern is brittle to anything that shifts the mean.
- Word-feature arms handle these because `templates3` reuses the training verbs (found, lost, ate,
  gave).
- All arms still fail the passive "E1 was given Q O by E2" (its frame is outside the inventory) and
  the distractor "had Q hats in his room".
- Base v1's vocabulary has no "'s" token. It is fed as "3" in every split, training phrasings
  included.

**Reading across the three sets.**
- The ordering of arms on unseen phrasings depends on which phrasings were held out. With three
  sets, nothing about representations is established, except that word identities dominate
  whenever they are present.
- **The evaluation must change before the representation question can be asked.** It needs many
  phrasing families (tens), scored leave-families-out, with a family-level bootstrap (§4).

### 2.7 Leave-families-out (21:25Z): the phrasing question with a distribution, not three sets

`mid/families.py` pools every phrasing family of every kind: 4 to 9 per event kind and 4 per
question kind, from the train phrasings, `templates`, `templates2` and `templates3`.
- In each of 16 random partitions, each kind's families are split in half. Training stories (1,000
  generated, the first n used) use one half; 400 test stories use the other.
- Arms are paired within a partition.
- **Caveats.** Partitions share families, so they are not independent and the partition-bootstrap
  intervals below are optimistic. All the families were seen by the analyst before this design.

| arm | held-out families, n=100 | n=1000 | trained families, n=1000 |
|---|---|---|---|
| nb | 0.44 [0.21,0.60] | 0.43 [0.08,0.65] | 1.00 |
| nb+base | 0.39 | 0.38 | 1.00 |
| lr | 0.48 [0.29,0.65] | 0.33 [0.01,0.64] | 1.00 |
| lr+base | 0.48 | 0.39 | 1.00 |
| **emb** (input embedding + slot pattern, no words) | **0.50** [0.35,0.77] | **0.57** [0.43,0.78] | 1.00 |
| ctx (contextual state + slot pattern) | 0.48 | 0.51 [0.15,0.78] | 1.00 |
| read (attention read + slot pattern) | 0.48 | 0.51 | 1.00 |

Mean over partitions [min, max]. Paired differences at n = 1000 (partition bootstrap 95%,
`tables/session001/families-summary.txt`):

| comparison | difference |
|---|---|
| emb − lr: drop word identities | **+0.24** [+0.12, +0.37], 13/16 partitions |
| emb − slots: what the base embeddings carry (slots = slot pattern only, no words, no base; 0.06 held out, 0.09 trained) | **+0.51** [+0.46, +0.57], 16/16 |
| lr+base − lr: add base embeddings to word features | +0.06 [+0.00, +0.13] |
| nb+base − nb | −0.05 [−0.10, +0.00] |
| read − emb: contextual read against input embedding | **−0.06** [−0.11, −0.02] |
| ctx − emb | −0.06 [−0.11, −0.02] |

At n = 100, every difference includes 0.

**What this settles, as far as this design can:**
1. **Phrasing generalisation is about 0.5 and varies enormously with which phrasings are held
   out** (0.01 to 0.81). Single held-out sets (§2.4, §2.6) were samples from that spread.
2. **Word identities are the main obstacle, and the base's embeddings are what replaces them.**
   - Learners that see word identities get worse with more data (lr 0.48 → 0.33).
   - Learners that see only the frozen base's input embeddings get better (emb 0.50 → 0.57).
   - The slot pattern alone gives 0.06, so the embeddings carry the operation information. This
     is the one sizeable, consistent effect.
   - `slots` was added at 21:33Z as the control for `emb`, on the same deterministic partitions.
     `emb` reproduced exactly.
3. **The frozen base's contextual state does not beat its input embeddings** as used here (a
   sentence mean). It is slightly worse at n = 1000. §2.6's `templates2` lead was a property of
   that set.
4. Trained phrasings are 100% at n = 1000 for every arm, so nothing here trades in-distribution
   accuracy, beyond the 50-against-250 sample cost of dropping word identities.

**Pooling check (21:37Z).**

The engine state at position t is [`ein`(token t−1) | attention read over tokens before t−1]
(`v6/fblock.py` `states_batch`). `ctx` and `read` average these over the sentence's positions; the
END position is dropped.

Two pooled arms, mean ⊕ max over the sentence, each with the slot pattern:
- `readmax`: the read half;
- `embmax`: the embedding half, the matched control.

| arm (held-out families) | n = 100 | n = 1000 |
|---|---|---|
| emb | 0.50 | 0.57 |
| embmax | 0.47 | 0.44 |
| read | 0.48 | 0.51 |
| readmax | 0.43 | 0.43 |

- readmax − embmax: −0.04 [−0.09, +0.00] at n = 100 and −0.01 [−0.07, +0.04] at n = 1000.
- Max pooling hurts both halves.
- Under either pooling there is **no evidence that base v1's attention read carries
  operation information beyond its input embeddings.**
- Per-token states at the verb remain untested.

**Does more pre-training give better grounding? (21:34Z, the same 16 partitions)**

`emb` and `lr+base` were re-run with the input embeddings of the F1 checkpoints pre-trained on 1k
and 10k sentences (`tables/session001/families-basequality.txt`). Held-out families:

| base embeddings (pre-training sentences) | 1k | 10k | 100k (= base v1) |
|---|---|---|---|
| emb, n = 100 | 0.34 | 0.42 | 0.50 |
| emb, n = 1000 | 0.32 | 0.46 | **0.57** |
| lr+base, n = 1000 | 0.30 | 0.35 | 0.39 |
| slots (no base features; entity detection only), n = 1000 | 0.05 | 0.05 | 0.06 |

Paired, for emb at n = 1000:
- 10k − 1k: +0.15 [+0.08, +0.22];
- 100k − 10k: **+0.11** [+0.06, +0.16];
- 100k − 1k: +0.25 [+0.18, +0.32], 16/16 partitions.

**For a learner that reads the base instead of word identities, grounding unseen phrasings of
operations improves monotonically with the base's pre-training data,** and has not levelled off at
100k.

What was varied is precise: the amount of data behind the SVD input embeddings. It is not a better
language model at the same data, nor the attention or readout. Pre-training's own select bits for
these checkpoints are not compared here.

### 2.8 Controls

**Answer-as-token** (the "learn the answer by prediction" control at this scale): 2–4% on
integer splits, 0% on fractions and on numbers above 10³, flat in n.

**Frozen base v1, no mid-training.** Its vocabulary contains the answer as a single token for:
- 45% of iid stories;
- 23% of depth stories;
- 0% of rational stories;
- ≤ 1% of stories with numbers above 10³.

That is a ceiling on what it could emit (`session001-base-answer-coverage.txt`), not a measured
accuracy.

**Retention of pre-trained capability.** The base is frozen and verified unchanged, so retention is
by construction.

## 3. What was learned

1. **Separating meaning from computation works where it is easy to see.** Once frames are right,
   magnitude, exactness and depth come free (§2.2, §2.3). The interesting results are therefore
   about *frame selection*, not arithmetic.
2. **Sample efficiency:** 50 stories for a 17-frame vocabulary with fixed phrasings. That is a
   claim about this closed task, not about mathematics in general.
3. **Pre-training helps mid-training, if mid-training reads the base rather than word identities.**
   - With base v1's input embeddings in place of words, held-out phrasings go from 0.33 to 0.57
     (§2.7).
   - That rises monotonically with the base's pre-training data, 1k → 10k → 100k (0.32 → 0.46 →
     0.57), with no plateau yet.
   - Entity grounding shows the same pattern (0.17 → 0.71 → 1.00).
   - This is the first evidence for the programme's question, and it says better pre-training
     *does* transfer to mid-training here. It concerns embeddings only.
4. **The remaining bottleneck is the lexical semantics of change.**
   - Which way a verb moves a quantity (less/more, owned/lost, took/gave), and whether it changes it
     at all (kept, owned), fails in every arm.
   - Distributional embeddings from 100k TinyStories sentences put antonyms together.
   - The base's contextual states, as a sentence mean, do not beat its input embeddings (§2.7).
5. **Methodology:** single held-out phrasing sets gave three contradictory rankings. Only the
   family-partition design (§2.7) gave stable conclusions.
6. **No architectural superiority is claimed.** The matched comparisons here are learner against
   learner over the same primitives. There is no transformer arm.

## 4. Next direction

1. **Evaluation: started (§2.7). Make it independent of the analyst.**
   - Generate phrasing families with a process the analyst does not write (e.g. a paraphrase
     source sealed before use).
   - Use more families per kind, and partitions with disjoint test families, for honest intervals.
   - Pool per-token states at the verb, not the sentence mean, before concluding that context adds
     nothing.
2. **Learn the direction of change from the base's predictions, not its embeddings.** For example,
   use what the LM expects to happen to a count after a verb ("she ___ 3 of her apples, so she had
   fewer"). This needs a probing set written in story language.
3. **Make composition a learned thing.**
   - Remove the sequential executor's assumption that sentences apply in order.
   - Include sentences that refer back ("the apples she had found"), so state must be addressed,
     not just updated. This is MID-MATH-005 / MID-BIND.
4. **Object typing.** The "friends at the park" failure is a binding failure: the quantity belongs
   to a different object. Track a typed object per quantity.
5. **Transformer with the same primitives** (arm 4 of the original plan). It should run on the GPU
   when pre-training is not using it.
6. **MID-MATH-006** (graph + arithmetic): not started. Gate it on items 1 and 3.

## 5. Reproduce

```sh
python3 mid/mathstories.py data-mid/math001                      # all splits (hashes in tables/math001-data-manifest.json)
python3 mid/run001.py data-mid/math001 OUT.json --seeds 3 --eval-n 500          # §2.1, 2.2, 2.4
python3 mid/run001.py data-mid/math001 OUT.json --train train1 --seeds 3 --eval-n 500 \
    --sizes 10,25,50,100,250 --arms oracle,nb,nb+base,lr,lr+base --splits iid,depth,distract   # §2.3
python3 mid/run001.py ... --train train1 --filter addsub ...                     # §2.3, add/sub
python3 mid/run001.py ... --base ckpt/fblock-F1-1k ...                           # §2.4(c)
python3 mid/adapt.py data-mid/math001 OUT.json                                   # §2.5
python3 mid/diag_templates.py data-mid/math001 templates lr+base 1000             # §2.4(b)
python3 mid/frame_ceiling.py data-mid/math001                                     # ceiling
python3 mid/run001.py ... --arms lr,lr+ctx,ctx,read,emb ...                      # §2.6 (needs the qlm engine at bab53ad)
python3 mid/families.py OUT.json --partitions 16 --sizes 100,1000 --test-n 400   # §2.7
python3 mid/fam_summary.py OUT.json                                              # §2.7 tables
python3 mid/families.py OUT2.json --partitions 16 --sizes 100,1000 --test-n 400 --arms slots,emb   # §2.7 control
python3 mid/families.py OUT3.json --base ckpt/fblock-F1-1k --partitions 16 --sizes 100,1000 --test-n 400 --arms emb,lr+base,slots  # §2.7 base quality (also F1-10k)
python3 mid/summarise.py OUT.json acc                                            # tables
```

The exact commands, with their time bounds, are `docs/mid/tables/session001/go*.sh`. Everything
ran single-threaded at nice 10 on CPU. The whole session's compute was a few CPU-minutes.
