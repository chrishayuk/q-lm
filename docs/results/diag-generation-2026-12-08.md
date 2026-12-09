# Why generation fails: diagnostics (2026-12-08 night, 90-minute window)

**Scope.** Six short diagnostics. They ask whether QLM's failures come from what it knows, what it retrieves, or what
it expresses.
- **Models:**
  - dv3c, the compliance reference, run through the engine candidate session;
  - cr1-em, through lamdev;
  - the matched story transformer TF-ATT-1, 1 layer, no MLP, trained on the same sentences and vocabulary: evaluation
    only.
- **Data:** fresh dev stories, lines 11000–12999, unused before. Constructed items are built from vocabulary words.
- **No training** except EXP-CONTEXT's convex readout fits. **No engine changes.**
- **Oracle information is evaluation-only.**
- **Judge:** GPT-2 small, evaluation only (`v6/diag_judge.py`): mean NLL in nats/token of a sentence given its context.
  Real sentences score 2.66.
- **Scripts:** `v6/diag_items.py`, `v6/diag_score.py`, `v6/diag_gen.py`, `v6/diag_judge.py`, `v6/diag_gen_report.py`.
  Outputs are in `runs/diag/`.

## EXP-IDENTITY: who has what

**Hypothesis.** Generation loses entities because the model cannot bind an object to the right person in context.

**Items.** "A put the X in the box . B put the Y in the bag . [fillers] Q took the __".
- Every item has a twin that queries the other entity. 40 pairs per variant.
- A model that ignores the query scores 0.5 accuracy, 0 pair accuracy and 0 sensitivity.

**Discriminating measure:** query sensitivity, the mean margin (nats) that follows the queried entity.

| variant | dv3c sens / pair acc | cr1-em sens / pair acc | transformer sens / pair acc |
|---|---|---|---|
| base (adjacent) | +0.08 / 0.07 | **+0.44 / 0.23** | 0.00 / 0.00 |
| 1 filler sentence | +0.03 / 0.03 | **+0.57 / 0.20** | 0.00 / 0.00 |
| 3 filler sentences | −0.03 / 0.00 | **+1.10 / 0.40** | 0.00 / 0.00 |
| 3 entities | −0.06 / 0.03 | **+0.49 / 0.33** | 0.00 / 0.00 |
| 4 entities | −0.02 / 0.07 | **+0.53 / 0.25** | 0.00 / 0.00 |
| paraphrased relation ("had" → "played with") | +0.01 / 0.03 | **+1.14 / 0.30** | 0.00 / 0.00 |
| both facts in one sentence | +0.06 / 0.07 | −0.10 / 0.05 | 0.00 / 0.00 |

**Result.**
- dv3c and the matched 1-layer transformer have **no entity–object binding**: they choose the object by position or
  salience, whoever is asked.
- cr1-em, whose collection read is a supplied set primitive with learned verb types, binds across sentences. Its
  binding survives distance, distractors and paraphrase. It fails within one sentence, which only the block's own
  attention can read.

**Implication.** The language model we generate from, dv3c, does not know who has what. The binding we have lives in a
separate read (cr1-em's) that generation does not use. **Retrieval of bound facts is missing from the generation
path.**

## EXP-SYNTAX: structural competence

Minimal pairs, 40 each, scored as whole sentences without context. Accuracy and mean margin (nats):

| family | dv3c | cr1-em | transformer |
|---|---|---|---|
| completion: P(".") after a complete vs an incomplete clause | **1.00** (+9.0) | 1.00 (+8.1) | 1.00 (+10.3) |
| negation (did not V / V-ed) | 1.00 (+8.6) | 1.00 (+8.2) | 1.00 (+3.9) |
| argument order (A V the N / the N V A) | 1.00 (+8.4) | 1.00 (+9.2) | 0.97 (+2.5) |
| reflexive gender | 1.00 (+2.6) | 1.00 (+1.9) | 1.00 (+1.6) |
| agreement, plural subject | 0.65 (+2.6) | 0.85 (+2.3) | 1.00 (+5.1) |
| agreement, singular subject (the N runs / run) | **0.50 (−0.7)** | 0.40 (−0.5) | 0.00 (−5.0) |

**Result.** Local structure and clause completion are present in all three models. Singular agreement is not, and the
transformer's 0.00 shows a frequency preference of the training data in this frame rather than a QLM-specific gap.

**Implication.** Sentence-level syntax is not the main failure.

## EXP-DRIFT: when coherence breaks

Bits/token (END included) of the TRUE sentence k, given:
- TRUE: the true earlier sentences;
- FREE: true sentences 1–2, then dv3c's own generated sentences;
- ANCHOR: as FREE, but sentence k−1 is true.

59 stories; story-paired CIs.

| k | TRUE | FREE − TRUE | ANCHOR − TRUE |
|---|---|---|---|
| 3 | 3.33 | 0 (no generated context yet) | |
| 4 | 3.43 | **+0.34** [+0.22, +0.46] | 0.00 |
| 5 | 3.47 | **+0.80** [+0.58, +1.05] | +0.19 [+0.10, +0.30] |
| 6 | 3.66 | **+1.11** [+0.83, +1.47] | +0.37 [+0.23, +0.54] |
| 7 | 3.70 | **+1.49** [+1.07, +1.97] | +0.57 [+0.37, +0.78] |

**Result.**
- The cost of the model's own context grows roughly linearly, about +0.35 bits/token per generated sentence.
- One true sentence recovers most of it.
- The residual grows with the number of earlier generated sentences. The generated sentences stay in the story memory
  and keep contaminating later predictions; the model does not recover by itself.

**Caveat.** A perfect model's free story would also diverge from the true one. The matched transformer's gap is the
control still needed.

## EXP-SAMPLE: the model against its sampler

40 stories; 3 samples × 3 sentences per rule; dv3c.

| rule | repeated trigrams | a sentence repeated | distinct-2 | judge |
|---|---|---|---|---|
| greedy | 0.303 | 0.33 | 0.64 | 2.19 |
| T 0.3 | 0.231 | 0.15 | 0.51 | 2.31 |
| T 0.5 | 0.159 | 0.08 | 0.62 | 2.63 |
| top-k 5, T 0.7 | 0.136 | 0.03 | 0.65 | 2.71 |
| top-p 0.9, T 0.7 | 0.139 | 0.05 | 0.68 | 2.78 |
| top-k 20, T 0.7 | 0.106 | 0.03 | 0.73 | 2.97 |
| T 0.7 | 0.084 | 0.03 | 0.75 | 3.16 |
| T 1.0 (the default used in most earlier generations) | 0.025 | 0.01 | 0.89 | **4.51** |

Real sentences score 2.66 on the judge.

**Result.**
- T = 1 is far from the model's best: judge 4.5, against 2.8–3.2 at T 0.7 with modest repetition.
- Below T 0.7 the model falls into **self-reinforcing copy loops**. For example, greedy continues "lily was so excited
  to take pictures of pictures of pictures pictures pictures …", and top-k 20 at T 0.7 gives "she drew pictures
  pictures pictures …". Once a content word repeats, the story memory or copy term makes it more likely again, and
  nothing suppresses it.
- Lower judge NLL at low T partly rewards that blandness.

**Implication.** Part of the generation gap is decoding, and part is a specific mechanism: copy reinforcement with no
inhibition of what was just said. Earlier generation comparisons at T = 1 understated the model.

## EXP-ORACLE: what would fix generation

dv3c generates sentence k (k = 3..5) given the true sentences 1..k−1. An evaluation-only bonus of +3 nats is added to
the logits of oracle words from the true sentence k:
- **B:** entity words, i.e. names and pronouns.
- **C:** context words: content words that also occur earlier, i.e. what a read could retrieve.
- **D:** novel content words.
- **E:** all of them.

180 sentences per arm; story-paired differences against A.

| arm | T | content recall | entity match | judge | judge − A |
|---|---|---|---|---|---|
| A none | 1.0 | 0.098 | 0.34 | 4.63 | |
| E all | 1.0 | 0.301 | 0.72 | 4.20 | −0.43 [−0.64, −0.21] |
| A none | 0.7 | 0.119 | 0.36 | 3.27 | |
| B entities | 0.7 | 0.124 | **0.74** | 3.50 | +0.23 [+0.09, +0.37] |
| C context | 0.7 | 0.175 | 0.37 | 3.41 | +0.14 [+0.03, +0.24] |
| D novel content | 0.7 | **0.295** | 0.39 | 3.32 | +0.05 [−0.06, +0.15] |
| E all | 0.7 | **0.334** | 0.75 | 3.40 | +0.12 [−0.03, +0.29] |

**Result.**
- Supplied information is **expressed**: the right entity jumps from 0.36 to 0.74, and content recall from 0.12 to
  0.33.
- At a sensible temperature it does **not make sentences more fluent**: the judge score stays at 3.3–3.5 against 2.66
  for real sentences. The entity oracle even hurts fluency slightly.
- At T = 1 the oracle's apparent fluency gain is mostly the bonus sharpening a too-flat distribution.
- Example: true "he was scared and felt helpless ."; E gives "he felt scared and scared ."; B gives "he was sad and he
  lost his way he felt sad .".

**Implication.**
- Knowing what to say (entity, context, plan) improves relevance, not construction.
- Even with the content supplied, the sentence realisation is weak: repetition, broken clauses. That realiser is the
  block and its readout. **Expression is a bottleneck independent of retrieval and planning.**

## COPY-ABLATE: where the repetition feedback comes from

**Setup.** dv3c, everything frozen, one story-memory component removed per arm through the engine (`with_story_params`,
or a build without the story read). Script: `v6/copy_ablate.py`.
- **Feedback** is measured teacher-forced on the same text: dv3c's own top-k 20 / T 0.7 generations, 437 loop positions.
- **Generation:** 40 fresh prompts, 3 sentences each, common random numbers.
- **Cost on real text:** bits/token of 120 fresh stories under the story session, story-paired.

| arm | P(the word again \| it was just repeated) | generated repeated trigrams | runs of ≥ 3 | real-text bits − full |
|---|---|---|---|---|
| full | **0.873** | 0.101 | 0.05 | 3.853 bits/token |
| − content cache (`cache_content` 2.72 → 0) | **0.424** | **0.044** | **0.00** | **+0.093** [+0.062, +0.124] |
| − trigger (1.48 → 0) | 0.626 | 0.050 | 0.00 | +0.019 [+0.007, +0.030] |
| − stop cache | 0.884 | 0.075 | 0.03 | |
| − signed | 0.872 | 0.070 | 0.05 | |
| − in-sentence (0.53 → 0) | 0.914 | 0.109 | 0.10 | +0.006 [+0.004, +0.008] |
| − all story memory | 0.320 | 0.025 | 0.00 | +0.168 [+0.133, +0.203] |
| − story read | 0.839 | 0.085 | 0.12 | |

**Result.**
- **The content cache is the source of the positive feedback**; the trigger table is a secondary one. The current
  sentence's own cache and the vector story read are not.
- The same cache is also the single most valuable memory term on real text: removing it costs 0.093 bits/token. The
  useful memory and the loop are one mechanism.
- It counts the model's own generated words exactly like observed ones, with no saturation, so each repeat raises its
  own probability.
- With all story memory removed, the block itself still repeats a just-repeated word with probability 0.32: a smaller,
  block-internal component.

**Implication** (not acted on tonight). The fix belongs in the memory's write rule, not in a decoding guard:
- the cache should distinguish what was **observed** from what the model has **expressed** itself;
- it should saturate per word.

This is the user's "previously expressed information" distinction. A repetition guard at decoding remains a
diagnostic baseline only.

## BIND-GEN: does cr1-em's binding reach generation?

**Setup.** 40 fresh stories, 3-sentence prompts, 3 generated sentences, 2 samples, top-k 20 / T 0.7, each model through
its own story session (`v6/bind_gen.py`). Story-paired CIs, cr1-em − dv3c.

| | names kept from the prompt | continuations adding a new name | pronoun = prompt's gender | repeated trigrams | runs ≥ 3 | judge |
|---|---|---|---|---|---|---|
| dv3c | 0.814 | 0.212 | 0.962 | 0.088 | 0.087 | 3.010 |
| cr1-em | 0.731 | 0.350 | 1.000 | 0.027 | 0.000 | 2.945 |
| cr1-em − dv3c | **−0.066** [−0.127, −0.009] | **+0.138** [+0.050, +0.225] | +0.042 [0.000, +0.125] (12 stories) | **−0.061** [−0.117, −0.018] | | −0.065 [−0.219, +0.091] |

**Result.**
- cr1-em's measured binding (EXP-IDENTITY) does **not** make its free generation more entity-consistent. It keeps fewer
  prompt characters and introduces new names more often.
- Its collection read is gated (λ learned on question-like contexts), so in free narration it rarely acts. Binding that
  is only consulted on demand does not shape what the model chooses to say.
- cr1-em loops much less. Its base lineage (nr7-em / ov-st-mix4em) has a different memory: a candidate explanation
  given COPY-ABLATE, not tested.

**Implication.** Bringing binding into generation is not a matter of switching models. The bound facts must influence
the readout at every step, or be addressed by the cycle during generation, rather than through a question-gated read.

## EXP-DRIFT control: the matched transformer

Same fresh stories and protocol (`v6/tf_drift.py`, evaluation only). Bits are over words only, since the transformer
does not score END, so only each model's own gap is compared.

| k | dv3c FREE − TRUE | transformer FREE − TRUE | dv3c ANCHOR − TRUE | transformer ANCHOR − TRUE |
|---|---|---|---|---|
| 4 | +0.34 | +0.18 [+0.11, +0.26] | 0 | 0 |
| 5 | +0.80 | +0.22 [+0.15, +0.29] | +0.19 | +0.03 |
| 6 | +1.11 | +0.33 [+0.26, +0.40] | +0.37 | +0.13 |
| 7 | **+1.49** | **+0.29** [+0.22, +0.37] | +0.57 | +0.10 |

**Result.**
- The transformer's gap **plateaus near +0.3 bits/token**: roughly the cost of a plausible but different story.
- **dv3c's grows linearly**, to five times that by sentence 7.
- So most of QLM's drift is **self-contamination** by its own generated sentences, not mere divergence. This is
  consistent with COPY-ABLATE: the content cache counts what the model said as if it were observed.

## REALISE-ORACLE: ordered plan against a bag of the same words

**Setup.** dv3c, T 0.7, 60 fresh stories × sentences 3–5. Oracle words = the true sentence's entities and content
words, given as either:
- **BAG:** +3 nats on every one of them throughout;
- **ORDER:** +3 nats on the next unexpressed one only, advancing when it is produced.

| arm | content recall | order agreement | judge | judge − A |
|---|---|---|---|---|
| A none | 0.132 | 0.165 | 3.325 | |
| BAG | 0.327 | 0.361 | 3.469 | +0.144 [−0.027, +0.306] |
| ORDER | 0.280 | 0.333 | **3.193** | −0.131 [−0.283, +0.020] |

**ORDER − BAG** (same words): judge **−0.275** [−0.433, −0.118] over 60 stories.

**Result.**
- With the same information, an ordered plan gives more fluent sentences than an unordered bag. The bag makes them
  slightly worse than no oracle.
- Structure, i.e. which word comes next, helps construction where content alone does not.
- Still 3.19 against 2.66 for real sentences: a word-order plan is not a full semantic plan.

**Confound (user review, 2026-12-09).**
- ORDER also stops reinforcing each word once it is expressed, while BAG keeps reinforcing all of them. So sequence
  information is not yet isolated from completion and repetition suppression.
- The discriminating follow-up arms:
  - a bag with persistent reinforcement, as here;
  - a bag that drops each word once expressed;
  - the ordered plan;
  - a randomly ordered plan.
- Until those run, the result means: an ordered plan with removal-on-expression beats a persistent bag.

**Implication (provisional, given the confound).** The realiser benefits from sequential structure. A plan representation that carries ORDER (what comes
next), not a bag of predicted content, is the right target for any predictive state.

## Related results by qlm-f0 (kept in their own records, linked here)

- **ORACLE-GEN:** rank vs generate, best-of-8 with independent judges. Record:
  `records/qlm-f0/oracle-gen-2026-12-08/RESULT.md` (imported with provenance).
  - QLM's own likelihood recovers about 3/4 of the best-of-8 gain.
  - Its top pick is degenerate 47% of the time.
  - dv3c beats the matched transformer on judged plausibility at the same decoding rule.
- **DRIFT-LOCALISE:** record `records/qlm-f0/drift-localise-2026-12-08/RESULT.md` (imported with provenance).
  - Generated context is worse than none.
  - Turning the story read off removes 70% of the drift at +0.12 true-context loss; the content cache −0.84 bits of
    drift.
  - It complements COPY-ABLATE: the read is not the repetition-loop driver, but it carries generated errors into the
    state.

## EXP-CONTEXT: which reading of the earlier sentences helps (fresh dev 11000–12999)

**Setup.**
- PRED-READ's convex readout fit on dv3c: training 150000–159999, early stopping on dev 0–999, all fits converged
  (`runs/expctx/`).
- Document readings are fixed, with no fitted weights:
  - **docr:** recency-weighted, 0.5 per sentence of distance;
  - **docaddr:** context-addressed, softmax(5·cos) against the last sentence;
  - **docmax:** the single most relevant earlier sentence.
- Held out: 155 fresh stories, 28,622 rows. The base model is at 4.114 bits/token on them, against 3.699 on select.
- The framing was verified identical on select (3.6992 both ways), so this slice is genuinely harder.

| arm | features | fresh all | fresh END | dev 0–999 |
|---|---|---|---|---|
| doccur (doc + current, both targets) | 55 | **−0.0043** | +0.0033 | −0.0180 |
| doc-x | 68 | −0.0041 | +0.0057 | −0.0207 |
| doc | 36 | −0.0040 | +0.0041 | −0.0152 |
| docr-x | 68 | −0.0022 | +0.0042 | −0.0177 |
| docaddr-x | 68 | −0.0009 | +0.0026 | −0.0160 |
| docmax-x | 68 | −0.0006 | +0.0044 | −0.0151 |
| shuf-x | 68 | +0.0030 | +0.0014 | −0.0096 |

Story-paired on the fresh split (155 stories):

| comparison | difference |
|---|---|
| docr-x − doc-x | +0.0019 [+0.0004, +0.0033] |
| docaddr-x − doc-x | +0.0032 [+0.0013, +0.0051] |
| docmax-x − doc-x | +0.0035 [+0.0017, +0.0054] |
| doc-x − shuf-x | −0.0071 [−0.0096, −0.0046] |
| doccur − doc | −0.0003 [−0.0010, +0.0005] |

**Result.**
1. **The gains shrink about eightfold on fresh data:** doc-x is −0.0345 on select and −0.0041 here. Earlier readout
   gains do not generalise at their select-split size.
2. **The uniform mean is the best reading.** Every selective reading (recency, context-addressed, single most
   relevant) is significantly worse than the plain mean. Selective reading of these sentence states does not help.
3. **The conjunctions' advantage vanishes on fresh data:** doc-x −0.0041 against doc −0.0040.
4. **Local plus global (doccur) adds nothing over the document state alone.**
5. **Every readout makes END slightly worse** on fresh data, by +0.001 to +0.006.
6. Against the shuffled control, document information is real but small: −0.0071.

**Implication.**
- The averaged sentence state carries a small amount of genuine story information. Re-weighting it does not unlock
  more.
- The select split, used for several architectural decisions today, overstated readout gains. Tomorrow's doc+X
  experiment must use fresh data.
- A replication on dev 3000–4999 is still to do, to separate "11000–12999 is atypical" from "select overstated".

## EXP-CONTEXT replication on a second fresh slice (dev 3000–4999, 88 stories): the 11000–12999 slice was the outlier

| arm | dev 3000–4999 | dev 11000–12999 | select (earlier) |
|---|---|---|---|
| base (bits/token) | 3.875 | 4.114 | 3.699 |
| doc-x | **−0.0391** | −0.0041 | −0.0345 |
| doc | −0.0307 | −0.0040 | |
| shuf-x | −0.0173 | +0.0030 | |
| doc-x − shuf-x (story-paired) | **−0.0218** [−0.0251, −0.0185], 83/88 stories | −0.0071 | |
| doc-x − doc (the conjunctions) | **−0.0084** [−0.0103, −0.0066], 76/88 stories | −0.0001 | |

**This corrects the earlier caveat.**
- On a second fresh slice, doc-x's gain is as large as on select, and both the document information and the
  conjunctions are clearly real.
- The 11000–12999 slice is harder (base 4.11 bits) and shows almost no gain. "Select overstated the readout gains"
  is withdrawn.
- **What stands:** gains vary strongly by slice, so every readout decision needs two fresh slices.
- The 11000–12999 comparison of selective readings (the uniform mean best) was not rerun here.
