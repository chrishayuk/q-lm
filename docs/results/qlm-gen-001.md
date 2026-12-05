# QLM-GEN-001: generation first (exploratory, 2026-12-05)

**Status:** EXPLORATORY. Development data only: the suite prompts below and dev stories 0–59. confirm5 was not read.
No checkpoint was published. FR (5082d7da…) and FR-story (0d3e1592…) keep their identities. Every arm loads the checkpoint
and asserts its id.

**Question.** Using the engine's native story execution, what makes FR-story's generated stories better? Better here
means more grammatical, less repetitive, more persistent in its characters and objects, and more coherent. The aim is
a recommendation for the attention video's checkpoint.

**Engine:** qlm main b038707, plus `BlockModel.with_story_params` (qlm PR #34, branch `engine/story-params`).
**Harness:** `v6/storygen.py` (generation) and `v6/storygen_score.py` (measurement). **Stories:**
`docs/stories/qlm-gen-001/` (screening), `.../fresh/` (fresh evaluation) and `.../opening/` (video candidates). Each arm has a
`.meta.json` with its policy, story coefficients, engine module, research revision, tokens per second and peak RSS.

## Protocol

- **Prompts.** These are proposed development examples, not confirmation prompts.
  - The 7-prompt suite, each with the failure it probes: basic narrative; entity and attribute binding ("Tom had a red ball and Lucy had a blue ball."); object persistence; goal persistence; narrative progression; unusual combinations; an unfinished sentence ("The little dog wanted to").
  - Dev story first sentences from `data/ts/story001/prompts.tsv`: rows 0–24 for screening, rows 25–59 for the fresh evaluation.
  - A human reference: each dev story's own following sentences, under the same length rule.
- **Story.**
  - The prompt is followed by whole sentences until the story has at least 120 words (at most 220 words or 24 sentences).
  - A sentence reaching 40 tokens is closed. The rule is the same for every arm and has no content.
  - Seeds 1–4 for screening, 101–104 for the fresh evaluation.
- **Measures.** Automatic, evaluation only.
  - **Judges:** J1, the sentence judge, scores grammar. The story-trained judge gives bits in a window of 4 previous sentences, and the coherence gain is (alone − in story).
  - **Repetition:** immediate word repeats, repeated bigrams within a sentence, sentence copies, distinct-2, and the most frequent content word's share.
  - **Degeneration:** short sentences (≤ 4 tokens), cap hits, restarts ("once upon a time" mid-story), mojibake, `<unk>`.
  - **Entities** (measurement lexicons, never used by a model): name recall, name intrusion, pronoun agreement.
  - **Loss and throughput:** predictive loss on dev, tokens per second, peak RSS.
- **Separation of changes.** Arms change one kind of thing at a time:
  1. sampling (T, top-p, top-k, min-p), with the model's distribution unchanged;
  2. the fitted story coefficients (engine-native, `with_story_params`);
  3. three screening corrections applied in the harness and labelled as such:
     - a **saturating cache** b·log1p(min(n, c)), applied after the engine's corrections, so it is approximate;
     - a **content-only in-sentence penalty**;
     - a **sentence-opening prior**: log P(t opens a later sentence) − log P(t opens any sentence), estimated from the training stories.
- **Budget.** The 4-hour wall-time budget was not used up. Generation runs at about 700–1,100 tokens/s from Python, so each arm took about 30 s and scoring about 1 min. In total 36 arms were generated and scored, 8 of them in the fresh evaluation.

## Failure analysis before any change

From the existing outputs (`docs/stories/gen-bind`, `story-night`, `transform-001`; a survey of all generation write-ups)
and the baseline arms here, ranked by frequency:

1. **Ungrammatical, stitched clauses.** At T = 1, J1 is 6.1–6.2 bits against 3.9 for humans.
2. **No narrative progression.** The coherence gain is 0.29–0.45 against 0.90.
3. **Character drift.**
   - Name recall is 0.03 (FR) and 0.10 (FR-story) against 0.48.
   - Name intrusion is 0.22 against 0.11.
   - Pronoun agreement is about 0.5 against 0.93.
4. **Story restarts.** About 4% of sentences start with "once upon a time".
5. **Cache loops in FR-story.** They are mild at T = 1 and severe at lower temperature (below).
6. **Short fragments, mojibake (a data artefact) and dialogue-tag fragments** ("mia says .").
7. **Earlier results:**
   - predictive gains under about 0.1 bit have not shown up in generation;
   - entity slots and pointer/selection mechanisms traded recall for repetition;
   - the in-sentence term was the only clean win among the memory mechanisms.

## Results

### 1. Sampling alone (screening; `frs-*`)

Lowering T or tightening top-p sharpens every judge: J1 6.41 → 5.40–5.77, and the story judge 5.95 → 4.4–5.1. Name
recall rises from 0.27 to 0.37.

The catch is that FR-story's cache then drives degenerate loops. Immediate repeats rise from 5.7 to 14–25 per 100 words
(human 0), distinct-2 falls from 0.83 to 0.40–0.61, and one content word takes 40–60% of the content tokens ("the box
box box"). **Sampling cannot be calibrated independently of the story corrections.** FR alone at T 0.8 / top-p 0.9
reaches J1 3.89 with no loops, but it recalls almost no names (0.02).

### 2. Story-coefficient calibration (engine-native; `s08-*`, all at T 0.8 / top-p 0.9)

- **Halving the cache:**
  - immediate repeats 19 → 0.2 per 100 words;
  - J1 5.66 → 3.95;
  - distinct-2 0.51 → 0.82.
  - But name recall falls from 0.38 to 0.12: the cache carries both the characters and the loops.
- **Raising the in-sentence term (×5–6) at full cache:**
  - keeps recall (0.36);
  - removes in-sentence loops;
  - leaves cross-sentence repetition ("sorry … sorry") and over-focus (top-word share 0.33).
- **Trigger ×0.5:** recall falls. **Signed ×0:** no change in generation.

### 3. Screening corrections (harness)

- **Saturating cache (c = 1):** removes repetition but loses recall, like halving the cache. Persistence in these mechanisms comes from the cache's growth.
- **Sentence-opening prior:**
  - the learned deltas are about 0 for every opening except "once" (−4.37 for later sentences);
  - restarts fall from 4–6% to **0** in every arm;
  - name intrusion falls;
  - the coherence gain rises (s08-in6: 0.91 → 1.10).
  - This is the only correction with no visible downside, apart from J1 rising slightly, because the removed restarts were fluent clichés.
- **Content-only in-sentence penalty:** about equal to raising the engine's term. It did not fix the short sentences. Most of those are dialogue tags such as "mia says .", which come from the data's sentence splitting, not from the penalty.

### 4. Fresh development evaluation (dev stories 25–59 + suite, seeds 101–104, 168 stories per arm)

| measure | human | fr-T1 | frs-T1 | fr-s08-open1 | s08-c0.75-in5-open1 | s08-in6-open1-cap3 | s07-ic2.7-open1-cap3 | s08-ic2.7-open1-cap3 |
|---|---|---|---|---|---|---|---|---|
| J1 bits per token | 3.943 | 6.182 | 6.101 | 4.009 | 4.317 | 4.346 | 3.947 | 4.270 |
| story judge bits per token | 4.490 | 6.167 | 5.934 | 4.026 | 4.094 | 4.084 | 3.615 | 4.016 |
| coherence gain (alone − in story) | 0.904 | 0.288 | 0.445 | 0.560 | 0.869 | 0.914 | 0.992 | 0.898 |
| name recall | 0.480 | 0.031 | 0.103 | 0.025 | 0.104 | 0.119 | 0.138 | 0.102 |
| name intrusion | 0.106 | 0.223 | 0.216 | 0.111 | 0.104 | 0.099 | 0.110 | 0.130 |
| pronoun agreement | 0.930 | 0.512 | 0.552 | 0.498 | 0.598 | 0.587 | 0.582 | 0.545 |
| immediate repeats per 100 words | 0.000 | 0.095 | 1.387 | 0.048 | 0.463 | 0.069 | 0.255 | 0.159 |
| repeated bigram in sentence | 0.029 | 0.035 | 0.056 | 0.077 | 0.029 | 0.012 | 0.075 | 0.062 |
| copies an earlier sentence | 0.000 | 0.000 | 0.002 | 0.000 | 0.030 | 0.031 | 0.064 | 0.030 |
| distinct-2 | 0.876 | 0.954 | 0.886 | 0.876 | 0.777 | 0.731 | 0.609 | 0.718 |
| top content word share | 0.142 | 0.037 | 0.136 | 0.064 | 0.182 | 0.201 | 0.247 | 0.201 |
| short sentences | 0.003 | 0.066 | 0.091 | 0.032 | 0.079 | 0.079 | 0.091 | 0.089 |
| restarts | 0.000 | 0.043 | 0.041 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mojibake per 100 words | 0.000 | 0.561 | 0.499 | 0.179 | 0.225 | 0.246 | 0.015 | 0.101 |
| words | 112.4 | 127.1 | 126.0 | 125.4 | 123.4 | 123.7 | 123.2 | 123.5 |

**Reading this table**
- **What the judges say:** the calibrated arms are close to human on J1 and coherence gain.
- **What the stories show:** they are not close. Both judges reward sharp, generic and self-repetitive text.
  - s07-ic2.7 scores best on both (J1 3.95, coherence 0.99).
  - Yet its stories loop: "they learned that being careful not listen to be kind …".
  - **Judge numbers near human are not evidence of human-like stories.** They must be read beside distinct-2, sentence copies and the top-word share, and beside the stories themselves.
- **Character persistence is the gap that remains.** Name recall is 0.10–0.14 against 0.48, and pronoun agreement about 0.6 against 0.93, in every arm.

**Predictive loss** (dev 0–999 lines, 14,199 tokens; `docs/tables/explore/qlm-gen-001-dev-bits.json`):

| coefficients | bits per token |
|---|---|
| fitted | 4.0551 |
| in-sentence ×6 | 4.1312 |
| cache ×0.75 / 0.5, in-sentence ×5 | 4.1426 |
| cache ×0.5 | 4.1274 |
| no memory | 4.4568 |

The generation-calibrated coefficients keep about 80% of story memory's predictive gain. Sampling changes do not
alter the model's loss. The harness corrections were not scored for loss.

**Resources** (native, one thread, M3 Max; `docs/tables/explore/bench-story-native.json`; merged engine b038707):

| | FR | FR-story |
|---|---|---|
| checkpoint size | 52 MB | 95 MB |
| load time | 0.13 s | 0.24 s |
| peak RSS | 0.13 GB | 0.21 GB |
| session scoring | 1,228 tok/s | 1,114 tok/s |
| generation | 1,197 tok/s | 1,095 tok/s |
| parallel scoring (16 cores) | 53k tok/s | 45k tok/s |

The per-token cost is flat with story length: 0.81 ms (FR) and 0.89 ms (FR-story) from position 0 to 3,000. The
Python harness generates at 700–1,100 tok/s.

## Representative unedited stories (fresh evaluation, seed 101; the prompt is the first sentence)

`s08-in6-open1-cap3`, "A little rabbit wanted to find his way home.":
> he was so proud of his friends . as he got there , so he had an idea . he was so proud of his journey . he was proud of his friends . he had a special way to find the balloon . he used a big stick . i know that was proud of the kitchen . the clumsy rabbit was so proud of all around . he was proud of himself and said goodbye . the little rabbit smiled and said goodbye to the park . they played together and proud . they were both so proud of the forest . the rabbit hopped away of it . his mom was proud of himself and he felt safe . the rabbit hopped away , and they all enjoyed their way home . from then on the way home , they both played together .

`s08-in6-open1-cap3`, "Tom had a red ball and Lucy had a blue ball.":
> " let ' s fix the ball , there were a cat . " oh , look at the beach . " , said she was very happy and have lots of fun . she was amazed that a nice house . they was very happy . the cat was so happy ! the man said , " thank you . lucy ' s mom said , " thank you worry . she wished he had a great time . one day , lucy was amazed . he was very sad and wished they could have fun , lucy and the ball . he saw the ball , red car and started to count . " it , mom ! they see a red ball . lucy was so happy that she wanted to fix the ball . the cat was scared . lucy was so happy that he had to fix his ball and she said , " thank you !

`s07-ic2.7-open1-cap3` (the best judge scores), "Once upon a time, there was a little girl named Lily.":
> they learned their lesson . they learned to be careful and listen . they learned that sometimes they learned that being careful not listen to be kind and always listen to their mom . they learned that being careful not listen . she learned that being careful when she was always listen to be kind . …

The 8 opening candidates for the video are in `docs/stories/qlm-gen-001/opening/`, unselected.

## Remaining failure modes (after calibration)

1. **Character persistence and binding.**
   - Names fade or swap ("lucy … he", "lily … he").
   - Pronouns don't track gender.
   - Attributes aren't bound: the red/blue prompt gives "red car".
   - Story memory is lexical (counts, PMI triggers). It has no notion of an entity.
2. **Sentence-level incoherence.** Clauses are fluent but don't follow from each other ("she was amazed that a nice house"). This is the sentence model's limit. Sharper sampling hides part of it from J1.
3. **Topic over-focus versus forgetting.** The cache trades persistence for repetition. No setting of the existing coefficients, or of the saturating form, gets both.
4. **Dialogue tags and quotes.** "X says ." fragments come from the data's sentence splitting, and quotes are unbalanced.
5. **No story structure.** There is no beginning, middle or end, and no story-END decision (the length rule ends the stories).

## Causal attention demonstration (separate from story memory)

`v6/attend_demo.py`; `docs/stories/qlm-gen-001/attend-demo.md`. FR is the sentence model, with **no story memory**. qlm
PR #33's `explain --attend J` replaces the route by weight 1 on word J, at every earlier position.

- **Attention moves the prediction to the attended word's kind:**
  - colour words → colours (yellow 33–42%);
  - "dog"/"cat" → animals (cat 14–22%);
  - "to" → places (park 50.6%, against 11.0% on the engine's own route);
  - "played" → game (26%).
- **Controls:** unrelated positions give unrelated shifts.
  - "had" → most/best;
  - "she" → mom (66%);
  - "," → little.
- **Identity within the kind is weak and inconsistent.**
  - Attending to "red" gives red 10.4% vs green 6.6%, and attending to "green" gives green 9.3% vs red 7.7%.
  - But attending to "dog" predicts cat 21.6% over dog 8.7%.
  - **A red → blue flip is not supported by FR.** "The attended word decides what kind of word comes next" is supported, causally.
- **Continuations** (same seed, so they differ only through the intervened word) carry the change forward: "the dog ran to the **park** . he was so happy …" vs "… to the **cat** and very excited to go for the moon".

## Recommendation for the attention video

- **Attention beat.** Use FR (frozen, 5082d7da), with no story memory, so nothing is confounded.
  - `qlm block explain` shows the read and its removal (PR #32).
  - Optionally add `--attend` (PR #33) to show attention changing *what kind* of word comes next, e.g. park → cat by attending to "dog".
  - Do not claim that it recalls or copies a specific word.
- **Story beat.** The readiness bar of "a handful of coherent 100–200-word unedited stories" is **not met** by any arm.
  - The best available generation is FR-story with `in_sentence` ×6, a cache capped at 3, the opening prior, and T 0.8 / top-p 0.9 (`s08-in6-open1-cap3`).
  - Its stories are locally fluent, stay on a topic, and don't restart or loop within a sentence. They are not coherent narratives.
  - If shown, it should be captioned as unedited and either unselected or the stated best of N. Two of its components (the cap and the opening prior) are harness corrections, not engine mechanisms.
  - The frozen FR checkpoint alone gives fluent but unconnected sentences.
- **Next, in order:**
  1. Port the sentence-opening prior into the engine as a story operator, with a numpy reference and parity. Its effect is clean, and it is learned from the data.
  2. Calibrate generation coefficients as a checkpoint variant (exploratory). This needs a predeclared selection rule that includes distinct-2 and the top-word share, not only the judges.
  3. Target entity persistence directly: names and pronouns bound to a tracked referent, learned statistically. This is the dominant remaining failure. Earlier entity slots regressed generation, so first diagnose why on this harness.
  4. Add a human or blind reading protocol. The automatic judges cannot select stories.

## Negative results recorded

- Lower temperature, top-p, top-k or min-p with the fitted story memory produce cache loops.
- **Trigger ×0.5:** recall down. **Signed ×0:** no effect in generation.
- **Saturating cache:** recall falls with the loops.
- **Content-only in-sentence penalty:** no better than scaling the engine's term.
- **Neither judge rewards diversity.** The arm the judges prefer is the most repetitive.
