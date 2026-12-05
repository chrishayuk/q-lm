# QLM-GEN-002: contextual representation and persistence (exploratory, 2026-12-05)

**Status:** EXPLORATORY. Development data only: dev stories, the suite prompts and the minimal pairs in
`v6/gen002_audit.py`. confirm5 was not read.

**Checkpoints.** FR (5082d7da…) and FR-story (0d3e1592…) are frozen and their ids are asserted. No checkpoint was
changed or fitted.

**Engine.** qlm main 3b95e2d, the same tree as the qualified 16ee8ab: #31–34 merged, with `explain` on role blocks and
`--attend`. The Python build is `engine/story-params` (identical engine code for everything used here).

**Scripts.**
- `v6/gen002_audit.py`: the value-path audit and oracles.
- `v6/gen002_ctx.py`: the binding signal in first-pass states, and induction copying.
- `v6/storygen.py`: the `induction` policy key and the `g2-*` arms.

**Tables:** `docs/tables/explore/gen002-audit.json` and `gen002-ctx.json`. **Stories:** `docs/stories/qlm-gen-002/`.

**Question.** GEN-001 showed that FR's attention retrieves *kinds* (colours, animals, places) but not specific
identities. Where is identity lost: addressing, representation (values), or readout? Can existing contextual
representations, or a general copy mechanism, carry identities and bindings, and does that make stories better?

## 1. The value path, exactly

FR's state at position t (current word `seq[t-1]`) is

```
x_t = [ e(current) 64 ; r 64 ; g_H1 32 ; g_K4 32 ]      logits = [x_t, 1] W      (W: 193 x 8,526)
r    = Σ_j w_tj · V[seq[j]]            (V: the value table = the SVD embedding, one row per TOKEN)
g_K4 = proj( Σ_j w_tj · T[seq[j]] )    (T: the average HMM role after each TOKEN)
g_H1 = proj( occurrence posterior after the current word )   (contextual, but only for the current position)
```

The scores use `q = eq1[current word]`, `k_j = eq1[seq[j]]` and the distance band. Queries and keys are therefore
token functions too, plus distance.

**Parity.** The numpy decomposition matches the engine:
- logits are identical (max difference 0.0);
- the read and the attended role recomputed from the engine's routes agree within 6.7e-16;
- the forced route matches `qlm block explain --attend` within 3.3e-5, the CLI's 2-decimal rounding.

## 2. Findings

### A. Identical words give identical reads, exactly

For "tom had a red ball and lucy had a blue ball , and tom played with the", forcing the read onto either occurrence
of *tom*, *ball*, *had*, *a* or *and* gives a **bit-identical** distribution (maximum difference 0.0). The value, the
attended role and the key are all indexed by token. Nothing about the occurrence enters them.

The contextual information FR does build barely separates the occurrences that matter for binding:

| | H1 posterior (TV distance) | first-pass read at the word (cosine) |
|---|---|---|
| ball (after red) vs ball (after blue) | 0.067 | 0.964 |
| red vs blue | 0.043 | 0.973 |
| and vs and | 0.595 | 0.642 |

The occurrence roles (HMM) are syntactic. The first-pass reads are near-uniform averages (softmax over every
earlier word), so the reads at "red" and at "blue" are almost the same vector.

### B. The value identifies the word; the readout does not decode it

These measures cover 1,339 frequent content words, each read alone through the read pathway:

| measure | value |
|---|---|
| the value's nearest value (cosine) is the word itself | **99.5%** |
| median cosine to the nearest *other* word's value | 0.80 |
| rank of the word itself in the read pathway's logits, median | **411** (top-1 1.5%, top-10 9.2%) |
| with an **oracle value** aligned with the readout's column for the word (same norm) | median rank **1** (top-1 60%, top-10 85%) |

Examples of reads:
- **red:** red ranks 5th; top 3: yellow, has, green.
- **ball:** ball ranks 52nd; top 3: too, fast, whistle.
- **box:** box ranks 158th.

**Identity is present in the value and lost at the value→readout interface.** The readout learned to map a read to
*what tends to follow contexts containing that word*: association, not identity. The same readout *can* express
identity when the read points along its own column for the word.

### C. Copy events on dev: addressing is a small part of the loss

There are 123 positions in dev lines 0–999 whose target is a content word already present in the sentence, at a read
candidate. That is under 1% of tokens.

| route and read | bits on the copied word |
|---|---|
| engine's route (weight on the earlier occurrence 0.13 on average) | 7.13 |
| **oracle addressing** (weight 1 on that occurrence) | 6.90 |
| control: weight 1 on a random other earlier word | 8.84 |
| **oracle addressing + oracle value** | **1.75** |

Perfect addressing recovers 0.23 bits. Perfect addressing plus an identity-aligned value recovers 5.4. The principal
limitation is **representation/readout, not addressing**, as NAME-RECALL-002 suggested (+0.44 forced against +4.69
oracle read). The interface is now located exactly.

### D. Binding minimal pairs

There are 96 items of the form "N1 had a A1 O and N2 had a A2 O , and Nq played with the", with six names, four
attribute pairs and four objects.

| | engine's route | oracle addressing (onto the attribute bound to Nq) |
|---|---|---|
| binding sensitivity (nats; 0 = none) | **0.000** (sd 0.036) | **+1.30** (sd 1.81) |
| attribute chosen correctly | 50.0% (chance) | |

The engine's attention does not depend on *who* is asked about. The query is the current word ("the"), and the keys
are tokens plus distance.

Once the right occurrence is addressed, the lexical values *do* separate red from blue (+1.30 nats). Binding fails
**first in addressing**, which has no contextual query or key, and is then weakened by the readout (B).

### E. Could a second contextual pass bind?

At each attribute, the first-pass read leans towards the *earlier-introduced* owner in the binding direction in
**96/96** items. The size is tiny (0.038), and partly mechanical: at A1 only N1 has been read.

The occurrence posteriors show nothing (61% in the binding direction, mean ~0). This repeats CONTEXT-VALUE (H2 vs
K4: contextual role values +0.0034 bits, worse).

**A second pass over FR's existing first-pass states would have a weak binding signal to work with.** Its
representations would need to be constructed differently, for example with sharp local reads instead of
near-uniform ones, not merely passed on.

### F. A general contextual copy: induction (story-level)

The mechanism is contextual addressing by the previous token: copy what followed earlier occurrences of the current
word in the story. In transformer terms this is an induction head. Here it is a counted distribution `p_ind`, mixed as
`p = (1 − λ) p_model + λ p_ind` where eligible. λ was chosen on dev lines 0–999 and the results are reported on dev
lines 1000–2999 (25,865 tokens). No names, rules or content are involved.

| model | history | λ | eligible | bits per token, base → mix | Δ |
|---|---|---|---|---|---|
| FR-story | whole story | 0.10 | 51.5% | 4.0713 → **4.0138** | **−0.0575** |
| FR-story | sentence only | 0.01 | 5.8% | 4.0713 → 4.0695 | −0.0017 |
| FR | whole story | 0.15 | 51.5% | 4.4106 → 4.2352 | −0.1755 |
| FR | sentence only | 0.02 | 5.8% | 4.4106 → 4.4081 | −0.0025 |

**Content vs function current words (FR-story, whole story):**
- Content-word contexts carry most of the gain: −0.051 overall, and −0.134 on their own eligible tokens.
- Function-word contexts give −0.006.

This is the largest predictive gain of any persistence mechanism on top of FR-story. **It is cross-sentence and
contextual (keyed by context, not by the copied word).** Within sentences it is negligible, consistent with C:
in-sentence copies are rare.

**Generation** (fresh: dev prompts rows 60–81 + suite, seeds 201–204, 116 stories per arm; `docs/stories/qlm-gen-002/fresh/`):

| measure | human | frs-T1 | +ind 0.1 | GEN-001 leading (s08-in6-open1-cap3) | **+ind 0.1** | +ind 0.2 |
|---|---|---|---|---|---|---|
| name recall | 0.532 | 0.065 | 0.058 | 0.070 | **0.090** | 0.089 |
| name intrusion | 0.110 | 0.205 | 0.222 | 0.088 | **0.081** | 0.109 |
| pronoun agreement | 0.950 | 0.535 | 0.558 | 0.540 | **0.582** | 0.537 |
| distinct-2 | 0.879 | 0.900 | 0.852 | 0.744 | 0.676 | 0.584 |
| copies an earlier sentence | 0.000 | 0.000 | 0.005 | 0.018 | 0.021 | 0.039 |
| repeated bigram in sentence | 0.056 | 0.042 | 0.078 | 0.011 | 0.029 | 0.047 |
| immediate repeats per 100 words | 0 | 0.77 | 2.41 | 0.054 | 0.060 | 0.028 |
| J1 bits per token | 4.015 | 6.059 | 6.248 | 4.256 | 4.334 | 4.320 |
| coherence gain | 0.913 | 0.406 | 0.412 | 0.887 | 0.870 | 0.853 |
| tokens per second (harness) | | 662 | 642 | 494 | 482 | 480 |

**Blind paired reading.** One independent reader, with no labels and order randomised per pair, judged 24 pairs:
GEN-001 leading arm vs +ind 0.1, same prompt and seed 201. The key and the judgements are in
`docs/stories/qlm-gen-002/blind/`.

| | baseline | +ind 0.1 | tie |
|---|---|---|---|
| overall | 12 | 8 | 4 |
| coherence | 9 | 11 | 4 |
| characters | 10 | 8 | 6 |
| less repetitive | 10 | 10 | 4 |

**No reliable preference.**

The reader's notes name the same failures on both sides:
- dialogue-tag loops ("anna says", "thank you");
- phrase loops;
- intruding names (lily, ben, anna).

Induction adds its own visible failure: it copies the continuation of a recent phrase, which creates *phrase* loops.
For example: "she looked around the room and blue . she looked around the room and saw a blue ball . she grabbed the
room and blue ball".

**Unedited samples.** Seed 201, the first two suite prompts.

GEN-001 leading arm, "once upon a time , there was a little girl named lily .":
> you can help me ? " lily said . she said , " thank you ! " ben says . " thank you , please ? " anna says . she says , " thank you , anna says . thank you ! " anna says . anna says thank you for me . …

+ind 0.1, "tom had a red ball and lucy had a blue ball .":
> when they got to get a ball . then , she heard a loud noise . the ball and blue . she looked around the room and blue . she looked around the room and saw a blue ball . she grabbed the room and blue ball . the room and blue , she put on his ball . …

## 3. Causal conclusions

1. **Addressing is not the principal limitation for identity** (C: oracle addressing −0.23 bits against −5.4 with an
   aligned value). It **is** the first limitation for binding (D: sensitivity 0, chance choice), because queries and
   keys are lexical.
2. **Values are lexical, and exactly so** (A). FR's contextual representations (occurrence roles, first-pass reads)
   carry little of the binding information a contextual value would need (A, E).
3. **The readout converts a read into association, not identity** (B). The information is in the value and the
   readout can express identity, but the learned map does not.
4. **Persistence across sentences is better served by contextual copying than by the lexical cache** in prediction
   (F: −0.057 bits on FR-story). In generation it shares the cache's failure: **copying has no notion of when to
   stop**, so recall is bought with repetition. The blind reading shows no improvement.

## 4. Recommendations

**For the architecture (next iteration):**
- Make the **query and keys contextual** before anything else: a position's query from its own read, not its word.
  Prerequisite: **sharper first-pass reads** (local or relative heads). A near-uniform read cannot carry "whose
  ball".
- Address the identity loss **at the readout interface**. Soft tying of the read rows to the value table (+0.35 logits
  under forced routing in 2026-12-01) is the established, general lever. An identity channel decoded through the
  value table is its stronger form. Measure it with C and D, not only bits.
- Keep **induction as a predictive component** (−0.057 bits, general, cheap), but **not** as a generation mechanism
  until a stopping/novelty signal exists. That signal is the same missing piece as the cache's loops.
- Do not port contextual role values (H2) or pass first-pass states to a second block without first making the reads
  sharper. E and CONTEXT-VALUE predict no gain.

**For the video:**
- Use **FR (frozen)** for attention. Episode 1's claim is supported causally: *attention decides what kind of word
  comes next* (park 11.0% → 50.6% by attending to "to"; cat 21.6% by attending to "dog"; 0.24% without the read).
- The GEN-002 explanation of *why identity fails* is clean and filmable:
  - identical words give identical reads (difference 0.0);
  - the read identifies the word (99.5%), but the readout ranks it ~411th;
  - perfect addressing barely helps (−0.23 bits), while an aligned value nearly solves it (7.1 → 1.75 bits).
  - This fits the planned "Representations" episode.
- **No generation arm is ready for an opening story.** Induction does not change that.

## 5. Negative results recorded

- Story-level induction copying in generation: no blind-read improvement, and more phrase loops.
- Within-sentence induction: negligible (−0.002 bits).
- Occurrence-role (H1) contextual information: no binding signal.
- Oracle addressing alone on copy events: −0.23 bits only.

**Not done this iteration:**
- a refit of a tied readout on FR (each 100k readout refit costs about an hour of CPU);
- a sharp-local-read second block;
- the opening-prior port (see the session report).

## Addendum: the sentence-opening prior, ported (2026-12-05)

The GEN-001 opening prior fits the story probability-operator architecture cleanly. It is now an optional final step of the engine's story memory (qlm PR #39 `engine/story-opening`, feature `story-opening/1`). The weight stays at 1.0, the GEN-001 screening value; it was not refitted.
- Derived checkpoint: `ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR-story-open`. It is exploratory, built by `v6/derive_story_open.py`, and FR and FR-story are unchanged.
- Parity with the numpy harness step: max |Δ log p| 6.0e-14 over 15,092 dev positions.
- Story bits, dev lines 1000–2999 (25,865 tokens): 4.0713 → 4.0661 (−0.0051). Sentence-opening tokens (1,877): 4.583 → 4.512 (−0.071).
- Record: `docs/tables/explore/story-open.json`.
