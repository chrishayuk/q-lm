# QLM-BND-001: reading across the sentence boundary

Status: EXPLORATORY, 2026-12-06. Training sentences 0-29,999; early stopping on dev 0-999. Select and confirm5 are
not read. No checkpoint was written or changed. Script: `v6/bnd001.py`; table: `docs/tables/explore/bnd001.json`.

## Question

QLM-COHERENCE-001 found that content words seen only in earlier sentences are 13.5% of tokens and cost 7.5 bits,
and that character errors are the second failure, after within-sentence nonsense. Does training on *continuous*
multi-sentence text, so that a position can read the previous sentence, recover that information? And is any gain
continuity, or just capacity?

## Mechanism

Base: GEN-003's H2x, frozen (FR attention and readout; dV, V2, Ux). One added read from the previous sentence of the
same story: r_t += Σ_j b_j VP[w_j], with b uniform over that sentence's tokens. This is a weighted read of a learned
table VP (8,530 × 64 = 545,920 parameters). VP is learned by local credit through the frozen readout (the chain rule
across one frozen stage), with no neural layer.

| arm | what is read |
|---|---|
| PREV | the previous sentence of the same story (none at a story's first sentence; 91.7% of dev sentences have one) |
| OTHER | control: the previous sentence of a different story (a fixed shift by half the corpus, checked never to land in the same story). Same positions read, same token statistics, same parameters, no continuity |

Same optimiser (L-BFGS), penalty (1e-6), data and early stopping. Gradient checks: 1.5e-8 and 1.6e-8.

## Results

| arm | best dev bits | vs H2x 4.3468 | best iteration | trajectory |
|---|---|---|---|---|
| **PREV** | **4.2879** | **−0.0589** | 25 | 5: 4.3175, 10: 4.2955, 15: 4.2903, 25: 4.2879, 40: 4.3040 |
| OTHER | 4.3468 | 0.0000 | 0 | 5: 4.3499, 10: 4.3656, 15: 4.3799 (only worse) |

**All of the gain is continuity.** The same table reading another story's sentence never improves on H2x. In bits,
PREV is about 5× GEN-004's best addressing gain and 3× GEN-003's whole value-table gain.

By dev class (classes by the true previous sentence):

| class | share | H2x | PREV | Δ |
|---|---|---|---|---|
| cross (content word in the previous sentence, not yet in this one) | 4.5% | 8.48 | 7.87 | **−0.61** |
| copy (content word earlier in this sentence) | 0.7% | 7.04 | 6.83 | −0.21 |
| new content word | 37.5% | 6.75 | 6.74 | −0.01 |
| function | 57.2% | 2.41 | 2.36 | −0.05 |

The gain is where the boundary diagnostic said the loss was. Previous-sentence content words become 0.6 bits cheaper,
and function words improve too: pronouns and articles follow from who and what the previous sentence was about.

## Generation (`v6/storygen.py` policy `prev_read`; H2x as the sentence model, FR-story-open's story memory)

The same 62 prompts × seeds as GEN-003; T 0.8 / top-p 0.9 is GEN-003's H2x arm as recorded. Automatic measures
(`v6/storygen_score.py`):

| measure | H2x T0.8 | +PREV T0.8 | H2x T0.6 | +PREV T0.6 |
|---|---|---|---|---|
| pronoun agreement | 0.635 | **0.866** | 0.706 | **0.925** |
| name recall | 0.120 | 0.126 | 0.155 | 0.211 |
| name intrusion | 0.112 | 0.155 | 0.048 | 0.105 |
| immediate repeats per 100 words | 0.11 | 0.60 | 0.70 | 2.17 |
| copies an earlier sentence | 0.011 | 0.104 | 0.179 | 0.303 |
| distinct-2 | 0.756 | 0.593 | 0.431 | 0.390 |
| J1 bits per token (grammar; lower better) | 4.05 | 4.43 | 3.49 | 4.22 |
| story judge bits per token | 4.08 | 3.83 | 3.34 | 3.45 |
| coherence gain (alone − in story) | 0.84 | 1.28 | 1.07 | 1.49 |

Reading:
- **Character consistency improves sharply.** Pronoun agreement rises by 0.22-0.23 at both temperatures, the largest
  movement on any character measure in the series. The story judge finds sentences much more predictable from the
  story so far (coherence gain +0.4).
- **Repetition and grammar get worse.** The uniform read boosts every previous-sentence word at every position. The
  boost does not depend on whether the word has already been used, so generation re-emits words and sentences.
  Immediate repeats rise 3-6×, and J1 is worse. An intruding name, once generated, is carried forward, so name
  intrusion rises.
- **Blind horizon reading** (`docs/stories/bnd-001/blind/`: seed 301, 31 prompts × 4 arms, shuffled; two new AI
  readers, B reading in reverse, each with a private working directory; the COHERENCE-001 protocol; agreement exact
  81%, within one 90%):

  | arm | horizon (sentences), A / B | first sentence breaks, A / B | character first breaks (A + B) |
  |---|---|---|---|
  | H2x T0.8 | 0.35 / 0.42 | 77% / 74% | 22 |
  | **H2x+PREV T0.8** | **1.00 / 0.77** | 52% / 55% | **14** |
  | H2x T0.6 | 0.52 / 1.13 | 61% / 52% | 23 |
  | **H2x+PREV T0.6** | **1.00 / 1.19** | **32% / 32%** | **8** |

  Paired by prompt (readers averaged): **+PREV vs H2x at T0.8: +0.50 sentences (se 0.26; 15 better, 5 worse)**;
  at T0.6: +0.27 (se 0.27; 12/10). For scale, cooler decoding, H2x T0.6 vs T0.8: +0.44 (se 0.24).
  **PREV is the first architectural change in the series to extend the coherence horizon.** Its gain is about the
  size of the decoding gain. It works by removing character breaks: −36% at T0.8, −65% at T0.6. With those gone,
  sentence-internal nonsense is what is left. The repetition the automatic measures show arrives *after* the first
  break in most stories: loop first breaks are 0 → 2 (T0.8) and 7 → 7 (T0.6), A + B.

## What it means

1. **The sentence boundary is a real and large information loss, and continuous training text recovers it.** The
   recovery is genuine continuity, not capacity (OTHER = 0).
2. **Uniform reads are the crude first version.** The obvious next step is to address the previous sentence:
   contextual query-key (GEN-004's CQK, now across the boundary) instead of a uniform bag. Reads should also be fitted
   *jointly* with the in-sentence penalty and story memory. At present the read and the cache double-count reuse.
   Both are direct follow-ups for the 13 December stopping point.
3. This is the first mechanism in the series that moves a character-consistency measure substantially. It also
   shows the loop-entity coupling COHERENCE-002 found (`copy_block`), from the other side: what helps entities be
   reused also helps words be re-emitted.

# QLM-BND-002: addressing the previous sentence

Script: `v6/bnd002.py`; table: `docs/tables/explore/bnd002.json`. PREV's table VP is frozen, and only the addressing
over the previous sentence's tokens is learned: b_tj = softmax_j((q_t Q)·(e(w_j) K)). This is GEN-004's
addressing-only design applied across the boundary. With zero parameters the read is uniform, which is exactly PREV
(checked: 4.2879; zero-parameter generation reproduces PREV's stories token for token).

| arm | query | params | best dev bits | vs uniform PREV 4.2879 | vs H2x 4.3468 | best iteration |
|---|---|---|---|---|---|---|
| **PQC** | s1(t): the position's first-pass state (contextual) | 1,536 (rank 8) | **4.2620** | **−0.0259** | **−0.0848** | 70 |
| PQL | e(cur_t): the current word (lexical control) | 1,536 (rank 12) | 4.2734 | −0.0145 | −0.0734 | 60 |

Gradient checks: 6.5e-7 and 7.0e-7. The gain is on the cross class: previous-sentence content words go from 7.87 bits
(uniform) to 7.50 (PQC) and 7.53 (PQL). PQC also gains on function words (2.365 → 2.348). **Contextual addressing
again beats lexical at matched parameters (1.8×)**, here where what is read is the previous sentence's entities.

Generation (the same policy as BND-001, `prev_addr`):

| measure | PREV T0.8 | PQC T0.8 | PREV T0.6 | PQC T0.6 |
|---|---|---|---|---|
| pronoun agreement | 0.866 | **0.928** | 0.925 | **0.959** |
| name recall | 0.126 | 0.108 | 0.211 | 0.264 |
| name intrusion | 0.155 | 0.123 | 0.105 | 0.132 |
| immediate repeats per 100 words | 0.60 | 0.80 | 2.17 | **0.51** |
| copies an earlier sentence | 0.104 | 0.158 | 0.303 | 0.386 |
| short sentences | 0.110 | 0.157 | 0.141 | 0.168 |
| J1 bits per token | 4.43 | 4.37 | 4.22 | 4.00 |
| story judge bits per token | 3.83 | 3.80 | 3.45 | **3.17** |
| coherence gain | 1.28 | 1.30 | 1.49 | 1.51 |

Blind horizon reading (`docs/stories/bnd-002/blind/`: seed 301, 31 prompts × 4 arms, two new AI readers, B in
reverse, private working directories; agreement exact 84%, within one 93%):

| arm | horizon, A / B | first sentence breaks, A / B | character first breaks (A + B) | loop first breaks (A + B) |
|---|---|---|---|---|
| PREV T0.8 | 0.90 / 1.03 | 48% / 48% | 17 | 2 |
| PQC T0.8 | 1.00 / 1.16 | 42% / 39% | 11 | 6 |
| PREV T0.6 | 1.39 / 1.00 | 26% / 32% | 9 | 11 |
| PQC T0.6 | 1.32 / 1.45 | 26% / 26% | **4** | 16 |

Paired, PQC vs PREV: +0.11 sentences at T0.8 (se 0.26; 13 better, 10 worse), +0.19 at T0.6 (se 0.31; 14/10). The
direction matches the bits, but it is not significant at 31 prompts. Character first breaks fall again, by 35-55%.
Loops replace them as the first failure after nonsense. At T0.6 the character class is almost gone: 4 of 62
readings. (The two reading sets used different readers. PREV T0.8 was read at 0.77-1.00 in BND-001 and 0.90-1.03 here,
so the scale is consistent.)

## Where this leaves coherence (overnight summary, 2026-12-06)

| change | dev bits vs H2x | horizon Δ (paired, blind) | character first breaks |
|---|---|---|---|
| cooler decoding (T0.6/p0.8) | – | +0.44 to +0.76 | about the same |
| uniform previous-sentence read (PREV) | −0.059 | **+0.50** (T0.8) | −36% / −65% |
| addressed read (PQC) on top | −0.085 | +0.11 / +0.19 (n.s.) | a further −35% / −55% |

Character consistency across sentences is now largely solved at T0.6. Pronoun agreement is 0.96. **The remaining
first failures are within-sentence nonsense (≈70%) and loops (≈20%).** Loops come from the same reuse the read
encourages. Next steps, in order:
(1) Fit the cross-sentence read jointly with the story cache, the in-sentence penalty and the readout. At present
    they double-count reuse.
(2) Port the previous-sentence read to the engine as a story-level head over the previous sentence. This is the
    second-pass, multi-head machinery of PR #42 with a cross-sentence candidate set.
(3) Within-sentence well-formedness remains the largest class. That is a sentence-model question (H2xL's 100k data,
    the second contextual block) rather than a boundary one.


## BND-003 screen: the story cache double-counts reuse

PQC at T0.6 with FR's fitted cache coefficient for content words, `cache_content`, scaled. This is the existing
calibration hook `with_story_params`, not a new rule. The scale was chosen ad hoc (1, 0.5, 0), not tuned, and nothing
was selected on it.

| measure (62 stories) | PQC (cache 1) | cache 0.5 | cache 0 |
|---|---|---|---|
| pronoun agreement | 0.959 | 0.979 | **0.986** |
| name intrusion | 0.132 | 0.132 | 0.126 |
| copies an earlier sentence | 0.386 | 0.351 | **0.228** |
| immediate repeats per 100 words | 0.51 | 0.02 | 0.65 |
| distinct-2 | 0.405 | 0.463 | **0.527** |
| top content word share | 0.431 | 0.418 | **0.277** |
| J1 bits per token | 4.00 | 3.52 | **3.39** |
| story judge bits per token | 3.17 | 2.87 | 2.88 |

With the previous-sentence read carrying entities, the cache's content term is redundant for characters: pronoun
agreement rises with it off. It is responsible for much of the looping. Blind reading (`docs/stories/bnd-003/blind/`,
seed 301, with H2x T0.6 as anchor; two new readers, private directories; agreement exact 82%):

| arm (T0.6) | horizon, A / B | first sentence breaks, A / B | character / loop first breaks (A + B) |
|---|---|---|---|
| H2x | 0.87 / 0.68 | 55% / 61% | 23 / 5 |
| PQC | 1.52 / 1.42 | 26% / 23% | 4 / 10 |
| PQC, cache 0.5 | 1.74 / 1.42 | 26% / 26% | 8 / 6 |
| PQC, cache 0 | 1.65 / 1.42 | 29% / 29% | 6 / 2 |

Paired: **PQC vs H2x: +0.69 sentences (se 0.29; 18 better, 6 worse)**; PQC with cache 0 vs H2x: +0.76 (se 0.29; 20/6).
Cache scaling vs PQC: +0.06 / +0.11 (n.s.). The first break barely moves, because loops were rarely the *first*
failure: they go from 10 to 2 and nonsense takes their place. The benefit is later in the story, where the automatic
measures see it (copies 0.39 → 0.23). This confirms step (1) above: fit the read with the cache rather than on top
of it.

**Best configuration tonight (exploratory, development prompts only):** H2x sentence model + PQC previous-sentence
read + T0.6/p0.8 + cache_content 0. The horizon is about 1.5 sentences against 0.5 for GEN-003's stories at T0.8, a
threefold gain. Pronoun agreement is 0.99, and character breaks are nearly eliminated. Within-sentence nonsense is
now ~80% of first breaks: the next target.

Decoding screen on that configuration (automatic measures only; 62 stories each): T0.5/p0.8, T0.6/p0.6 and
T0.6/p0.8 with min-p 0.1, against T0.6/p0.8. **Negative:**
- Every cooler or tighter variant raises copied sentences (0.23 → 0.26-0.46) and name intrusion (0.13 → 0.19-0.29).
- It also raises short sentences, with no gain in J1 (3.39 → 3.41-3.47).
- T0.6/p0.8 stays the operating point. Not blind-read: the automatic measures leave no candidate.

## BND-004: the boundary read on the stronger sentence model, and the overall comparison

PREV and PQC refitted on H2xL+R (`BND_BASE=H2xL+R`: H2xL's 100k-sentence tables and refitted readout, frozen; the
boundary read fit on the same 30k continuous sentences):

| model | dev bits (0-999) | vs its base |
|---|---|---|
| H2xL+R (base) | 4.2287 | |
| + PREV (uniform previous-sentence read) | 4.1594 | −0.069 |
| **+ PQC (addressed)** | **4.1289** | **−0.100** (PQC alone −0.031) |

4.1289 is the lowest dev figure in the series (FR 4.41, H2x 4.35). Cross-class bits: 8.34 → 7.58 → 7.13.

Final blind reading (`docs/stories/bnd-004/blind/`; seed 301, 31 prompts × 4; two new readers, private directories;
agreement exact 81%, within one 88%). The anchor is **GEN-003's starting point**: FR-story-open at T0.8, the stories
COHERENCE-001 measured.

| arm | horizon (sentences), A / B | first sentence breaks, A / B | character first breaks (A + B) |
|---|---|---|---|
| FR-story-open T0.8 (start) | 0.39 / 0.32 | 71% / 77% | 22 |
| H2x + PQC, T0.6, cache 0 | 1.26 / 1.77 | 29% / 26% | 5 |
| H2xL+R + PREV, T0.6, cache 0 | 1.52 / 1.42 | 29% / 32% | 10 |
| **H2xL+R + PQC, T0.6, cache 0** | **1.74 / 1.87** | **29% / 26%** | **5** |

Paired against the start (readers averaged): H2x+PQC +1.16 (se 0.28; 21/3); H2xL+R+PREV +1.11 (se 0.30; 21/4);
**H2xL+R+PQC +1.45 sentences (se 0.32; 22 better, 3 worse)**. H2xL+R+PQC vs H2x+PQC: +0.29 (se 0.32); vs
H2xL+R+PREV: +0.34 (se 0.29). Both point the right way and neither is significant alone.

**Overnight outcome: the coherence horizon went from about 0.36 to about 1.8 sentences (5×).** Pronoun agreement
went from 0.61-0.64 to 1.00. Character first breaks fell 77%. Within-sentence nonsense remains the first failure
in about 65% of stories (40 of 62 readings), followed by contradictions, mostly the "emma was sad" prompt turning
happy at once. No story is coherent throughout; the best stories hold 5-9 sentences.

Caveats: exploratory, development prompts only. AI readers, 31 prompts, one seed per arm. The research model runs in
numpy (the previous-sentence read is not in the engine). The decoding operating point and cache scale were picked
ad hoc on a handful of screens, not tuned, and nothing touched select or confirm5. No checkpoint was written.
