# QLM-WORKING-GRAPH-003 interim results: conjunctions

Interim. The depth test at 100,000 sentences is complete for D; its remaining controls
were terminated by research decision (below). The three-way generation at 100,000 is
complete. Full-corpus generation is still running at this commit.

Plan: `docs/qlm-working-graph-003-plan.md`, revisions 1 to 4. Code: `v4/conj.py`,
`v4/conj_decomp.py`; component `WGConjComp` in `v2/composite.py`.

## The conjunction (BC) on selection stories

Gain over A, the identity graph plus R0:

| run | A | BC best | E best (original features only) | BC − E |
|---|---:|---:|---:|---:|
| 10,000 (A = (w, w, succ)) | 4.6061 | (c, p1) +0.0039 | (c, ss) +0.0055 | +0.0017 (fails) |
| 100,000, 300 lift / 5,685 decoder stories (A = (w, c, succ), the single pass WG-002 selects there) | 3.8779 | (w, p1) +0.0129 | (c, ss) +0.0063 | −0.0065 (passes) |
| 100,000, 300 lift / 3,485 decoder | 3.8791 | (w, p1) +0.0094 | (w, ss) +0.0053 | −0.0041 |
| 100,000, 1,000 lift / 3,485 decoder | 3.8775 | (w, p1) +0.0091 | (w, ss) +0.0055 | −0.0036 |
| 100,000, 2,500 lift / 3,485 decoder | 3.8753 | (w, p1) +0.0094 | (w, ss) +0.0055 | −0.0038 |

- **At 100,000 the criterion "BC below E by at least 0.003" passes** in all four
  configurations, after failing at 10,000.
- The size comparison changes more than the decoder's data: the full model, the classes and
  the first operation differ. It is not a controlled learning curve.
- More lift stories improve A itself (3.8791, 3.8775, 3.8753).

## Not gated copying (revision 4)

BC's gain over A by the next token's relation to the retrieved values (scoring stories):

| group | 10,000: tokens, mean gain | 100,000: tokens, mean gain |
|---|---:|---:|
| top retrieved value | 22.6%, −0.0040 | 23.0%, −0.0016 |
| other retrieved value | 20.7%, −0.0030 | 22.4%, −0.0031 |
| **absent from the retrieved values** | 46.1%, **+0.0144** | 45.1%, **+0.0386** |
| nothing retrieved | 10.6%, −0.0115 | 9.5%, −0.0366 |

- All of the gain is on tokens that were not retrieved.
- Learned copy gates (by current word or by class) gain exactly 0 at both sizes.
- The loss where nothing is retrieved is a mixture effect: BC holds weight in a position
  bucket even where it has no input.

## Depth (D) at 10,000: fails

| arm | gain |
|---|---:|
| D, a pass addressing through the written conjunction | +0.0001 over BC |
| D-ctrl, through p1 with no conjunction | 0.0000 over A |
| D-ctrl-j, through p1 with the conjunction decoded | 0.0000 over BC |

**At 100,000 sentences D finished in all four runs before they were stopped:**

| lift stories (decoder stories) | D: a pass through the conjunction, gain over BC | best second pass |
|---:|---:|---|
| 300 (5,685; main) | 0.0000 | (j1, ss, succ) |
| 300 (3,485) | 0.0000 | (j1, ss, succ) |
| 1,000 (3,485) | +0.0000 | (j1, w, succ) |
| 2,500 (3,485) | +0.0003 | (j1, w, succ) |

- **D is flat across an eight-fold range of lift data,** so the failure is not starved
  addressing. Revision 2's reading: the representation.
- **The lift tables grow without gain:** (j1, p1b) reaches 17.7 million pairs at 2,500
  lift stories.
- **Controls.** D-ctrl gains 0.0000 over A where it finished (the 300- and 1,000-lift runs).
  D-ctrl-j gains 0.0000 over BC in the 300-lift run.
- **Terminated by research decision, not failed:** the remaining controls (D-ctrl in the
  main and 2,500 runs; D-ctrl-j in the main, 1,000 and 2,500 runs) were stopped on
  2026-11-28, when the direction moved to a single sentence-level block. The partial
  tables are in `docs/tables/wg-003-conj-100k.txt` and `wg-003-lifts-100k-*.txt`.
- Revision 3's isolated second-pass control (fixed first pass, `LIFT2_STORIES`) was not
  run.

## Full refit on dev (select split)

| model | 10,000 | 100,000 |
|---|---:|---:|
| B3 + D | 4.5897 | 3.8090 |
| + identity | 4.5740 (w, w, succ) | 3.7990 (w, c, succ) |
| **+ identity + conjunction** | 4.5716 (c) | **3.7912 (w)** |

- At 100,000 the integrated model gains 0.0178 over B3 + D on dev.
- **The gains are entirely at sentence starts.** The 0–1 bucket goes from 4.7067 (identity)
  to 4.6563, while the 2–4 and 5+ buckets are unchanged.
- **Checks:**
  - the full-distribution component matches the experiment to 1.3e-14 over 3,693 tokens,
    and sums to 1 within 4.2e-15 (`tools/check_conj_parity.py`);
  - the leakage check passes with both new components, over 135 component-sentence checks.
- Not yet confirmed on a fresh set. confirm4 is untouched.

## Generation at 100,000 sentences (P0)

**Setup.** Three models (B3 + D; + identity; + identity + conjunction) generated 12 stories
each, at top-p 1.0 and 0.9.
- Seed 1, learned story termination.
- Three openings that appear nowhere in the training data, cycled per story (in
  `docs/stories/wg-gen-100k-*`).
- **Sampler parity: passes for all three.** Every component matches its scorer, with
  the largest relative difference 3.8e-16 (`*-parity.txt`).
- The first parity runs crashed on an unguarded empty graph in `wgraph.Graph.dist`
  (identity read-out), a path that generation itself never takes. Fixed; the parity was
  rerun.

**Measures** (`tools/story_metrics.py`; a name is a word that follows "named" at least 3
times in training):

| model | restarts per story (0.9 / 1.0) | early "the end" (of 12) | name persistence (0.9 / 1.0) | names per story (0.9 / 1.0) |
|---|---:|---:|---:|---:|
| B3 + D | 1.00 / 0.92 | 3 / 3 | 0.588 / 0.595 | 7.6 / 7.3 |
| + identity | 1.75 / 0.67 | 1 / 3 | 0.580 / 0.632 | 7.3 / 9.3 |
| + identity + conjunction | 0.67 / 0.33 | 3 / 1 | 0.613 / 0.521 | 7.8 / 7.3 |

- With 12 stories per cell, these differences are within sampling noise.
- **Read by eye:** the retrieval models bring the opening's character back (in story 1,
  "sam" returns 3 and 5 times; B3 + D drops him and restarts by the third sentence).
- **Sentence grammar stays broken in all three.**
- The sentence-level Llama baseline trained on the same 100,000 sentences, with the same
  word vocabulary (`data-ts/llama-100000-s1.samples`), writes grammatical sentences. So the
  sentence-internal gap is not data size or tokenisation (diagnosis: `tools/sentence_diag.py`).

## Generation on the full corpus (P1)

**Setup.** B3 + D and B3 + D + identity + conjunction, trained on all 346,098 sentences.
- The same seeds and the three unseen openings as at 100,000; 12 stories per top-p value.
- Sampler parity: passes for both (`docs/stories/wg-gen-full-*-parity.txt`).

**Scores on the select split:** B3 + D 3.5065; + identity + conjunction **3.4960** (−0.0105).
- The gain is again only at sentence starts: the 0–1 bucket goes from 4.6875 to 4.6225,
  and the 2–4 and 5+ buckets are unchanged.
- It is smaller than at 100,000 (−0.0178).

| model (top-p 0.9 / 1.0) | restarts per story | early "the end" (of 12) | name persistence | names per story |
|---|---:|---:|---:|---:|
| B3 + D, full | 1.00 / 0.92 | 2 / 1 | 0.607 / 0.552 | 7.8 / 9.6 |
| + identity + conjunction, full | 1.08 / 0.58 | 2 / 1 | 0.574 / 0.570 | 7.0 / 9.0 |

- The story measures are unchanged from 100,000, within noise.
- **Read by eye:**
  - longer locally grammatical stretches ("he decided to study the book and learn more about
    the world"; "lily got out her comb");
  - sentences still collapse ("she did not want to the beach"; "the car hit");
  - the stories do not hold together.
- **More data improves n-gram-level grammar. It does not fix sentence construction or story
  coherence, and it dilutes the retrieval gain.** This is consistent with the direction
  taken in QLM-BLOCK-001.
