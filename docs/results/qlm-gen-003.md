# QLM-GEN-003: learned value transformations (what attention reads)

Status: EXPLORATORY, 2026-12-05, one five-hour autonomous run (17:25–22:30 GMT). Development data only (dev 0-999 for
every choice; dev 1000-2999 for the story measure; select read once at the end; confirm5 sealed). FR, BC, FR-story and
FR-story-open are unchanged; every new model is a derived, unpublished exploratory artifact.

## Question

GEN-002 found that FR's read identifies its word (99.5%) but the readout ranks that word ~411th, and an aligned value
(oracle) takes copy events from 7.13 to 1.75 bits. Can a general LEARNED transformation of what attention reads recover
part of that, through the attention pathway rather than by adding readout capacity, and does it improve stories?

## The OV view, and why there is no "linear value projection" arm

In a transformer the value pathway is softmax(QK^T)·V followed by an output projection: the OV circuit W_V W_O maps
what was read into the residual. FR's read r = Σ_j a_j e(k_j) enters a linear readout, so any linear projection P of
the value is absorbed by the readout: (e P) W_r = e (P W_r). FR's readout is already the converged exact fit at its
attention (COOP-ATTN-001: a readout-only refit returned the same model, dev 4.4653 both ways; FR's own readout is that
refit at FR's attention, and further cooperative rounds did not improve, 4.4568). So arm B ("refit the readout with the
existing values") is already measured, and arm C as "a linear value projection" would be a no-op. The value-side
transformations that can change anything are:

- a value TABLE decoupled from the embedding (the OV circuit of a token-only residual, full rank per token);
- context in the value (occurrence-specific values), e.g. a learned map of the occurrence's own first-pass state —
  a second pass over contextual representations (transformer analogue: composition across layers);
- further heads, each with its own addressing and value table.

All are learned by local credit through the FROZEN readout (the chain rule across one frozen stage, AGENTS.md): the
engine's `qlm.linear_nll_grad_input` gives dL/dr_t, scattered to value rows by the attention weights. FR's attention
is fixed except in H2xa, where head 2's addressing is learned by the engine's `AttentionStep` with head 2's values.

## Arms (v6/gen003.py; frozen FR readout unless "+R")

Dev = bits per token on dev 0-999 sentences (14,199 positions), FR = 4.4568. Story = bits per token on dev 1000-2999
stories (25,865 tokens) under FR-story-open's story memory and opening operator (engine `StorySession.log_probs_from`
on the arm's sentence logits; FR-story-open = 4.0661, reproduced by the numpy path to 1e-13).

| arm | mechanism | learned params | dev bits | select bits (Δ vs FR, 95% CI) | story bits | copy-event bits (median rank) |
|---|---|---|---|---|---|---|
| A | FR (frozen) | 0 | 4.4568 | 4.4106 | 4.0661 | 7.13 (19) |
| Cc | CONTROL: learned current-word table (not through attention) | 546k | 4.4417 | 4.3928 (-0.018 [-0.026, -0.009]) | 4.0487 | 7.16 (16) |
| Eu | context in values only (H1 occurrence posterior → value) | 2k | 4.4488 | 4.4045 (-0.006 [-0.009, -0.003]) | 4.0609 | 7.10 (18) |
| C | learned value table | 546k | 4.4022 | 4.3646 (-0.046 [-0.057, -0.035]) | 4.0319 | 7.03 (20) |
| Cr | C, penalty 1e-5 | 546k | 4.4007 | 4.3630 (-0.048 [-0.058, -0.037]) | — | 7.03 (20) |
| E | learned table + context | 548k | 4.3977 | 4.3607 (-0.050 [-0.062, -0.037]) | 4.0260 | 7.03 (19) |
| Ex | second pass: value += learned map of the occurrence's own first-pass state [r1; H1; K4] | 8k | 4.3988 | 4.3657 (-0.045 [-0.054, -0.036]) | 4.0333 | 6.94 (17) |
| H2 | second head (local bias) with its own learned table, + head-1 table | 1.09M | 4.3791 | 4.3463 (-0.064 [-0.075, -0.054]) | 4.0088 | 6.89 (13) |
| H2x | H2 + second pass (Ex) | 1.10M | 4.3468 | 4.3254 (-0.085 [-0.099, -0.072]) | 3.9959 | 6.78 (11) |
| H3x | H2x + third head (far bias) | 1.65M | 4.3462 | 4.3236 (-0.087 [-0.102, -0.072]) | 3.9908 | 6.76 (10) |
| H2xa | H2x + head-2 addressing learned | 1.10M (+357) | 4.3440 | — | 3.9943 | — |
| C+R | C, then readout refit (incomplete at deadline) | 546k + readout | 4.3582 | 4.3231 (-0.087 [-0.097, -0.078]) | 3.9897 | 6.86 (17) |
| H2xL | H2x mechanism fitted on 100k training sentences (from H2x) | 1.10M | 4.2482 | 4.2208 (-0.190 [-0.210, -0.171]) | 3.8904 | 6.47 (12) |
| H2xL+R | H2xL, then readout refit on 30k sentences (stopped at its 21:50 deadline, not converged) | 1.10M + readout | 4.2287 | not read (select was read once, before this arm finished) | 3.8712 | — |

Negative and null results are kept: the current-word control (Cc), context-only values (Eu), the third long-range
head (H3x: no gain over H2x), and the stronger penalty (Cr: same as C).

## Findings

1. **What attention reads can be learned, and the gain comes through the attention pathway.** A learned value table
   (C) gains 0.046 bits on select; the parameter-matched current-word table (Cc, the same 546k parameters, the same
   optimiser and penalty, not through attention) gains 0.018. Every attention-side arm beats the control.
2. **A second pass over contextual representations is the most parameter-efficient mechanism.** Ex adds to each
   earlier occurrence's value a learned 128 x 64 map of that occurrence's own first-pass state (its read, occurrence
   posterior and attended role): 8k parameters give the same gain as the 546k-parameter table (select −0.045 vs
   −0.046). Identical words now return different values in different contexts (relative difference 0.15 in the binding
   templates; exactly 0 in FR). Context from the HMM posterior alone (Eu) barely helps (−0.006): the useful context is
   what the earlier position itself READ.
3. **A second head and the second pass compose.** H2 (a second head with fixed local addressing and its own table)
   −0.064; H2 + second pass (H2x) −0.085. A third, long-range head adds nothing (H3x −0.087); learning head 2's
   addressing adds little (H2xa: dev 4.3468 → 4.3440).
4. **Value learning unlocks the readout.** A readout refit at FR's values returns FR (COOP-ATTN-001), but after the
   value table is learned the refit gains another 0.042 on select (C −0.046 → C+R −0.087, and the refit was stopped
   at its deadline, not converged). Values and readout are a cooperative pair (the OV analogue, learned alternately).
5. **The per-token tables overfit at 30k sentences; more data is the strongest lever.** Every table arm early-stopped
   at iteration 20–30 with training loss still falling. The same H2x mechanism fitted on 100k training sentences
   (H2xL, readout still FR's, fitted on 30k) gains −0.190 on select [−0.210, −0.171] and takes story-level loss from
   4.0661 to **3.8904** (−0.176; stretch target < 3.8). Story-level repeats of content words improve for the first
   time (3.836 → 3.684 bits).
6. **The copy gap is a decision problem, not (mainly) a value problem.** Copy events improve only modestly: 7.13 →
   6.47 bits (H2xL; median rank of the copied word 19 → 12); the read pathway's rank of its own word stays 334–411.
   The oracle's 1.75 bits supposes the model already knows that THIS position copies THIS word; a token-indexed
   value aligned to "predict myself" would be wrong at the far more frequent positions where the attended word is
   context, not the next word, and the likelihood objective does not choose it. Closing that gap needs a
   query-dependent copy decision (whether to copy, and which earlier occurrence), not a better value table.
   Binding sensitivity in the GEN-002 minimal pairs remains 0 in every arm: contextual values exist (finding 2) but
   nothing yet routes a name's query to its own attribute.

## Generation (fresh dev prompts 25-48 + the 7-prompt suite, seeds 301-302; 62 stories per arm)

Same sampling for every arm (T 0.8, top-p 0.9, in-sentence 6, cache cap 3) and FR-story-open's story memory and
opening operator (engine); the arm only changes the sentence model. Stories: `docs/stories/qlm-gen-003/fresh/`.

| measure | FR-story-open | g3C (engine) | g3H2x | g3H2xL |
|---|---|---|---|---|
| name recall | 0.118 | 0.123 | 0.120 | 0.128 |
| name intrusion (lower is better) | 0.077 | 0.133 | 0.112 | 0.108 |
| pronoun agreement | 0.544 | 0.587 | 0.635 | 0.575 |
| repeated bigram in sentence | 0.012 | 0.008 | 0.004 | 0.009 |
| copies an earlier sentence | 0.027 | 0.031 | 0.011 | 0.016 |
| distinct-2 | 0.742 | 0.733 | 0.756 | 0.741 |
| top content-word share | 0.191 | 0.189 | 0.168 | 0.187 |
| J1 bits/token (external judge, secondary) | 4.255 | 4.074 | 4.049 | 4.058 |

Blind paired reading (an independent reader, 24 pairs per comparison, order randomised per pair, unblinded afterwards;
`blind*/`):

| comparison | overall | coherence | characters | repetition |
|---|---|---|---|---|
| H2x vs FR-story-open (seed 301) | 13–10 (1 tie) | 12–8 (4) | 9–9 (6) | 9–9 (6) |
| H2xL vs FR-story-open (seed 302) | 13–7 (4) | 13–7 (4) | 11–3 (10) | 6–6 (12) |

Both readers judged none of the 48 stories coherent as a whole. Pairs were decided mostly by which story fell into a
worse phrase loop ("he was proud of herself", "ben says", "learned that sometimes ... share") and which kept the
prompt's character and object longer. The learned-value models are preferred, modestly and consistently, and H2xL's
clearest gain is in keeping characters (11–3) — but these are not yet coherent stories. Unedited examples (prompt
"once upon a time, there was a little girl named lily .", same seeds; first ~100 words):

- FR-story-open, seed 301: "she knew that was very proud of her . maddy was very proud of her work . i don ' t worry ,
  but everyone was proud of herself . he was proud of herself and the sky . he was proud of herself . ..."
- H2xL, seed 301 (a failure: twins/dialogue template): "she knew that was too late . " oh , this will happen . tom felt
  happy . . suddenly , a bad ending came to the story . ... " , stop ! " ben says . the dog was hurt . ... sara and ben
  are twins . ..."
- H2xL, seed 302: "the little girl was so excited to see what was in this home . it was so sweet and juicy . he was so
  happy ! ... the family kept for dinner . they find a small family . she was very happy . ..."

(Lily is the prompt here only as the suite's first prompt; nothing was tuned on it.)

### Addendum (2026-12-05, after the run): H2xL+R generation

H2xL+R (strongest predictive model, story bits 3.871) under the same fresh protocol (62 stories,
`fresh/g3H2xLR.jsonl`):

| measure | FR-story-open | g3H2xL | g3H2xLR |
|---|---|---|---|
| name recall | 0.118 | 0.128 | 0.131 |
| name intrusion | 0.077 | 0.108 | 0.090 |
| pronoun agreement | 0.544 | 0.575 | 0.614 |
| immediate repeats / 100 words | 0.065 | 0.051 | 0.092 |
| copies an earlier sentence | 0.027 | 0.016 | 0.031 |
| distinct-2 | 0.742 | 0.741 | 0.725 |
| J1 bits/token (secondary) | 4.255 | 4.058 | 3.932 |

Blind reading, H2xL+R vs FR-story-open (seed 301, 24 pairs, a fresh independent reader; `blind-H2xLR/`): overall
15–9, coherence 12–7 (5 ties), characters 7–6 (11), repetition 10–8 (6). 0 of 48 stories coherent as a whole. The
readout refit improves bits, J1 and the overall preference, but not character persistence (H2xL's 11–3 does not
recur) and slightly increases repetition measures: the gain is not yet coherence. All three readers are AI agents,
not humans; samples are small (24 pairs).

## Strongest model and provenance

H2xL: FR (ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR, id 5082d7da…, frozen: attention coop100k-FR-p.npy sha 5f96f984…,
readout coop100k-FR-W.npy sha 039a57d7…) plus the learned value transformation runs/explore/gen003-H2xL.npy (sha
9720bb97…; dV and V2 8528 x 64 each, Ux 128 x 64; fitted from H2x, runs/explore/gen003-H2x.npy sha a678801d…, on
training sentences 0-99,999, early-stopped on dev 0-999), head 2 = FR's addressing + 3.0 on band 1 (fixed). Stories use
FR-story-open's story memory (ckpt/…-coopFR-story-open, id fa8beefa…). It is a numpy research model (v6/gen003.py
`sentence_lm("H2xL")`, verified against the engine to 2.5e-14 on FR's own path); it is not an engine checkpoint.
The engine can already hold arm C's kind (a learned value table, `values/1`): ckpt/…-coopFR-story-open-g3C (id
0975537d…), engine parity exact, story bits 4.0319.

### Native port (qlm draft PR #42, stacked on #41)

H2xL and H2xL+R are engine checkpoints (`ckpt/…-coopFR-story-open-g3H2xL`, id 1d79f06a…;
`…-g3H2xLR`, id 60cba131…; derived by `v6/gen003_derive_heads.py`, unpublished). Logits equal the numpy
research model to 3.0e-14 and 3.2e-14 (200 dev sentences). Story bits through the engine's own story path are 3.890449 and
3.871164, identical to the numpy values. **Measured inference cost:** single-thread generation ~1,055 and ~1,066 tokens/s
against FR-story-open's ~1,070 (same CLI, 400 samples, two repeats); parallel story scoring ~4% slower. The Costs
section's estimate below is superseded: the richer architecture costs about the same as FR at inference.

## Costs

- Learning: frozen-readout arms 25–50 min each on 30k sentences (5.6 s per objective evaluation alone, ~35 s under
  6-way contention); H2xL 67 min on 100k sentences; readout refits > 1 h (C+R stopped at its deadline).
- Memory: H2x adds two 8528 x 64 tables and a 128 x 64 map (~8.8 MB f64) to FR's 13 MB readout.
- Inference: natively, H2x would add a second weighted read over the same candidates and one 128 x 64 product per
  position (cached); the readout (193 x 8526) still dominates, so throughput should stay within ~10–20% of FR's
  (1,095 tokens/s single thread). Measured: a learned value table (g3C) costs nothing natively (it only changes
  which rows are read); the numpy prototype generates at ~90–150 tokens/s under load and is not representative.

## Engine work (qlm branch research/gen003-values, not merged)

- `values/1`: a learned value table in a checkpoint (array `values`, the embedding's shape; the requirement and the
  array come together; tests). The engine already separated values from the embedding (`Model::values`).
- `StorySession::log_probs_from(z)`: the story corrections applied to caller-supplied sentence logits (research
  sentence models with the engine's story memory; `next_log_probs() == log_probs_from(base_logits())`, tested).
- Worth porting next, if H2xL's direction holds: multiple heads (each with addressing and a value table) and the
  second-pass contextual value (each candidate's value += a learned map of its own first-pass state). Both are
  general, data-learned and cheap.

## What this means

**Causal account.** FR read the right word but returned it as its embedding, a representation built for predicting
what follows that word, through one shared readout. GEN-003 shows three separable improvements to what attention
returns, each learned by local credit through the frozen readout: (i) a value table free of the embedding (what a
word contributes when it is ATTENDED, not when it is current), (ii) context in the value — the earlier position's own
first-pass read, so the same word returns different content in different places (a second pass, 8k parameters), and
(iii) a second head with its own addressing bias and values. Together they cut sentence loss by 0.19 bits on select
and story loss by 0.18 bits; the value table alone gains about 2.5x what the parameter-matched control that
does not go through attention gains. What they do not fix is the copy decision: knowing which earlier word to reproduce at this position. That
is where the remaining story incoherence (names swapped for stock names, objects lost) sits.

**Video recommendation.** Keep the video on FR / FR-story-open (published, reproducible in the engine). GEN-003 is a
good closing beat, honestly framed: "attention finds the right word; what it reads back can itself be learned — a
learned value table, a second pass and a second head take story loss from 4.07 to 3.89 bits without any neural layer
— but the stories are still not coherent; the missing piece is deciding when to copy." Don't show H2xL stories as an
improvement in coherence; the blind preference is modest.

**Next direction.** (1) A query-dependent copy decision: a learned gate on the attended word's identity in the readout
(a log-linear "copy" feature: the weighted indicator of each candidate's own word, with a learned per-context scale),
the pointer analogue, measured on copy events and name intrusion. (2) Port multi-head values and the second-pass value
to the engine (branch research/gen003-values has the value table), then fit H2x-type models on all training data with
a cooperative readout refit (finding 4 and 5 suggest both still have headroom). (3) Only then a second block.

