# QLM-STRUCTURE-001 stage 1: do the lexical and embedding-native families carry complementary information?

**Status:** frozen 2026-11-29 ~19:28Z, while the S0 and S2 rescoring jobs were still building
their components, before any of their per-token output exists. Background, including the registry
audit of the transformer citations, is in `docs/qlm-structure-001-background.md`.

**The question.** At 100k on the select split:
- S0 reaches 3.983 bits per word: signed log-linear over a KN 5-gram, four learned hard-class
  models and 18 composite context keys.
- S2-multi reaches 3.956: S0 plus a word-and-class addressing block.
- The embedding-native F3 reaches 4.877.

Does the embedding-native block predict anything the lexical models miss? A positive answer
establishes **predictive complementarity only**. It does not show that an integrated structural
architecture works; that is for later stages.

## Models (no training; 100k; select split, dev 1000-2999, 25,865 tokens)

- **S0 and S2:** the saved decoder weights:
  - S0: `docs/stories/dec/s0-signed-100k-weights-20261128T212752-82269.npy`;
  - S2: `docs/stories/s2j/multi-100k-weights-20261128T213323-92842.npy`.
- **Rescoring:** components are rebuilt from training by `v5/loglinear.py --weights ...
  --tokdump ... --no-diag`.
  - `--tokdump` and `--no-diag` were added here. They write per-token bits and skip the
    diagnostics only; scores are unchanged.
  - **Reproduction gate:** the means must equal 3.9832 and 3.9558 to within 1e-4, or the stage
    stops.
- **F1 and F3:** `runs/parity/fblock-F1-100k.tok.npy` and `fblock-F3-100k-m2.tok.npy`, qualified in
  BLOCK-PARITY-001.
- **TF:** TF-FULL-4, seed 1, `data-ts/llama-L1-sel-100000-s1.tok.npy`. Reference only.

## Mixtures (probability space)

p(y) = Σ_k π_{k,b} · p_k(y).
- This mixes probabilities, never averaged log losses. A mixture of normalised distributions is
  normalised, so the target probabilities alone score it exactly.
- There is one weight vector per position band, b ∈ {0-1, 2-4, 5-9, 10+}.
- The weights are fitted by EM on the target probabilities.
- **Cross-fitting by story:**
  - Select stories are split into two halves by story id (even and odd positions among the sorted
    unique ids).
  - Weights fitted on one half score the other. The halves are reassembled in corpus order.
  - No token is scored by weights fitted on it.
- dev 0-999 is not used, because it fitted both families' decoders.

| mixture | role |
|---|---|
| M(S2, F3) | **primary**, cross-family |
| M(S0, F3) | cross-family, without S2's addressing block |
| M(S2, F1) | cross-family, without the associative memory |
| M(S0, S2) | within-family control, lexical |
| M(F1, F3) | within-family control, embedding-native |
| M(S2, TF) | reference: the lexical model's complementarity with a transformer |

## Measurements

For every model and mixture:
- bits per word, by position band, frequency (top 50, 51-500, rarer, END) and retrieval
  eligibility;
- the fitted weights per band and per fold.

Contrasts, with 95% story-bootstrap intervals:
- each mixture minus its better component;
- M(S2, F3) − M(S0, S2);
- M(S2, F3) − M(S2, TF), descriptive.

Descriptive only, never read as a result:
- the per-token correlation of S2 and F3 bits;
- the share of tokens where F3 gives the target more probability than S2;
- the oracle (per-token minimum), which is unattainable.

## Readings (fixed now)

A difference counts if its interval excludes 0 and its size is at least 0.05 bits.

- **Complementary:** M(S2, F3) − S2 counts (negative), **and** M(S2, F3) − M(S0, S2) counts
  (negative). The cross-family gain must exceed what mixing two lexical models gives.
- **Partly complementary:** only the first counts.
- **Not complementary at this resolution:** M(S2, F3) − S2 does not count.
- **Where:** the bands and groups where F3 carries weight and gains. A gain concentrated at
  positions 5+ would point to context use that the lexical model lacks. A gain on rare words
  would point to shared distributed features.

## Not in scope

- Combining computational states (stage 2, if stage 1 reads complementary).
- STRUCTURE-002 (class-aware addressing) and STRUCTURE-003 (agreement across distractors, reusing
  grammar-04's vocabulary-holdout and leak controls).
- RELATIONS-001.
- Refitting either family; generation.

confirm5 stays sealed.

## Stated limitation (added on review, before any S0 or S2 output; the analysis is unchanged)

The story bootstrap resamples the cross-fitted per-token predictions with the mixture weights held
fixed. It does not capture the uncertainty from fitting those weights. With 2 weights per band,
fitted on about 13,000 tokens per half, that uncertainty is expected to be small. Even so, the
intervals are slightly optimistic, and this diagnostic is read as exploratory.

The stage also tests only two of the three structural capabilities: lexical and class-based
prediction, and embedding-native computation. It says nothing about the grammar-induction learner
(`src/subst.rs`, `family.rs`, `ktails.rs`, and docs/results-qlm005.md).
