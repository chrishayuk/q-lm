# QLM-BLOCK-001 interim results

Plan: `docs/qlm-block-001-plan.md`, revisions 1 and 2. Sentence-level (no story components),
10,000 training sentences, select split.

## S1: contextual roles

**The roles.**
- An HMM with 256 states, initialised from v2's first class model, plus an end state.
- Trained by Baum-Welch: 10 iterations in Python (`v5/hmm.py`), then 40 with the native
  engine (`v5/hmm_continue.py`, parity to 1e-12).
- Dev 0–999 fell from 6.266 to 5.940 bits per token, flattening after about 30 iterations
  (`docs/tables/block-001-s1-hmm-10k*.txt`).
- It is added to the model as a component (`composite.py --hmm`).

| arm | all | 0–1 | 2–4 | 5+ |
|---|---:|---:|---:|---:|
| S0: v2 sentence-level (mixture) | 4.9595 | 5.5915 | 4.9559 | 4.8019 |
| S1-static: S0 + a fifth static class model (256 classes) | 4.9558 | 5.5927 | 4.9520 | 4.7971 |
| **S1: S0 + the HMM** | **4.9417** | **5.5633** | **4.9410** | **4.7857** |
| S1 − S1-static | −0.0141 | −0.0294 | −0.0110 | −0.0114 |

- **The contextual-grouping control passes.** The HMM adds 0.0141 more than a static class
  model of the same size, added the same way.
- **The gain reaches every position band, including 5 and beyond.** Every story-memory
  component before it helped only at sentence starts.
- **Limit:** the arms differ in more than whether the roles are contextual. The HMM is a
  sequence model trained by EM; a class model is a trigram over hard classes. This shows
  that the HMM's soft, contextual roles help; it does not isolate which of its properties
  does.
- Tables: `docs/tables/block-001-s1-10k.txt`, `block-001-s1static-10k.txt`.

## S4a: signed decoding

**S0+S4a.** The fitted weights are signed in every position bucket: 20 of 23 components
negative at position 0, 1 at positions 1 and 2, 12 to 15 at positions 3 to 5, and 6 in 5+.
- Negative weights alone are not useful suppression; correlated components can produce
  them.

**Held-out result** (`docs/tables/block-001-s0-s4a-10k.txt`):

| arm | all | 0–1 | 2–4 | 5+ |
|---|---:|---:|---:|---:|
| S0, mixture | 4.9595 | 5.5915 | 4.9559 | 4.8019 |
| S0+S4a, signed log-linear | 4.9630 | 5.6031 | 4.9644 | 4.8014 |

- **Signed component-level decoding alone does not help:** +0.0034 overall, worse at
  sentence starts, and neutral at positions 5 and beyond (−0.0005).
- The weights fit the fit split better and do not carry over, which suggests mild
  overfitting: 161 unregularised weights on 1,000 sentences.
- **The weakness is not mainly how the existing components are combined.** The gap needs
  new representations (as S1 adds), not a better combiner.
- **S4b (feature-level maximum entropy) is not tested by this.** There, individual features
  argue for or against specific tokens.
- The native signed decoder (engine DESIGN) is deferred unless S1+S4a or S4b shows a gain.
- S1+S4a is **pending**.

## Still to run

S2 (local addressing), S3 (transformation), the contextual-representation criterion (the
same word's role distributions across contexts), the grammar probes, and 100,000 sentences.

## Generated sentences (the primary milestone's first measure)

**Setup.** Free sentences, sentence-level at 10,000 sentences, from S0 and S1.
- 60 samples each (some contain more than one sentence) from an empty prefix, at top-p 1.0
  and 0.9, with the same seeds.
- Sampler parity passes for both (`docs/stories/block-sent-10k-*-parity.txt`), the HMM
  included (worst difference 0.0).
- **Scored by the generated sentence quality proxy** (`tools/gram_proxy.py`): mean bits per
  token under the sentence-level Llama trained on 100,000 sentences, an independent judge.
  It measures typicality, not grammaticality.
- The Llama reference samples were also unrestricted, from an empty sentence, so the top-p
  1.0 rows compare with them.

| sentences (top-p 1.0 unless noted) | count | mean words | proxy bits/token, mean | median |
|---|---:|---:|---:|---:|
| real held-out (dev 1000–1299) | 300 | 14.0 | 3.538 | 3.528 |
| Llama, 4 layers, 100,000 (the judge's own samples) | 300 | 13.2 | 4.187 | 4.161 |
| Llama, 1 layer, 100,000 | 300 | 13.0 | 4.649 | 4.702 |
| Llama, 4 layers, 10,000 (same data as S0 and S1) | 300 | 12.0 | 6.180 | 6.381 |
| **S1, 10,000** | 65 | 10.8 | **6.110** | 6.114 |
| S0, 10,000 | 68 | 12.5 | 6.545 | 6.595 |
| S1, 10,000, top-p 0.9 | 61 | 13.9 | 5.346 | 5.628 |
| S0, 10,000, top-p 0.9 | 65 | 13.1 | 5.425 | 5.455 |

**By length (top-p 1.0, proxy bits per token):**

| words | S0 | S1 | Llama, 10,000 |
|---|---:|---:|---:|
| 1–5 | 5.54 | 6.06 | 5.21 |
| 6–10 | 6.00 | 5.87 | 5.98 |
| 11–20 | 7.05 | 6.26 | 6.41 |
| 21+ | 8.09 | 6.70 | 6.43 |

**Reading:**
- S1's generated sentences are more typical than S0's, mostly in longer sentences. They are
  about as typical as the same-data 4-layer transformer's.
- **Qualifications:** about 65 sentences per cell; S1's sentences are shorter on average (a
  partial confound, which the bands only partly control); the measure is typicality, not
  grammar.
- By eye, both still produce many broken sentences. S1 has more short well-formed ones
  ("one day , he saw a boy .", "the stone was overjoyed !").
- Blind reading and larger samples are still to come. Both are far from real sentences
  (3.54) and from the 1-layer transformer at 100,000 (4.65).

## Correction: the generation improvement does not replicate (1,000 sequences)

**Setup.**
- 1,000 sequences per model, seed 1, at 10,000 sentences.
- Each sequence is scored whole, ended by the model's END or the cap, using the termination
  sidecar.
- Sampler parity passes for all three.
- Table: `docs/tables/block-001-gen1k-10k.txt`.

| model | top-p 1.0: per-sentence mean | token-weighted | top-p 0.9: per-sentence mean | token-weighted |
|---|---:|---:|---:|---:|
| S0 | 6.407 | 6.765 | 5.373 | 5.618 |
| S1-static | 6.421 | 6.794 | 5.410 | 5.654 |
| S1 | 6.498 | 6.840 | 5.446 | 5.752 |
| Llama, 4 layers, 10,000 (300 sequences) | 6.180 | 6.300 | | |

- **S1 does not generate better sentences than S0, or than S1-static.** The three are within
  about 0.1 bits of each other, with S1 last at both settings.
- **The per-position drift profiles do not separate either:** all three rise from about
  5.5 bits at the first word to about 8 by position 15.
- **The earlier generation result above is withdrawn.** The table with S1 at 6.110 and S0 at
  6.545 came from about 65 sentences per cell, split on punctuation rather than ended by the
  model, and it is noise. The claims that S1 improved generation and met the first milestone
  were wrong.
- **What stands:** S1's gain in prediction (0.014 bits over the same-capacity static control
  at 10,000) is real. But at this size it does not change what the model generates. Under
  the decision rule set before these runs, prediction gained and generation did not.
- 100,000 sentences (HMM dev 5.05 against 5.94 at 10,000) is still to be measured.

## 100,000 sentences: weak scaling, and the static control matches on generation

**The HMM at 100,000:** 50 native iterations from the same class-initialised start; dev 0–999
fell from 5.499 to 5.051 bits (against 5.940 at 10,000).
`docs/tables/block-001-s1-hmm-100k-native.txt`.

**Prediction, select split:**

| arm | 10,000 | 100,000 |
|---|---:|---:|
| S0 | 4.9595 | 4.0236 |
| S1-static | 4.9558 | 4.0238 |
| S1 | 4.9417 | 4.0210 |
| S1 − S1-static | −0.0141 | **−0.0028** |

**Generation:** 1,000 sequences each, seed 1, scored whole; sampler parity passes for all
three. `docs/tables/block-001-gen1k-100k.txt`.

| model | top-p 1.0: mean, token-weighted | top-p 0.9: mean, token-weighted |
|---|---:|---:|
| S0 | 5.694, 6.038 | 4.559, 4.774 |
| S1-static | 5.483, 5.816 | 4.535, 4.750 |
| S1 | 5.615, 5.913 | 4.503, 4.734 |
| Llama, 1 layer, 100,000 (unrestricted) | 4.649, 4.762 | |
| Llama, 4 layers, 100,000 (unrestricted) | 4.187, 4.236 | |

**Against the decision rules set before these runs:**
- **Weak scaling.** S1's prediction gain over the same-capacity static control shrinks from
  0.014 to 0.003, although the HMM itself is much better.
- **The static control performs as well on generation.** It is best unrestricted. S1 is best
  at top-p 0.9 by 0.03. The orderings disagree, and the differences are within noise.
- All three improve with data together (about 0.7 bits from 10,000), and all stay well
  above the 1-layer transformer at matched (unrestricted) sampling.

**Reading.** As one more predictor in the mixture, the HMM's contextual roles do not account
for the transformer's sentence construction, and their small prediction gain fades with data.
Two explanations remain:
- the roles are weak representations (a first-order HMM, one state per token);
- or roles pay off only as intermediate representations consumed by addressing and
  transformation (S2 and S3), which this does not test.

**Next:** a check of what the states represent, before S2.

## What the roles represent (`v5/hmm_probe.py`; `docs/tables/block-001-hmm-probe.txt`)

| check | 10,000 | 100,000 |
|---|---|---|
| states carrying mass (of 257) | 185 | 202 |
| mean posterior entropy | 0.31 bits | 0.40 bits |
| noun and verb uses of the same word get different roles (above 3x a split-half sampling baseline) | 1 of 1 testable | 7 of 7, all with different top states |
| subject number reflected in the predicted verb after "the NOUN" (was/were and is/are) | 7 of 12 pairs | 12 of 12 pairs |

- **At 100,000 sentences the roles carry grammatical information:** part of speech in context,
  and number.
- **They are nearly hard.** At 0.4 bits of entropy, each token sits almost entirely in one
  state. These are mutually exclusive states, not independently active features that can
  combine.
- **The information they carry is local** (number two words back), and the n-gram and class
  components already see it. As a separate predictor the HMM largely repeats them, which is
  consistent with the small prediction gain and no generation gain.
- **Next, per the reading above:**
  - test roles as intermediate features consumed by other operations, not as a predictor;
  - consider representations where several properties can be active at once;
  - dissect the working 1-layer transformer to see what a single block computes.

## Dissecting the working block: the 1-layer transformer at 100,000 sentences

**Matched sampling (top-p 0.9, 1,000 sequences;
`docs/tables/block-001-topp-matched-100k.txt`).**
- The 1-layer Llama scores 3.850 (token-weighted 3.936). Real sentences score 3.538.
- Q-LM S0 scores 4.559 and S1 4.503.
- Truncation closes only about a third of the gap seen unrestricted (about 1.0 bits): the rest
  is not tail mass.

**Training-time ablations** (trained from scratch; `transformer/train.py` with `LAYERS=0`, or
`ABLATE=attn|mlp`; `docs/tables/block-001-tf-L1-training-ablations.txt`):

| model | parameters | select bits/token | 0–1 | 2–4 | 5+ | generated (proxy, unrestricted, 300) |
|---|---:|---:|---:|---:|---:|---:|
| embeddings only | 1.09M | 6.051 | 6.005 | 6.313 | 5.965 | 9.01 |
| FFN only (no attention) | 1.29M | 4.988 | 5.388 | 5.064 | 4.859 | 6.90 |
| attention only (no FFN) | 1.16M | 4.184 | 5.209 | 4.081 | 3.965 | 5.04 |
| full 1-layer block | 1.35M | 3.958 | 5.142 | 3.861 | 3.697 | 4.65 |
| Q-LM S0 (v2, sentence-level) | | 4.024 | 5.132 | 3.893 | 3.794 | 5.69 |

- **The dissociation:** the attention-only model predicts real text worse than Q-LM S0 (by
  0.16 bits per token, including at 5 and beyond), yet generates clearly better sentences
  (5.04 against 5.69).
- **Q-LM's deficit is not its probabilities on real text. It is following its own output.**
  Every Q-LM component conditions on a short local window. On real text that predicts well,
  because the text is coherent anyway. In generation nothing carries the sentence so far,
  and it drifts. Attention, even without an FFN, reads the whole prefix by content.
- **Attention is most of the block's value for generation.** Without it the model is close
  to a bigram and generation collapses (6.90). The FFN adds a further 0.39.

**Inference-time ablations of the trained 1-layer model**
(`docs/tables/block-001-tf-L1-inference-ablations.txt`):
- full: 3.958;
- attention zeroed: 6.890;
- FFN zeroed: 12.205.

The trained network depends on both. These are far from its training distribution, so the
training-time ablations above are the cleaner reading.

**Caveat:** the judge is itself a transformer and may favour transformer-like output. A blind
human reading of Q-LM S0, attention-only and full 1-layer sentences is needed to rule that out.

**Implication for S2:** content-based addressing over the whole sentence prefix, reading
features (not successors) into a shared state: the role attention-only plays here. The
working graph has the machinery (address, read, write); until now it was used across
stories, with successor values.

## S1+S4a: signed decoding over the roles (10,000)

`docs/tables/block-001-s1-s4a-10k.txt`.

| arm | all | 0–1 | 2–4 | 5+ |
|---|---:|---:|---:|---:|
| S0, mixture | 4.9595 | 5.5915 | 4.9559 | 4.8019 |
| S0+S4a, signed | 4.9630 | 5.6031 | 4.9644 | 4.8014 |
| S1, mixture | 4.9417 | 5.5633 | 4.9410 | 4.7857 |
| **S1+S4a, signed** | **4.9169** | 5.5631 | **4.9036** | **4.7594** |

- With the roles present, signed decoding gains 0.025 over S1's mixture and 0.043 over S0,
  all inside the sentence (0.037 at positions 2–4, 0.026 at 5 and beyond).
- Without the roles, the same decoder gained nothing.
- **The gain is the interaction between a richer state and joint, signed decoding:** the
  shared-state block's premise.
- **Bits per token only, at 10,000.** Generation and 100,000 are the test (S2-joint, plan
  revision 3).
