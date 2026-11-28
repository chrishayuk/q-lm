# QLM-BLOCK-001 plan: one graph-native block that builds sentences

Written before any code, after WORKING-GRAPH-001 to 003 (`docs/results-qlm-working-graph-*`).

## Why

- **Story-level retrieval works; sentence construction does not.**
  - At 100,000 sentences, identity and conjunction add 0.018 bits on dev, all of it at
    sentence starts.
  - The stories keep their characters but stay ungrammatical.
- **The same data and the same word vocabulary are enough for a transformer.** The
  sentence-level Llama baseline (`data-ts/llama-100000-s1`: 4 layers, about 2.1M
  parameters, 187 seconds of training, no story context) writes grammatical sentences.
- **Depth has not helped on top of the current operations.** Every second pass gained
  nothing, and D stays flat across eight times the lift data.
- **LARQL-QLM-GROUP-001** (synthetic grammar families, correlational): in custom
  transformers, 76 to 81% of the measured grouping improvement happens in feed-forward
  steps, before later attention reads the result.

So the question changes. It is no longer whether successive operations help. It is:

> Can one graph-native block build the contextual representations needed to predict
> inside a sentence, as well as a same-data transformer does?

## The sentence-level track

- **Unit:** single sentences, scored alone (no story components), as the Llama baseline
  sees them. Story retrieval stays in the full model and is added back once the block works.
- **Data:** 10,000 training sentences for development cycles; 100,000 for the reported
  arms. Select split; confirm4 untouched.
- **Reference:** the same-data, same-vocabulary sentence-level Llama, scored on the same
  tokens (`tools/sentence_diag.py`), and its 1-layer control (`llama-L1`).
- **Measured by position in sentence** (0, 1, 2, 3, 4, 5–9, 10+), target frequency band,
  and in total.
- **Grammar probes:** held-out prefixes grouped by construction (coordination after "and";
  number agreement after a plural subject; verb form after "wanted to"; an object after
  "gave X a"). They are scored by the probability of attested continuations against
  minimally different unattested ones, built from the dev set by rule and fixed before
  any arm runs.

## The block, in stages (each a separate arm; isolated, not stacked blindly)

| arm | adds | the LARQL-informed question |
|---|---|---|
| S0 | v2 sentence-level (5-gram, classes, composite keys) | the baseline |
| S1 | **contextual roles**: each token's role is a distribution over K hidden states given the sentence so far (an HMM learned by Baum-Welch, EM by counting), not a static class | does contextual grouping, kept beside the word, improve prediction inside sentences? |
| S2 | S1 + **local addressing**: earlier nodes in the sentence addressed by (role, relative distance), reading their roles and words (not their successors) onto the current node | does transporting enriched features locally help? |
| S3 | S2 + **transformation**: conjunctions of the current role with transported features, written as new features | does building features before decoding help? |
| S4 | S3 + **signed decoding**: one log-linear decoder over all accumulated features, weights fitted by iterative scaling (expected against observed feature counts) | does suppression help? |

Notes on the choices:
- **S1 is the "embedding plus early grouping" step.** The role is a soft, contextual,
  multi-valued feature on each node. It is learned by EM, which Q-LM already uses.
- **S2 reads features, not successors.** WG-001's addressing rewarded the successor; here
  the address is learned for what the decoder gains from what it reads.
- **S4 is the first non-mixture decoder.** Iterative scaling fits a maximum-entropy model
  from counts. It is not backpropagation (no gradient flows through earlier stages), but it
  is an iterative fit. **This is a decision for the programme, flagged here before code.**
  Without S4, signed evidence is not tested.

## Criteria

- **The block helps inside sentences:** the best S arm is below S0 by at least 0.05 bits on
  positions 2 and later at 100,000.
- **It closes the gap:** the gap to the same-data Llama on positions 2 and later is halved.
- **Grammar probes:** the best S arm beats S0 on at least three of the four construction
  groups.
- **Generation:** sentences from the best S arm, scored by the same-data Llama as a
  grammaticality proxy, are better than S0's, and are read blind.
- **Each stage isolated:** a stage counts only if it beats the previous one by at least
  0.01 at 100,000.

## Engine

- Counting and graph walks run in the native engine where its semantics already match
  (addressing, writes, lift counting).
- The HMM forward pass and iterative scaling are prototyped in Python first.
- Short cycles at 10,000 sentences.

## Not in this experiment

- Story-level retrieval (added back after).
- Subword tokenisation: the same-data transformer shows it is not needed for grammar at
  this size; it remains a later experiment, measured in bits per byte.
- Depth (more than one block).

## Revision 1 (after review, before any code)

**S4 is approved.** The rule is no neural networks and no backpropagation, not no
iteration. EM, iterative scaling and other fitting of a decoder are allowed. No gradient
flows through the graph's earlier operations.

**S4 in two forms, cheapest first.**
- **S4a, component-level signed decoding.**
  - P(y) ∝ exp(Σ_j w_{j,b} log P_j(y)), with one signed weight per component j and
    position bucket b.
  - The weights are fitted by Newton's method on the fit split (development 0 to 999).
    This is a convex problem in about 200 weights, and the components are held fixed.
  - Negative weights let a component's evidence count *against* a token.
  - The full distributions come from `v2/generate.py`'s component code, whose
    scorer-to-sampler parity holds to 4e-16.
- **S4b, feature-level maximum entropy.** Weights on (feature value, next token) pairs
  over the block's accumulated features, fitted by iterative scaling on training stories.
  It is costlier, and comes after S4a, in the engine.
- **S4 tests signed decoding, not signed intermediate writes.** Signed writes inside the
  block remain a separate question.

**New arms:**

| arm | what | the question |
|---|---|---|
| S0+S4a | the baseline's components, signed log-linear decoding instead of the mixture | does the decoder alone fix much? |
| S1+S4 | contextual roles with signed decoding, no addressing | do grouping and signed decoding work together without retrieval? |
| S1-static | a static class model with as many classes as the HMM has states | does contextual grouping matter, beyond capacity? |

**Stages are fitted and judged together.** Each stage is reported, but none must improve
prediction on its own before a later stage may consume it. Requiring that is how WG-001 to
003 could only find operations that predict directly. The criterion of 0.01 per stage is
replaced by the arms above: each stage's contribution is read from the controls (S1 against
S1-static, S2 against S1, and so on) inside the full block.

**The block's interface.** The block produces a representation (the node features after
grouping, addressing and transformation). It does not produce a probability. The decoder sits
outside it. A second identical block must be able to read the first block's output (checked
by construction, not by gain).

**Two further criteria:**
- **Contextual representation:** the same word gets different role distributions in
  different contexts. Measured as the mean divergence between each frequent word's role
  posteriors across its occurrences, and for words that occur as both noun and verb
  ("walk", "play", "help", ...).
- **Composability:** a second block runs on the first's output without any change to
  either.

**Order of work:** S0, then S0+S4a (does the decoder alone help?), then S1 and S1-static
(HMM), then S1+S4, then S2 and S3. All at 10,000 sentences first.

## Revision 2: the target, measured (before any block result)

The diagnostic against the same-data, sentence-level Llama, on 25,865 select-split tokens at
100,000 sentences (`docs/tables/sentence-diag-100k.txt`), with Q-LM the integrated model
(B3 + D + identity + conjunction), 3.791 against Llama's 3.760:
- Q-LM wins at sentence starts (position 0: −0.69 bits), on rare targets (rank 501 and
  beyond: −1.08) and on targets already seen in the story (−0.24). This is story memory.
- **Q-LM loses at positions 5 and beyond** (62% of tokens): +0.17 to +0.19 bits per token.
- **It loses on the 50 most frequent target words** (54% of tokens): +0.28 bits per token,
  about five times the whole gap.

**The block's primary criterion is therefore stated on those groups.** The best S arm
must reduce Q-LM's bits on positions 5 and beyond and on top-50 targets, each by at least
half its gap to the same-data Llama, at 100,000 sentences. The block is measured
sentence-level (against Llama on the same tokens), and then with story memory added back.
