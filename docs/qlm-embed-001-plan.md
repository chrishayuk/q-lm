# QLM-EMBED-001: a learned feature space, without neural networks

Written after S3.0's negative result, before any embedding code or result.

## Why

Every mechanism so far computes over word identities with discrete labels attached: one
class, one HMM role, and the read words. A transformer instead maps each token into a learned
space where many overlapping properties are active at once, and almost all of its computation
happens there.

Today's results point at that difference:
- **Addressing:** class-level relevance raised coverage from 31% to 51%, but not reliability.
  Exclusive classes generalise coarsely.
- **Rules:** S3.0's 24.4 million counted conjunctions of words, classes and roles added
  nothing. They are more lookups over the same identities, not new features.
- **Decoding:** sharpening alone recovered most of the decoder's generation gain. More evidence
  of the same kind is not what is missing.

**The hypothesis.** Q-LM lacks the embedding layer: a representation in which a word is a
sparse set of shared learned features, so relationships learned for "dog" transfer to "puppy".
Words should be Q-LM's input and output, not its internal language of computation.

## Stage E1: learn static embeddings from corpus statistics (training sentences only)

Contexts are separate left and right neighbours within a window of 2, so that word order
(syntax) is kept.

| method | form |
|---|---|
| baseline | the existing hard classes (256; exclusive) |
| PPMI + truncated SVD | dense, d = 32, 64, 128, 256 |
| non-negative factorisation (NMF of PPMI) | additive, d = 32, 64, 128, 256 |
| sparse | NMF codes truncated to the top k = 8 features per word (k reported) |

**Reported:**
- **Cost:** storage and learning time.
- **Neighbours,** for a fixed probe list chosen now: dog, puppy, cat, ran, jumped, happy, sad,
  she, he, mom, ball, park, big, quickly, said. This is qualitative.
- **Feature-sharing check:** for pairs that the hard classes separate but that should share
  properties, such as dog and puppy, the embedding similarity, reported against random pairs.

## Stage E2: consumers (the test of whether the substrate helps)

**E2a: feature-addressed attention.**
- **Relevance** becomes a bilinear function of the embeddings, R(a, k) = e_a^T M e_k.
- **M** (d × d) is fitted by weighted least squares to S2's cross-fitted gain table: the gains
  from half B of the training sentences, on pairs counted on half A.
- **This generalises to pairs never measured.** Every word pair gets a relevance; the read is
  still the addressed word.
- **Reported:** coverage after novel contexts, against the word head (31%), the class head
  (40%) and both (51%); then the S2 criteria (breaks with intervals, novelty, quality).
- **The read budget is matched** to the controls' 4 nodes.

**E2b: a distributed predictor.**
- **The model:** P(y | a) = Σ_f q(f | a) P(y | f), where a word's soft membership over features
  comes from its embedding (NMF codes, normalised). P(y | f) is fitted by EM: an aggregate
  Markov model with multiple membership.
- **A second-order form** uses the features of the previous two words.
- **It enters the signed decoder as a feature,** and its utility is measured on the disjoint
  partition (development 3000-4999), as S3.0 was.

**E2c (only if E2a or E2b gains): features as graph values.**
- Each node carries its top-k features as feature types.
- Attention addresses them, and S3-style rules combine features rather than identities.
- This is where transformation over the learned space begins (S3.1 in the new substrate).

## Criteria

- **E1 gates nothing.** It is the substrate, and is reported for inspection.
- **E2a passes** if coverage after novel contexts rises above 51%, and the break rate's upper
  95% bound sits below S2-multi's point estimate (20.5%), with novelty held.
- **E2b passes** if it gains at least 0.003 bits on the disjoint partition.
- **Both are tested against matched controls:** random embeddings of the same dimension and
  sparsity, and the hard classes.

## Not in EMBED-001

- **Contextual embeddings** (representations updated through the sentence): that is the
  persistent-state work, after a static substrate exists.
- **Joint learning of representations and the operations that consume them** (alternating
  optimisation): this is the credit-assignment problem, named here and deferred until the
  static substrate shows value.
- **Tokenisation changes:** words are kept, so tokenisation does not confound the comparison.

## Roadmap after EMBED-001

| stage | what is learned |
|---|---|
| embeddings (this plan) | a static sparse feature space |
| persistent feature state | features carried across tokens and updated by rules |
| learned transitions | when each feature activates, persists or is removed (construction completion) |
| joint learning | representations and the operations that consume them, by alternating estimation |
| controlled compositional tests | generalisation beyond memorised patterns |

## Revision 1 (before any E2a result)

**E2c no longer waits for E2a or E2b.** The three stages test different things, and a
representation can be useless alone yet valuable to an operation that consumes it.

| stage | embeddings as |
|---|---|
| E2a | addresses (finds nodes, then reads words: a control, not the target architecture) |
| E2b | predictors |
| E2c | computational state (the experiment that matters most) |

**E2a reporting additions:**
- precision beside recall. The random control already flags 82% of useful pairs as positive,
  so recall alone does not show selection;
- relevance ranking and coverage, all against the matched random-embedding control.

The 10k changes to the relevance target (the positive part of the gain, plus bias terms) are
exploratory and recorded as such.

**The bottleneck is not assumed.** The weak ranking (rank correlation about 0.13) may come from
any of:
- the dimension;
- the static embeddings;
- the objective (co-occurrence is not relevance);
- the bilinear form;
- the word-decoder-derived targets;
- noisy per-pair gains.

E2a does not sweep dimensions or estimators.

## E2c: the embedding-native block (v0)

**What v0 is, precisely: an embedding-based contextual transformation, added alongside the
lexical model.** It is not yet an embedding-native block:
- **It is additive.** Its four code features join the existing decoder (the 5-gram, context
  keys, class models and S2's word reads), which they do not replace.
- **The history is recomputed,** as a decayed sum of static embeddings, not carried forward as
  an evolving state.
- **The codes are not graph state.** They are computed in Python and passed to the decoder;
  they are not written into graph state, so no later operation consumes them yet.

**Next, if v0 shows value:**
- **The codes become graph values.** A second attention operation addresses them, and a second
  transformation consumes them; depth then has a purpose.
- **Learned state transitions replace the fixed decay,** deciding what persists.
- **An embedding-only decoder arm** tests the substrate without the lexical features.

**1. Enter.** Each node's state starts as its word's embedding e(w) (svd-64; nmf-64; a random
control of the same shape).

**2. Persistent state.** A decayed history of the sentence so far, carried forward node to node:

    h_t = Σ_{j < t-1} γ^(t-1-j) e(w_j), normalised (γ = 0.7)

**3. Attention reads embeddings, not words.**
- r_t = Σ_b α_b e(b), over S2-multi's reads.
- These reads cover 51% of nodes after novel contexts; reusing them keeps addressing fixed, so
  the change is what is *read*.

**4. The contextual state** s_t = [e(w_{t-1}); e(w_{t-2}); h_t; r_t] is written into the node.

**5. Transformation: learned construction states.**
- **What:** G = 4 codebooks, each a k-means quantiser (K = 1,024, fitted on training positions)
  over one view of s_t:
  - (current, previous);
  - (current, history);
  - (current, read);
  - all four together.
- **Why it is distributed:** each node then carries 4 overlapping learned discrete features,
  learned abstractions of its contextual embedding.
- **Writable:** they are graph values that a later operation can address. This is S3.1 in the
  new substrate.

**6. Decode.**
- Each codebook's code gives counted evidence, log P(y | code) − log P(y | a), in the
  structured form.
- All four enter the signed decoder (both decoders stay selectable).
- Words reappear only here.

**Controls:**
- random embeddings (the same shapes, the whole pipeline);
- no history (h = 0);
- no read (r = 0);
- the S2-multi base.

**Criteria:**
- the S2 generation criteria: the break-rate interval below S2-multi's point estimate of
  20.5%, with novelty held;
- beating the random-embedding control;
- prediction is reported, but no intermediate stage has to improve prediction before the next
  stage can consume it.

**Deferred and named:**
- refining the embeddings by downstream utility (alternating estimation: re-fit E so that the
  codebooks' evidence improves). This is the joint-learning step;
- deeper blocks that address the codes.
