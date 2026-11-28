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
