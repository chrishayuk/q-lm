# QLM-FBLOCK v0: the embedding-native block at 100,000 sentences

**Setup.** No lexical predictors, no neural networks, no backpropagation. SVD-64 embeddings (E1;
training sentences only). The select split is development 1000-2999 (25,865 tokens). 1,000
unrestricted generated sentences per arm, scored by the same judge as before.

**Convergence.** Every arm's readout fit stopped on the gradient (≤ 7.4e-11 per position)
after the optimiser fix:
- non-improving steps are rejected;
- the fit stops only on a small gradient;
- the memory temperature is guarded against 0;
- one function scores and samples.

**Qualification at 10k:** batch and incremental states agree to 1.8e-13.

| arm | parameters | learning | bits per token | 5+ | top-1 calibration error | novel-context breaks [95%] | novelty | quality proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unigram | | | 7.881 | | | | | |
| F0 embedding only | 1.11M | 52s | 5.686 | 5.544 | 0.043 | 28.0% [26.9, 29.0] | 58% | 8.09 |
| F1 + attention | 1.66M | 82s | 5.515 | 5.349 | 0.047 | 28.2% [27.1, 29.5] | 58% | 8.10 |
| F2 + transformation | 1.79M | 202s | 6.306 | 6.150 | 0.101 | 37.2% [36.1, 38.2] | 70% | 9.05 |
| F3 full block | 2.40M | 181s | 5.772 | 5.597 | 0.083 | 32.7% [31.6, 33.8] | 64% | 8.46 |
| F3, random embeddings | 2.40M | 189s | 6.183 | 6.015 | 0.086 | 38.9% [37.8, 40.0] | 71% | 9.12 |
| lexical Q-LM, S0 signed | | | 3.983 | 3.750 | 0.014 | 18.8% | 20% | 5.13 |

**Findings:**
- **Learned embedding geometry matters:** F3 with learned embeddings beats random by 0.41 bits
  and breaks less (32.7% against 38.9%).
- **Attention helps prediction** (F1 against F0: 0.17 bits, 0.19 at 5+), but not generation.
- **The transformation hurts, in both comparisons:** F2 against F0 by 0.62 bits, F3 against F1
  by 0.26 bits. Its inputs are close to discrete (one embedding per word for F2), its values are
  averages of a 64-dimensional target, and its output enters a Gaussian readout that it
  violates.
- **As a language model the block is far behind:** about 1.5 bits behind the lexical model.
  Generation is word salad ("lily was and was for helping the found his - aid on every night .").

**The likely bottleneck, not yet tested: the readout.**
- F0 (one 64-dimensional embedding, decoded linearly) is a low-rank bigram, and is far worse
  than a lexical bigram would be.
- The shared-covariance Gaussian discriminant is a crude readout, and probably penalises
  non-Gaussian state blocks such as the memory's.
- **Next diagnostic:** the same states with a maximum-likelihood linear-softmax readout
  (convex; no hidden layers, no backpropagation).
  - If F0 to F3 improve substantially, the readout was the bottleneck.
  - If not, the representation is: the 64-dimensional target and the static embeddings.

**Also pending:**
- the transformation's target taken *after* attention (correct what attention left
  unresolved);
- alternating refinement of the embeddings, attention and memory from downstream utility.

## The readout diagnostic (100k; readouts fitted on the same 15,000 training sentences)

The maximum-likelihood readout is a linear softmax, convex, fitted by L-BFGS with no weight
penalty, early-stopped on development 0-999, and warm-started exactly at the Gaussian solution
(logits agree to 2e-14).

| arm | Gaussian readout | maximum-likelihood readout | calibration error (ML) |
|---|---:|---:|---:|
| F1 embeddings + attention | 5.722 | 5.016 | 0.017 |
| F3 full block | 5.972 | **4.885** | 0.012 |
| lexical bigram (measured) | | 4.989 | |
| lexical Q-LM, S0 signed | | 3.983 | |

- **The Gaussian readout was the largest bottleneck in v0:** 0.71 bits for F1 and 1.09 bits
  for F3.
- **Under the proper readout, the transformation helps.** F3 beats F1 by 0.13 bits; under the
  Gaussian readout it was 0.25 bits worse. The memory was useful but poorly decoded.
- **The embedding-native block beats the measured lexical bigram by 0.10 bits,** with no
  lexical predictors. It is still about 0.9 bits behind the lexical Q-LM and the 1-layer
  transformer.
- **At 10k**, F0 gains 0.35 bits from the ML readout (5.979 to 5.628; bigram 5.578).
