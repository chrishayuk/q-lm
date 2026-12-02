# Q-LM: instructions for agents

## Architectural principles (adopted 2026-12-02)

Q-LM is a statistical, graph-native language-model research programme. Its objective is to recover transformer
capabilities through alternative computational and learning mechanisms, **not to recreate a conventional neural
network using different libraries**. Framework independence (no PyTorch, JAX, TensorFlow, etc.) does not by itself
establish compliance: a learned affine map followed by an activation is a neural layer whether it is written in
PyTorch, NumPy or Rust.

### Permitted mechanisms

- Corpus statistics and statistical estimation (e.g. PPMI).
- Matrix and tensor factorisation (e.g. SVD, NMF).
- Probabilistic latent-variable models: HMMs, expectation maximisation (Baum–Welch), Bayesian inference.
- Graph operations and associative memory.
- Explicit bilinear addressing, softmax-normalised retrieval weights, and weighted reads.
- Log-linear prediction (the penalised readout) and statistical regularisation, including soft weight tying.
- Explicit feature interactions and conjunctions (e.g. element-wise products of named quantities).
- Local gradients, numerical optimisation and alternating learning. This includes local attention credit through a
  frozen readout: the chain rule across one frozen stage, alternating with the readout fit.

### Excluded from the primary architecture

- Conventional multilayer neural networks.
- Learned affine/activation hidden-layer stacks, and fixed random activation layers feeding a learned map
  (random-feature networks).
- Neural FFNs and MLPs.
- End-to-end neural backpropagation.
- Neural embedding models or transformer-derived features.
- Distillation from existing neural language models.

Neural mechanisms may exist only as **explicitly labelled experimental comparators** (the TF-ATT baselines in
`transformer/`) and **external evaluation tools** (the J1 Llama judge, the J2 GPT-2 judge, `tools/gram_proxy.py`,
`tools/mp_score.py`). They never feed a Q-LM model's training, features or inference.

### Status of existing experimental code (ruling of 2026-12-02)

| mechanism | status |
|---|---|
| PPMI-SVD embeddings, HMM occurrence roles (EM), bilinear addressing, softmax attention, weighted reads, penalised log-linear readout, local attention gradients, soft weight tying, element-wise interaction features | keep |
| learned tanh gates (`v6/explore_integrate.py`, G1/G2) | archived negative result; do not promote |
| shared ReLU corrections e + A·relu(P e) (`v6/explore_shared.py`, SI/SV) | excluded: effectively a shallow neural network; result preserved |
| random-feature ReLU arms T3/T3s (`v6/ctx10k.py`) | excluded from the active queue; never run |
| conventional FFN | comparator only |

Do not delete historical experiments or alter their recorded results.

### Audit requirements

- Document the mathematical mechanism and the learning procedure of every new model component (in the script's
  docstring and in its protocol or results document).
- Review architectural compliance against this section before promoting a mechanism or merging it into the primary
  engine (`~/chris-source/qlm-engine-track`, GitHub chrishayuk/qlm).
- Keep model training and inference dependencies separate from transformer benchmarks and external neural judges.
  No module on a Q-LM model path (representations, attention, readout, checkpoints, engine) may import a neural
  framework or load neural weights.
- Add automated dependency checks where practical, but remember that framework independence alone does not
  establish architectural compliance.

### Public language

Say: Q-LM avoids conventional neural-network architectures and end-to-end neural training, and learns with
statistical estimation and local optimisation. It is **not gradient-free**.

| claim | defensible? |
|---|---|
| No neural-network framework required for Q-LM learning | yes (source audit of 2026-12-02) |
| No conventional multilayer neural network | yes, for the reported best architectures |
| No end-to-end backpropagation | yes |
| No learned neural-style hidden layers | yes, for the reported best architectures |
| No gradients | **no** |
| No backpropagation of derivatives whatsoever | **no** (local attention credit uses the chain rule through a frozen readout) |
| No matrices or learned parameters | **no** |

Do not claim that Q-LM cannot be represented as a neural network: many statistical models can be written in
neural-network notation. The distinction is how the mechanisms are constructed, how knowledge is represented, and
how parameters are learned.

## Standing research rules

- **Splits:** keep confirm5 sealed. Make choices on dev 0-999 only; select is for reading, and repeated
  consultation of select must be acknowledged. Never promote exploratory results; preserve negative and incomplete
  results.
- **Scope:** one block and one attention channel, unless multiple blocks are separately authorised. Multi-hour
  workloads need explicit approval.
- **Wording:** follow the registered comparison criteria (for example, "comparable to four-head attention" unless
  parity or superiority criteria are met). Keep retrieval-eligible prediction separate from identity-specific
  copying.
- **Engine:** the native Rust engine is the primary numerical path; no silent NumPy fallback. Record the backend in
  every manifest. Replace a loaded engine `.so` only by copy then `mv`, never during experiments; dev builds go to
  `target/pyrepr-dev`.
- **Jobs:** bound every job and wait loop (`perl -e 'alarm N; exec @ARGV' …`). Avoid CPU oversubscription, and
  coordinate with any other session working in this repository.
- **Distribution:** checkpoints stay local (`ckpt/` is git-ignored). Do not publish notebooks or model checkpoints.
- **Git:** commits carry no attribution trailers.
