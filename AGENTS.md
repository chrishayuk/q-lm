# Q-LM: instructions for agents

## Architecture (2026-12-08): read the engine's docs/architecture first

QLM is now graph-native **by requirement**. The canonical architecture and its principles are in the engine repository
(`qlm`): `docs/architecture/README.md` and `docs/architecture/principles.md`. Every experiment here follows them:
- **Use the engine.** Experiments call `import qlm` for every mechanism the engine has, and do not run a Python copy.
  Names in `qlm.transitional` must not be built on.
- **Answer the five questions** of principles.md §5 before building a mechanism:
  1. Its element.
  2. Shared state: no private stores.
  3. Common contracts: `Address`, `qlm_program::exec`, weighted selection.
  4. Allowed learning.
  5. Generality.

  A mechanism that cannot answer them is a labelled spike. It does not become a candidate.
- **No new Python wrapper layers over a candidate** (the cr1-em stack is the last one), no new private
  per-document stores, and no new gate families.

## Architectural principles (adopted 2026-12-02)

The canonical statement is in the engine's `AGENTS.md` (`qlm`). This copy applies to the experiments here; if
the two differ, `qlm`'s governs.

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
  engine (`~/chris-source/qlm` main, GitHub chrishayuk/qlm; experiments load its `target/pyrepr` build).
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

## Architecture and code placement (adopted 2026-12-02)

**`qlm` (chrishayuk/qlm, published) is the QLM engine, the implementation of QLM. This repository
(`q-lm`) is experimentation only.** Rust holds the machinery, model state holds what is learned,
and the experiments here discover and evaluate mechanisms. Engine layout and rules: `qlm`'s
`README.md` and `AGENTS.md`.
Review and open naming issues: `docs/architecture/review-2026-12-02.md`.

- **Engine (Rust):** qualified, general mechanisms only. Two tracks:
  - the language model: `qlm-block` (inference; `fit` for learning; HMM; readout), `qlm-wgraph` (working graph, its types and its signed decoder);
  - computation: `qlm-alu` → `qlm-store` → `qlm-step` → `qlm-program` (what an acquired program
    is) → `qlm-synth` (how programs are acquired).
  - Shared: `qlm-format`, `qlm-metrics`. Avoid crate proliferation: modules first.
- **Knowledge is data.** Never write an acquired algorithm, task or learned summary as code. Record
  where any summary came from (supplied, inferred, formally verified).
- **This repository:**
  - experiments, generators, benchmarks and analysis;
  - Python prototypes of mechanisms. Each docstring names the `qlm` module it prototypes, or
    that now implements it. A prototype is a parity reference, not an implementation of QLM.
  - the Z3 reference learner; Lean proofs;
  - comparators (`transformer/`) and judges (`tools/`).
  - No Rust here: engine code and Rust experiments live in `qlm` (the grammar learners moved
    there as `qlm-grammar` on 2026-12-02).
  - Historical Python files are not moved: recorded commands must keep working.
- **Porting:** port established mechanisms only. Qualify against the Python reference (parity),
  then call the engine from new experiments rather than the Python copy.
- **Tests:** every engine mechanism has tests of its contract, error cases and limits, plus parity
  or property tests where a reference exists.
- **Files and names:** small files (aim under ~500 lines). Names say what something does, and no
  name means two things.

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
