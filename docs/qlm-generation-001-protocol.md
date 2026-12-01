# QLM-GENERATION-001: does learned attention's predictive gain show in generated sentences?

**Status:** frozen 2026-11-30T22:59:55Z, before any generation, after review by the research session
(three additions: the J1/J2 sign rule for BC − TF-ATT-1, the unigram floor, and the self and
length-matched J1 readings). The qualification checks in section 4 were run before freezing; they
measure reproduction of recorded scores, not generated text.

**Scope:** development only. Prompts come from dev 0-999. Select (dev 1000-2999) is used only to
check that each model reproduces its recorded scores. confirm5 is sealed.

**The question.** At 100k sentences, learned attention improves Q-LM's select loss, and the arms
are ordered:

| arm | select (bits per token) | source |
|---|---|---|
| U-100k: uniform attention, readout refit | 4.8069 | ATTENTION-SCALE-001 |
| B-100k: query-dependent distance bands (68 parameters) | 4.6790 | ATTENTION-SCALE-001 |
| BC-100k: bands + per-word content (357 parameters) | 4.6474 | ATTENTION-SCALE-001 |
| TF-ATT-1: one attention-only layer, one head (3-seed mean) | 4.472 | BLOCK-PARITY-001 |
| TF-ATT-4: one attention-only layer, four heads (3-seed mean) | 4.176 | BLOCK-PARITY-001 |

Does that ordering carry over to the sentences each model generates, under identical prompts and
sampling? And does BC's 0.175-bit deficit to TF-ATT-1 show in generation?

**Out of scope, stated in advance.** Every model here is sentence-level: it is trained and run one
sentence at a time, and starts afresh at each sentence. Continuity across sentences, and keeping
a character or object from one sentence to the next, cannot be measured with these models and is
not claimed either way. Testing it needs story-level context, which would be a separate experiment.

**Qualification carried over:** U, B and BC use early-stopped, unpenalised readouts. Their select
scores depend on the readout's starting point by about 0.05 bits (LEARNING-CURVE-001 section 7).
Generation from them carries the same qualification. The penalised-readout versions may replace
them after that revision qualifies; this protocol would then be re-run on them unchanged, as a new
dated run.

## 1. Models (fixed)

| arm | checkpoint | id |
|---|---|---|
| U | `ckpt/fblock-F1-100k-att-uniformU`, derived for this protocol from `runs/attnscale/100k/U-W.npy` with `v6/ckpt.py derive` (softmax over every earlier word, M = 0, bb = 0, qb = 0) | df47df9e… |
| B | `ckpt/fblock-F1-100k-att-learnB` | 7cfdaaeb… |
| BC | `ckpt/fblock-F1-100k-att-learnBC` | 43e608f2… |
| TF-ATT-1 s1, s2, s3 | `data-ts/llama-L1-nomlp-H1-sel-100000-s{1,2,3}.pt` | |
| TF-ATT-4 s1, s2, s3 (reference) | `data-ts/llama-L1-nomlp-sel-100000-s{1,2,3}.pt` | |
| UNI (floor) | `v6/fblock.py`'s reference unigram, p(c) = (n_c + 0.5) / (N + 0.5 V1) over `train.txt[:100000]`, END included. It ignores the prompt | |

**Readouts:** U, B and BC use ATTENTION-SCALE-001's early-stopped, unpenalised readouts, not the
penalised readouts under exploration in LEARNING-CURVE-001. If a penalised readout replaces them,
GENERATION-001 is re-run in full, as a new dated run. It is not patched.

**Execution:**
- Q-LM: the native engine through the `qlm` CLI (qlm `cli/block-score`, built from main 3d36654
  plus the `score` subcommand), `qlm block generate` and `qlm block score`, one thread
  (`RAYON_NUM_THREADS=1`).
- Transformers: `transformer/train.py`'s model class and ablation patch rebuilt in
  `v6/gen001.py`, the state dict loaded strictly, on MPS; PAD and the start symbol masked exactly
  as `train.py`'s `predict`.
- The host's other work (LEARNING-CURVE-001's qualification, `v6/ro_qual.py`) has priority. Every
  step heavier than a few seconds records its UTC start and end in `docs/tables/gen001.log`.

## 2. Generation (fixed)

**Prompts:**
- **P (prompted):** the first 100 sentences of dev 0-999 with at least 8 tokens, in file order.
  The prompt is each one's first 3 tokens.
- **E (empty):** 100 generations from the start of a sentence, with no prompt.

**Sampling, identical for every arm:**
- ancestral sampling from the model's full next-token distribution: temperature 1, no top-k, no
  top-p (truncation would change models with different tails differently);
- 4 samples per prompt in P and 100 in E, per arm and per seed of the transformers;
- stop at END or at 40 generated tokens (the cap is counted, not hidden);
- a fixed seed per (arm, prompt): Q-LM `--seed 1000 + prompt index` (splitmix64 in the CLI);
  transformers `torch.Generator` seeded 1000 + prompt index. E uses seed 9000.

A unit is the generated continuation, not the prompt.

## 3. Measurements

**Judge, fixed in advance:**
- **J1 (primary):** `data-ts/llama-100000-s1.pt`, the 4-layer, 4-head transformer with MLPs,
  trained on train-100000 (held 4.0289 bits). It is in neither comparison. J1 scores each
  continuation given its prompt, in bits per token, END included.
- **J2 (secondary, out of domain):** GPT-2 small (`openai-community/gpt2`, local cache). It scores
  the continuation given the prompt, as text joined by single spaces, in bits per *word*: GPT-2's
  token log-probabilities summed over the continuation, divided by its word count. That puts every
  arm on the same word units.

**Calibration and length (added at review, before freezing):**
- **J1-10:** J1 over the first 10 continuation tokens only (all of them if shorter, END excluded).
  This length-matched reading catches an arm scoring well by stopping early.
- **Self:** each arm's own log2 cost of its continuations given the prompt, per token, END
  counted when generated. It's reported next to the judges, as a calibration check.
- **Floor:** UNI's samples, scored by the same judges, mark the bottom of each judge's scale.

**Also reported, per arm:**
- distinct-1 and distinct-2 over all continuations (types over tokens);
- the within-sentence repeated-bigram rate;
- the end rate (END before the cap) and mean length;
- the `<unk>` rate.

**A blind reading set:** 20 continuations per arm (transformers: seed 1), drawn at random with
seed 42 from P, shuffled together. The arm labels go in a separate key file. It is for a person to
read; no automated reading of it is reported.

## 4. Qualification (run before this protocol was written)

- **Q-LM engine scores, per token on select, against the recorded arrays:**
  - BC `runs/attnscale/100k/BC-100k.tok.npy`: 4.647408, max gap 0.0;
  - B `B-100k.tok.npy`: 4.678982, max gap 0.0;
  - U `U.tok.npy`: 4.806928, max gap 0.0.
- **Transformers, loaded by `v6/gen001.py qual`** (required: 1e-4 bits mean and 1e-3 maximum
  per token, float32 on MPS), all passed at 2026-11-30T22:57Z with a gap of 0.0, mean and maximum:
  - TF-ATT-1 s1, s2, s3: 4.473860, 4.495645, 4.445494 (mean 4.4717);
  - TF-ATT-4 s1, s2, s3: 4.184287, 4.179988, 4.164503 (mean 4.1763);
  - J1 on all of dev: held 4.028884 against a recorded 4.028884.
- **Q-LM sampling:** `qlm block generate` samples from the same distribution as the engine's
  `Session`, which the `Model::explain` contract tests check against it to 1e-14. The engine's
  per-token costs reproduce the recorded arrays exactly (above).

The harness is `v6/gen001.py`: `qual`, then `gen`, which refuses to run unless this protocol's
status says frozen, then `score`.

If any check fails, stop and revise this protocol, dated.

## 5. Readings (registered)

The unit of resampling is the prompt: 95% bootstrap intervals over the 100 P prompts, 10,000
resamples, paired across arms. A difference **counts** if its interval excludes 0 and its size is
at least 0.05 bits per token on J1. That is the repository's threshold, applied to the judge's
units.

1. **BC − U on J1 (P):** does learned attention improve generated sentences?
2. **B − U and BC − B on J1 (P):** how much of any improvement is distance, and how much content?
3. **BC − TF-ATT-1 on J1 (P), against the 3-seed mean:** does the select deficit show in
   generation? Each seed is also reported. J1 is itself a transformer and may favour
   transformer-like text, so this reading **counts only if J1 and J2 agree in sign**, as well as
   meeting the J1 criterion.
4. **Ordering:** does the order of the five arms on J1 match their order on select? Spearman's
   rank correlation over the five, descriptive.
5. **Robustness:** readings 1 to 3 on J2, on J1-10 and on E. A J1 result that J2 reverses is reported as
   judge-dependent, not as a finding.

**Guard against degenerate text:** a J1 gain does not count as better generation if the arm's
distinct-2 falls by more than 0.05, or its end rate by more than 0.10, against the arm it is
compared with. Low judge cost can come from short or repetitive text.

**Not readings:** individual "good" samples. Samples chosen for a video are labelled as selected,
with the arm, seed and prompt, and the distribution they come from is reported alongside them.

## 6. Outputs

- `docs/stories/gen001/<arm>[-s<seed>]-{P,E}.txt` and `.meta.jsonl` (prompt index, seed, tokens,
  stopped);
- `docs/tables/gen001.{json,log}`;
- `docs/stories/gen001/blind.txt` and `blind-key.json`;
- `docs/results/generation-001.md`.

## Amendments

- **2026-11-30T23:05Z, analysis crash only.** The first `score` run printed readings 1 to 3 and
  their robustness checks, then crashed computing reading 4: the unigram floor (UNI) was included
  in the five-arm rank correlation. Fix: rank only the five arms, as registered. No reading,
  threshold, judge, sample or seed changed. The scoring is deterministic, so the re-run reproduces
  the printed readings.
- **2026-12-01T00:17Z, Amendment 1, registered before it was run: a refit-matched U.**
  - **Why:** the original U arm had one readout fit, while B and BC had three rounds of refits. The research session's refit-matched U-100k (`ckpt/fblock-F1-100k-att-uniformU-refit3`; select 4.7547; `docs/tables/u100k-refit3.json`) removes that confound.
  - **What changes:** U is regenerated from that checkpoint with the same prompts, seeds and sampling, and every reading is recomputed with it. B, BC, the transformers and the unigram are deterministic and unchanged, so their recorded outputs are reused byte for byte.
  - **Outputs:** `docs/stories/gen001-amend1/` and `docs/tables/gen001-amend1.{json,log}`, with `AMEND=1` in `v6/gen001.py`.
  - **The original results are not changed.** Readings 1 and 2 and the ordering are reported from Amendment 1 beside them. Thresholds, judges and guards are as registered.
