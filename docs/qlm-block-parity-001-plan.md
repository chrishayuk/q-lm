# QLM-BLOCK-PARITY-001: what does one Q-LM block lack against one transformer block?

**Status: revision 1, frozen (see the end). No substantive run before this freeze.**

## Why

FBLOCK's single block (F3) is 0.93 bits behind a one-layer transformer at 100k. Adding blocks
before understanding that gap risks stacking a block that is weaker at every stage. The
routing-credit series (FBLOCK-TRACE-001, D1-D5c) is closed. This experiment asks which
computational capability the block is missing, measured as aggregate prediction loss on the
same tokens.

## What already exists (select split, dev 1000-2999, 25,865 tokens, 100k sentences)

| model | bits/word | 0-1 | 2-4 | 5+ | parameters |
|---|---:|---:|---:|---:|---:|
| unigram | 7.881 | | | | |
| TF embeddings and output only (L0) | 6.051 | 6.005 | 6.313 | 5.965 | 1.09M |
| FBLOCK F0 (*Gaussian* readout) | 5.686 | 6.056 | 5.815 | 5.544 | 1.11M |
| FBLOCK F2 (*Gaussian* readout) | 6.306 | 6.597 | 6.529 | 6.150 | 1.79M |
| lexical bigram | 4.989 | | | | |
| TF FFN only | 4.988 | 5.388 | 5.064 | 4.859 | 1.29M |
| FBLOCK F1 (ML readout) | 5.016 | 5.465 | 5.093 | 4.875 | 1.66M |
| FBLOCK F3 (ML readout) | 4.885 | 5.381 | 4.865 | 4.768 | 2.40M |
| TF attention only (4 heads) | 4.184 | 5.209 | 4.081 | 3.965 | 1.16M |
| lexical Q-LM S0 (v2) | 4.024 | 5.132 | 3.893 | 3.794 | |
| TF full one-layer block (4 heads) | 3.958 | 5.142 | 3.861 | 3.697 | 1.35M |

Sources: `docs/tables/fblock-*-100k.txt`, `docs/results-qlm-block-001-interim.md`.

**Preliminary reading (to be tested, not concluded):**
- F3 already beats the FFN-only transformer.
- F3 is 0.70 bits behind attention-only. The gap is largest inside sentences (5+: 0.80) and
  smallest at the start (0-1: 0.17).
- **The weak component looks like contextual retrieval:** attention adds about 1.87 bits to the
  transformer (L0 → attention only), much more than the Q-LM block gains from its attention.

**Why that cannot yet be concluded:**
1. F0 and F2 have only the Gaussian readout, so Q-LM's components cannot be compared with
   the readout held fixed.
2. Head count has never been varied.
3. Only one data size has been measured.
4. Only one transformer seed has been run.
5. There are no per-token breakdowns beyond position.

## Data roles (fixed now)

- **Training:** `data-ts/train-N.txt`, with N ∈ {1,000, 10,000, 100,000} sentences.
  - Each model's own early stopping stays inside its training-side data: the transformer's held
    tenth of training; FBLOCK's dev 0-999 fit split, as it always has.
- **Development (every comparison and any choice):** the select split, dev 1000-2999.
- **Sealed confirmation: confirm5,** built fresh before any run and never read until the
  protocol is frozen.
  - TinyStories validation stories 3,000-3,999, prepared by `tools/ts_prep.py`.
  - Checked story-disjoint, by story id, from data-ts dev, confirm3 and confirm4.
  - Kept in `data-ts-c5/` and read once per arm at the end.
  - If the validation split has fewer stories, the next unused 1,000 are taken. The range is
    recorded before the build.
- **Not read:** dev 3000-13958 (including partitions read by earlier work), confirm3 and
  confirm4.
  - `transformer/train.py` currently scores the whole of `dev.txt`. For this experiment it
    scores only the select split, plus the per-token dump below.

## Arms

**Transformers.** `transformer/train.py`, `ARCH=llama` as in BLOCK-001: RMSNorm, rotary
positions, gated SiLU FFN of width 512, tied embeddings, width 128. Trained on sentences with END
targets and the same word vocabulary as Q-LM.

| arm | definition |
|---|---|
| TF-L0 | embeddings and output only (`LAYERS=0`) |
| TF-FFN | one block, attention removed (`ABLATE=attn`) |
| TF-ATT-1, TF-ATT-4 | one block, FFN removed (`ABLATE=mlp`), 1 head or 4 heads |
| TF-FULL-1, TF-FULL-2, TF-FULL-4, TF-FULL-8 | the complete one-layer block with 1, 2, 4 or 8 heads (head width 128/H) |
| TF-FULL-4-w64 | the complete block at width 64 (the width of the 100k FBLOCK's embeddings): a width-matched control |

- **Heads become a setting** (`HEADS`, default 4, which keeps every earlier result
  reproducible).
- **Seeds:** 3 per arm and size, reported as mean and range. Earlier single-seed results are
  re-run, not reused.
- **Steps:** 6,000, as before. As a training-length control, TF-FULL-4 and TF-ATT-4 at 100k are
  also trained for 24,000 steps. If either improves by 0.02 bits or more, every 100k arm is
  re-run at the longer budget, so the reference is not undertrained.

**Q-LM.** Shared checkpoints (`v6/fblock_ckpt.py`), every arm with the maximum-likelihood
readout, each qualified against the engine in its fitting process.

| arm | definition |
|---|---|
| F0, F1, F2, F3 | the FBLOCK arms. F0 and F2 at 100k are new with the ML readout; 1k and 10k are new or existing checkpoints |
| S0 | lexical Q-LM v2, reported where existing |
| bigram, unigram | references |

- **Embedding width per size:** as before, 32 at 1k and 10k, and 64 at 100k. Embeddings at 1k are
  made by `v6/embed.py`.

## Measurements (every arm, select split; the same tokens for all)

1. **A per-token dump:** for each model, the log2-probability of every select-split token in
   corpus order, with END. Each dump is qualified against the model's own reported total, to
   1e-9 bits.
2. **Absolute bits per word,** and the gap to the matched transformer arm, with 95% bootstrap
   intervals over sentences on paired per-token differences.
3. **Position:** the engine's standard breakdown (0, 1, 2, 3, 4, 5-9, 10+) plus the earlier bands
   (0-1, 2-4, 5+). The sentence start and the sentence interior are reported separately.
4. **Frequency:** the 50 most frequent words, ranks 51-500, rarer, END.
5. **Contextual retrieval:** tokens whose word occurred earlier in the same sentence, against
   tokens whose word did not. This uses the engine's `seen_before` breakdown.
   - These are sentence-level models, so story-level memory is out of scope.
6. **Cost:**
   - parameters, and serialised size;
   - training wall time and device, and peak memory;
   - inference tokens per second on the select split. For Q-LM this is through the engine; for
     the transformers, PyTorch MPS. Devices and batch sizes are recorded, not equated.
7. **Bits per normalised byte:** bits divided by the UTF-8 bytes of the normalised sentence text
   (tokens joined by single spaces, plus one byte per sentence end).
   - **This is not bits per byte of raw TinyStories.** The preparation lowercases text and maps
     words outside the vocabulary to `<unk>`, so it is not reversible.
   - True bits per byte needs a reversible unknown-word encoding, which is a separate
     qualification (QLM-MEASURE-001), not claimed here.

## Comparisons, and how they will be read (fixed now)

Differences are in bits per word on the select split. A difference counts if its 95% interval
excludes 0 and its size is at least 0.05.

| question | Q-LM contrast | transformer contrast | reading |
|---|---|---|---|
| representation and decoding | F0 | TF-L0 | if F0 is worse, the gap starts before any computation |
| transformation alone | F2 − F0 | TF-FFN − TF-L0 | the memory's value against the FFN's |
| contextual retrieval alone | F1 − F0 | TF-ATT-4 − TF-L0 | the attention's value against the transformer's attention |
| transformation on top of retrieval | F3 − F1 | TF-FULL-4 − TF-ATT-4 | |
| parallel breadth | (Q-LM has one head) | TF-FULL-4 − TF-FULL-1, TF-ATT-4 − TF-ATT-1 | if 4 heads beat 1 by at least 0.05, multiple heads are a priority for Q-LM |
| width | F3 at 64 | TF-FULL-4-w64 against TF-FULL-4 | whether the transformer's advantage needs its width |
| scaling | gap F3 − TF-FULL-4 at 1k, 10k, 100k | | the gap is **narrowing** if it shrinks by at least 0.05 between successive sizes, **widening** if it grows by at least 0.05, otherwise **constant** |

- **The component with the largest Q-LM shortfall,** its contribution against the transformer's,
  is named the next architectural question. Retrieval, transformation, representation and
  decoding, and parallel breadth are the candidates.
- **The interior against the start, and retrieval-eligible tokens against the rest,** say whether
  a shortfall is in contextual retrieval specifically.

## A persistent compression record

`docs/results/compression-record.jsonl`, one JSON object per model and evaluation, appended,
never rewritten. Fields:
- **identity:** model id, architecture, arm, training sentences, seed, checkpoint or weights hash,
  research commit;
- **evaluation:** split, tokens, bits per word (summed and per token), bits per normalised byte,
  and the position, frequency and retrieval-eligible breakdowns;
- **cost:** parameters, serialised bytes, training seconds, device, peak memory, inference tokens
  per second;
- `provenance: "measured" | "historical"`. Earlier results are entered as historical, with their
  source table, and are not re-scored.

This experiment creates the record. It is the long-term measure across Q-LM generations. A
dashboard is not built.

## Order

1. **Build confirm5** and record its range and hashes. It is not read.
2. **Tools:** `HEADS` in `transformer/train.py`, and select-split-only scoring with per-token dumps
   for both families. Each is qualified:
   - each dump reproduces its model's total;
   - `HEADS=4` reproduces the earlier 100k TF-FULL result within seed variation.
3. **Q-LM:** F0 and F2 at 100k with the ML readout; the data ladder at 1k (and 10k where missing);
   per-token dumps.
4. **Transformers:** all arms × 3 sizes × 3 seeds, and the training-length control.
5. **Analysis:** on the select split, per the readings above. The protocol is then frozen:
   comparisons, thresholds and arm list.
6. **Confirmation:** each arm read once on confirm5.

## Not in scope

- two-block composition, which stays on the roadmap;
- retrospective routing credit, which is closed;
- generation quality, which is measured later on the arms this identifies;
- true bits per byte;
- energy;
- a dashboard.

## Revision 1: approved with corrections, then frozen (before any substantive run)

**1. Freezing.** This revision freezes the arms, comparisons, thresholds and data roles below,
before any substantive run.
- Development results may not change them.
- Any later change is a dated revision, and its arms are reported as exploratory.

**2. Training-data exposure, recorded and reconciled.**

| component | data it is fitted on, at N training sentences |
|---|---|
| Q-LM embeddings (`v6/embed.py`) | all N |
| Q-LM baseline map | all N |
| Q-LM attention (M, bands) | the first min(N, 20,000) (`--fit-att`) |
| Q-LM memory | k-means on 300,000 positions sampled from all N; values from all N |
| Q-LM Gaussian readout | all N |
| Q-LM ML readout | the first min(N, ML_SENTS); early stopping on dev 0-999 |
| Transformer | 90% of N for gradient steps (6,000 × 64 = 384,000 sentence presentations), 10% held back for early stopping |

- **Readout budget.** The existing 100k F1 and F3 used `--ml-sents 15000`. F0 and F2 at 100k use
  the same 15,000, so the component contrasts hold the readout budget fixed.
- **Control F3-ml40k:** F3 at 100k with `--ml-sents 40000`. If it improves on F3 by 0.05 bits or
  more, the readout budget is limiting, and all 100k Q-LM arms are refitted at 40,000.
- **Holdback.** The transformer's 10% holdback is reported as fewer training sentences (0.9N).
  - **Control TF-FULL-4-nohold:** at 100k, trained on all N for a fixed 6,000 steps with no
    early stopping. It measures what the holdback costs.
- Every record entry states the sentences and presentations each component used.

**3. Fixed-width scaling.** The existing ladder changes width with size (32, 32, 64). F3 at width
32 is added at 1k, 10k and 100k: `embed-1000-svd-32` (new), and `embed-10000-svd-32` and
`embed-100000-svd-32` (existing). The scaling reading uses this width-32 ladder. The mixed
ladder is reported for continuity.

**4. Uncertainty.**
- Paired per-token differences are bootstrapped over **stories**: select-split story ids from
  `data-ts/dev.txt.story`, 10,000 resamples.
- **Seeds:** the transformers have 3 seeds. A Q-LM fit is deterministic given its data, so it has
  1. Seed variation (the range across seeds) is reported separately from the story interval.
- **Rule:** a difference counts if the story interval excludes 0, its size is at least 0.05,
  *and* it exceeds the transformer's seed range for that arm.

**5. The compression record, extended.** Each entry also records:
- dataset and split hashes (train-N, dev, vocab, confirm5);
- training sentences and tokens actually consumed, and presentations;
- per-component fitting budgets (point 2);
- precision (f64 or f32);
- computational budget (read slots, heads, passes, memory keys);
- engine revision (`qlm` commit), research revision, and the training algorithm (closed-form,
  L-BFGS, or AdamW).

**6. confirm5** (built and sealed before the experiments):
- TinyStories validation stories 3,000-3,999, prepared by `tools/ts_prep.py`.
- No recorded split uses validation stories 3,000 or above: data-ts dev, confirm3 and confirm4 use
  0-2,999; WG-002, WG-003 and data-ts-sel use training stories.
- **Contamination check, fixed now:**
  - any confirm5 story whose exact text appears among the TinyStories training stories, or
    validation stories 0-2,999, is excluded from confirm5 scoring;
  - the count is recorded.
- Its sentence file and hashes are recorded in `data-ts-c5/SEALED.json`. Its sentences are not
  opened or scored until step 6.

**7. Order, revised:**
1. Seal confirm5.
2. Q-LM F0 and F2 at 100k with the ML readout (15,000), each qualified against the engine.
3. Tools: per-token dumps, `HEADS`, select-only scoring, and story bootstrap.
4. The remaining Q-LM arms, including the width-32 ladder and F3-ml40k.
5. The transformer arms (3 sizes × 3 seeds) and both training controls.
6. Analysis on the select split.
7. confirm5, read once per arm.

**8. Follow-up, not in this experiment.** If contextual retrieval is the largest component
shortfall, the immediate next experiment is Q-LM with multiple attention heads.

**Unchanged:**
- two-block composition stays on the roadmap, not implemented;
- the routing-credit series stays closed;
- the corrections in FBLOCK-TRACE-001 stand, both D5c's and the confirmation-set provenance.

**Select-split contamination (measured after the freeze; data provenance only, nothing scored).**
- 559 of the select split's 2,000 sentences come from validation stories whose exact text also
  appears somewhere in TinyStories train.
- The models train on the first N sentences: at 100k, that is training stories 0-6,684.
  **None of the select split's stories appear in any model's training prefix,** at 1k, 10k or
  100k. Checked against every copy of each duplicated text, with `train.txt.story` verified to
  index the training parquet.
- confirm5's exclusion of 239 duplicated stories is therefore conservative. It is kept, as
  pre-registered.

## Paused (before any substantive result): a qualification phase first

**What stopped it.**
- Two of the first four new checkpoints failed in-process qualification against the engine:
  - F2 at 1k: 1,700 memory-key mismatches, worst log-probability difference 3.7e-10;
  - F3 at 1k: 388 memory-key mismatches, worst 7.9e-13.
  - Routes matched in both. Select bits agreed to six decimals.
- **The cause is the memory, not tolerance:**
  - k-means returns duplicate keys: F2 1k has 924 distinct of 1,024, in 31 duplicate groups, 17
    of them with conflicting values; F3 1k has 1,003 distinct, 7 groups, 4 conflicting.
  - Keys are left unused: 458 used at F2 1k, 945 at F3 1k, 974 at F3 10k, 954 at F3 100k. Their
    values are shrunk to 0.
  - The temperature degenerates to its guard (F2 1k: tau ≈ 1e-6).
  - Exact distance ties follow. The reference breaks them by numpy's default argsort order,
    the engine by key index.
  - Duplicate keys with different values are an addressing ambiguity, not only a parity
    problem.

**Preserved:**
- both failed qualifications, as recorded (`docs/tables/ckpt-fblock-F2-1k.txt`, `-F3-1k.txt`);
- the completed checkpoints: F0-F3 at 1k, and the earlier F1-10k, F3-10k and F3-100k;
- three transformer L0 runs at 1k;
- the logs of interrupted runs.

Nothing from the paused run is analysed.

**The qualification phase (a gate; the experiment does not resume until its report is
reviewed):**
1. **Memory semantics, version 2** (a semantic change, versioned, not a tolerance
   adjustment), proposed for review:
   - keys deduplicated exactly, and unused keys removed, after k-means. K_eff is recorded, so no
     two keys can collide or carry conflicting values;
   - distances computed directly as Σ(u − k)², not by the cancelling expansion. The reference and
     the engine use the same form;
   - ties broken by key index in fitting (the states the readout is fitted on) and in inference,
     in both implementations;
   - the temperature: the median positive nearest-key distance, with a floor stated relative to
     the key spread. The guard is not left to decide.
   - Version 1 stays the default in `v6/fblock.py`, so every earlier result reproduces.
     Checkpoints record `memory_semantics`, and the engine refuses a checkpoint whose version
     it does not implement.
2. **Engine contract tests for the edge cases:** identical keys, conflicting values, empty
   clusters, equal distances, tiny temperatures.
3. **Qualification:**
   - F0-F3 at 1k and at 10k, under version 2;
   - for each, a per-token comparison of version 1 against version 2 (bits and memory outputs);
   - 100k execution verified.
4. **The harness:**
   - `EVAL=select` skips the deep and deep-seen sets;
   - the analysis admits a comparison only with all expected arms and seeds, and fails loudly
     otherwise;
   - component shortfalls get their own story-bootstrap interval (a difference of differences);
   - compression-record entries are validated for every required field (cost, exposure,
     budgets, precision, engine revision) before appending;
   - confirm5 scoring is verified to drop the 3,065 excluded sentences;
   - recorded, not changed: the transformer trains with PAD and the start token in its softmax
     but evaluates without them.
5. **Scheduling:** transformer throughput at 1, 2 and 3 concurrent MPS jobs against sequential,
   and the CPU fits' interference with them, so the full run uses a measured concurrency.
6. **One end-to-end comparison:** F0-F3 against all transformer arms at 1k, 3 seeds, through the
   complete analysis pipeline. It is a pipeline check, not reported as a result.
7. **The report,** then a dated protocol revision (version 2 memory and its refits), then the
   full run. Models fitted with version 1 memory are historical measurements.

**A later direction (recorded, not in this experiment):** memory capacity that learns its own
structure, creating, merging, splitting and removing keys as the evidence requires.

## Memory semantics v2: the specification (approved; fixed before implementation)

**Notation.**
- u: the memory's input at a position, [e_cur; r] in F3 and e_cur in F2.
- D(u, k) = Σ_i (u_i − k_i)², computed directly. It is never computed by the expansion
  |u|² − 2u·k + |k|².
- `order(u)`: the keys sorted by (D(u, k), key index), a stable order with ties broken by key
  index.

**Construction (fitting), in this order:**
1. **Inputs.** U holds every training position's u; R holds the residual targets e(y) − ẑ. The
   clustering sample is the same deterministic 300,000-position sample as v1 (or all positions,
   if there are fewer).
2. **Requested capacity.** K_req = min(KMEM, the number of distinct rows of the sample). KMEM =
   1,024 is a maximum, not a requirement.
3. **Candidate keys:** MiniBatchKMeans(K_req, random_state 0), as v1.
4. **Exact deduplication.** Keys with identical coordinates collapse to their first occurrence,
   so every surviving key's coordinates are unique.
5. **Reassignment.** Every training position is assigned to the first key in `order(u)`, using
   the direct distance and the index tie rule.
6. **Removal.** Keys with no assigned position are removed. The survivors keep their relative
   order. K_eff is the number that remain, and the assignments do not change.
7. **Values,** from the reassigned observations:
   v_k = Σ_{assigned} R / (n_k + 5), the v1 shrinkage applied to the new assignment.
   n_k is stored (`key_counts`).
8. **Temperature.**
   - d₁(u) = D(u, nearest key), over the first 20,000 positions of the sample (as v1).
   - s² = the mean of D(k, k̄) over the surviving keys, with k̄ their mean: the key spread.
   - **tau = max(median{d₁ > 0}, 1e-3 · s²).**
   - **Edge cases, in order:**
     - if K_eff = 1, or s² = 0, then tau = 1;
     - otherwise, if no d₁ is positive, tau = 1e-3 · s².
   - The constant 1e-3 is fixed here and is not tuned.
9. **The readout** is fitted on states computed with the final v2 memory (step 10). There is no
   v1 state anywhere in a v2 model.

**Execution** (fitting-time states, Python inference and the engine, identically):

10. **Selection and output.**
    - S = min(SOFT, K_eff) keys, the first S of `order(u)`.
    - Weights w_j = exp(−(D_j − D_1) / tau), normalised. This is the stable form: the largest
      weight is 1 before normalisation.
    - The output is f = Σ w_j v_j.

**Checkpoint contract.**
- `config.memory_semantics = 2`. A checkpoint without the field is v1.
- Arrays: keys (K_eff × din), vals (K_eff × d), key_counts (K_eff), tau.
- The engine refuses a v2 checkpoint if:
  - any two keys are identical;
  - any count is below 1;
  - tau is not positive and finite;
  - the shapes disagree.
- The engine refuses any version it does not implement.
- v1 execution stays exactly as it was, for v1 checkpoints.

**Reproducibility.** `v6/fblock.py --memory 1` (the default) reproduces every earlier result;
`--memory 2` selects v2. v2 is not tuned against any benchmark result.

**Qualification under v2:**
- every memory selection must be identical, with no tolerance on discrete decisions;
- continuous values must agree to 1e-12 relative;
- the reference floor no longer applies, because both sides use the direct distance;
- per-token comparisons of v1 against v2 (bits per token, and the share of positions whose
  selected keys differ) are reported for each refitted arm.

## Revision 2: frozen before any substantive run (after the qualification changes)

**What changed from revision 1, and why:**
- **The memory arms use memory semantics v2** (the specification above): F2 → `fblock-F2-{size}-m2`,
  F3 → `fblock-F3-{size}-m2`, and the controls `fblock-F3-100k-w32-m2` and
  `fblock-F3-100k-ml40k-m2`.
  - F0 and F1 have no memory, so they are unchanged.
  - The v1 memory checkpoints are historical. Their two failed qualifications are preserved.
  - The superseded v2 attempts are kept in `ckpt/superseded/`: float64 clustering (a deviation
    from the specification), and checkpoints written before `memory_positions`. Neither is
    admitted.
- **Harness:**
  - the transformer's parity mode no longer reads the deep sets;
  - each result records its select-split throughput, training sentences, holdback, presentations
    and softmax convention: training over all classes, evaluation with PAD and the start token
    masked (recorded, unchanged);
  - peak memory is recorded (`/usr/bin/time`, CPU RSS);
  - the three earlier L0 runs at 1k predate these fields, and are superseded and re-run.
- **Analysis (`v6/parity_analysis.py`):**
  - admission requires every expected arm and seed, qualified, or the analysis stops and lists
    what is missing;
  - component shortfalls are bootstrapped directly as differences of differences, by story;
  - the seed range of every contrast is computed from paired seeds;
  - record entries are validated for every required field before any is appended;
  - the pipeline-check mode writes to scratch, admits nothing and prints no result.
- **confirm5:** read only through `v6/splits.py`, which verifies the sealed hashes and drops the
  excluded stories (checked: 14,148 sentences, 3,065 excluded, 11,083 admitted, without opening
  them).
- **Scheduling:**
  - transformer jobs run 3 at a time on MPS. Measured under the Q-LM fitting load: 109, 176,
    208 and 155 jobs per hour at 1, 2, 3 and 4 concurrent (600-step probes);
  - Q-LM fits use 2 BLAS threads each.

**Unchanged:** the arm list and seeds, data roles, comparisons, thresholds, readings, and the
confirmation rule (revision 1).

**Order:**
1. Q-LM checkpoints, each qualified.
2. The 1k transformer arms (3 seeds), and the 1k Q-LM dumps.
3. The pipeline check at 1k (pass or fail only).
4. Once every gate passes, the remaining transformer arms and controls, and the remaining
   dumps.
5. Analysis.
6. confirm5.

## Qualification report (2026-11-29, autonomous session)

**The gates:**

| gate | status |
|---|---|
| Rust tests and strict clippy | **pass:** 37 tests, including 8 for v2 memory edge cases and replay; `clippy -D warnings` clean |
| v1 reproducible | **pass:** F2 1k refitted under v1 reproduces every array hash of the preserved checkpoint |
| v2 Python-Rust parity, 1k and 10k | **pass:** every arm qualified (table below) |
| v2 Python-Rust parity, 100k | **pending:** F0 100k has qualified; F1, F2, F3, F3-w32 and F3-ml40k are still fitting, each qualified in-process when it finishes |
| memory invariants | **pass:** key counts are whole, at least 1, and sum to `memory_positions` (asserted at fit and verified on load); keys are unique and finite |
| counterfactual replay under v2 | **pass:** memory-key and memory-value replay equal full recomputation to 1e-12 |
| end-to-end pipeline (1k) | **pass:** 13 models admitted; every contrast computed with story intervals; 13 record entries validated. The output went to scratch and was not inspected |
| confirm5 filtering | **pass:** the hashes match the seal; 11,083 of 14,148 sentences admitted, 3,065 excluded |
| record validation | **pass:** in the pipeline check |
| protocol frozen before substantive runs | **pass:** revision 2 (commit `e659a0c`) |

**Qualification by checkpoint** (in-process against the reference; route and memory-key
mismatches must be 0; select bits must be equal):

| checkpoint | result | route mismatches | memory-key mismatches | worst log-probability | memory |
|---|---|---:|---:|---:|---|
| F0 1k | qualified | 0 | — | 7.7e-13 | — |
| F1 1k | qualified | 0 | — | 7.3e-13 | — |
| F2 1k | qualified | — | 0 | 7.8e-13 | v2, K_eff 459 |
| F3 1k | qualified | 0 | 0 | 7.8e-13 | v2, K_eff 951 |
| F0 10k | qualified | — | — | 3.4e-13 | — |
| F1 10k | qualified | 0 | — | 4.1e-13 | — |
| F2 10k | qualified | — | 0 | 4.2e-13 | v2, K_eff 526 (498 unused removed) |
| F3 10k | qualified | 0 | 0 | 4.9e-13 | v2, K_eff 989 |
| F0 100k | qualified | — | — | 1.3e-13 | — |

**v1 against v2** (qualification measurements, not results; `docs/tables/memcompare-*-1k.json`):

| arm | v1 → v2 bits | positions selecting different keys | memory output change (median) |
|---|---|---:|---:|
| F2 1k | 6.6166 → 6.5138 | 76% | 0.75 |
| F3 1k | 6.5007 → 6.4915 | 21% | 0.003 |

F2's large change is expected: v1's temperature had collapsed to its 1e-6 guard, which made it a
hard nearest-key lookup over duplicated keys.

**Problems found and fixed during qualification:**
1. The first v2 fit clustered float64 inputs, against the specification's "as v1". It was
   corrected to the float32 sample; the deviating checkpoints are kept in `ckpt/superseded/`.
2. The first v2 checkpoints lacked `memory_positions`. They were refitted after the
   count-sum contract was added, and the earlier ones are superseded.
3. The memory comparison's relative change needed a symmetric denominator, because v1 outputs
   can be near 0.
4. The three earlier L0 1k transformer runs predate the harness fields. They were superseded
   and re-run.

**A decision taken within the authorisation, recorded for review.** The remaining transformer
jobs were launched once the pipeline gate and every finished qualification had passed, while
the 100k Q-LM fits were still running.
- Transformer results do not depend on Q-LM parity.
- The analysis admits no Q-LM arm without its qualification, so a 100k failure would block
  admission, not contaminate results.

**Status at writing:**
- the 27 transformer runs at 1k are done;
- the remaining 63 transformer jobs are running, 3 at a time;
- five 100k Q-LM fits are running;
- afterwards, the dumps, then the frozen analysis (step 5);
- confirm5 remains sealed;
- progress is logged in `runs/parity/progress.log`.

**Analysis and admission fixes (during the run; they implement frozen rules, nothing new):**
- **Transformer peak memory** is read from each job's `/usr/bin/time` output.
- **Record validation** checks the nested exposure and budget fields, and requires the memory
  fields exactly when an arm has a memory.
- **The conditional extensions are enforced.**
  - The analysis first evaluates both pre-registered triggers: a 24,000-step improvement of
    0.02 or more for TF-FULL-4 or TF-ATT-4; and an F3 40,000-sentence readout improvement of
    0.05 or more. The decision is written to `runs/parity/extensions.json`.
  - If a trigger fires, admission switches to the extended 100k arms: every transformer arm at
    24,000 steps, or every Q-LM arm with the 40,000-sentence readout. It fails until those
    exist, and `runs/parity/launch_extension.sh` builds them.
- The 1k pipeline check was re-run after these changes, and passed.

## Revision 3 (2026-11-29, before any extension-trigger result exists)

At the time of this revision, the 24,000-step transformer controls have not finished and the F3
40k-readout fit is still running. No trigger has been evaluated or seen.

**The change.** Neither conditional extension is launched (revision 1, points 2 and 4; the
training-length control).
- The controls still run and are reported, but as **sensitivity results**:
  - TF-FULL-4 and TF-ATT-4 at 24,000 steps (3 seeds) against 6,000;
  - F3 with the 40,000-sentence readout against 15,000;
  - TF-FULL-4 without the holdback.
- Each trigger is evaluated and reported, whether or not it would have fired. The analysis no
  longer switches the 100k arms.
- The comparison grid is the original one: transformers at 6,000 steps, Q-LM 100k arms with the
  15,000-sentence readout.

**Why.** BLOCK-PARITY-001 is diagnostic: it identifies Q-LM's architectural shortfalls to guide
the next experiments (representation learning). It is not a leaderboard against optimally trained
transformers. The compute an extension would take, about 2.5 hours each, goes to
REPRESENTATION-001.

**The limitation, stated here and with the results.**
- If a trigger would have fired, the affected comparisons are qualified accordingly:
  - transformer contributions at 100k are measured at a training budget shown to be short;
  - Q-LM's 100k arms are measured with a readout budget shown to be limiting.
- A component reading that could reverse within the measured sensitivity is reported as
  unresolved, not as a shortfall.

**Unchanged:** every other rule, threshold and reading. The analysis is run once after the cutoff
(19:00Z, or when the grid completes). confirm5 stays sealed until the arm selection is reviewed.

## Revision 4 (2026-11-29 18:50Z, before any primary or sensitivity result is seen)

At this point, every primary transformer run has finished (all arms, all sizes, 3 seeds each).
- The Q-LM 100k per-token dumps are being written.
- Still running: the third seed of each 24,000-step and no-holdback transformer control, and the
  F3 40k-readout fit (over 3 hours of CPU so far).
- No analysis output has been produced, and no trigger has been evaluated.

**The change.** The analysis is staged, so the remaining sensitivity controls don't delay the
primary reading.
- `--stage primary` admits the primary grid:
  - every transformer and Q-LM arm at 1k, 10k and 100k;
  - the width-32 F3 ladder, which is a primary comparison (revision 1).
- The primary stage applies the same admission rule as before: every expected arm and seed must be
  present and qualified.
- Every sensitivity control (24k steps, no holdback, 40k readout) is listed as **pending**, along
  with the trigger evaluation.
- The primary stage appends only the primary entries to the compression record.
- `--stage controls` runs once the controls finish. It requires all of them and evaluates the
  triggers (as revision 3: reported, never switched). It appends only the control entries.
- The single-pass run is refused once the primary stage has run, so no entry is appended twice.

**The limitation.** Until the controls stage reports, every 100k primary reading carries revision
3's qualification as an open item. If a control later shows a budget was short, any affected 100k
reading that could reverse within the measured sensitivity is re-labelled unresolved, in the
controls report. The primary report is not rewritten.

**Unchanged:** every contrast, threshold, bootstrap and reading rule. The pipeline check passed
again under the staged harness.
