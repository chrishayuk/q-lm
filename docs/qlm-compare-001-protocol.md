# QLM-COMPARE-001: the first sealed comparison of the single-block H1+K4 model

**Status: DRAFT (2026-12-03).** It is not frozen. Freezing it, and opening confirm5 under it, each need the user's
explicit approval.

confirm5 has never been read. Its seal (`data/ts-c5/SEALED.json`, sealed 2026-11-29T15:21:50Z, sha256 `3f8aee4d…`)
says it is opened only at QLM-BLOCK-PARITY-001 step 7. Approving this protocol amends that rule for the arms below.

## Why now

The exploratory results of 2026-12-03 (`docs/results/night-2026-12-03.md`) are all on select (dev 1000-2999). That
split has been read many times while choosing mechanisms, so it is **not blind**:

- H1@3+K4@3 at 100k, 30k readout (partial fit): −0.051 [−0.068, −0.034] bits against TF-ATT-1, +0.245 against TF-ATT-4.
- Story level, with the statistical memory: −0.012 [−0.043, +0.019] against TF-ATT-4-ST.

Only confirm5 can turn these into blind statements.

## Prerequisites (all must hold before freezing)

1. **The 30k readout fit has converged.** Its `complete` flag is true. If it stops at a deadline instead, the protocol
   names the iterate used and its gradient norm.
2. **The native engine checkpoint exists and is qualified.**
   - Native K4 (the attended role block) is merged into `qlm` main and built into the canonical `target/pyrepr` and
     `target/release` build.
   - The checkpoint `ckpt/ctx100k-ro30000-H1@3+K4@3` reproduces the research fit's per-token select bits to < 1e-9.
   - confirm5 is scored **through the engine**; there is no NumPy path.
3. **The memory parameters are frozen.** (bc, bs, bt, b2, b_in) are refitted on dev 0-999 for the 30k model, recorded,
   and not changed afterwards. The same procedure is applied to each transformer (`v6/tf_memory_h1k4.py`).
4. **The attention choice is made on dev only.** If an attention refit against H1+K4 is run before freezing:
   - the primary arm is chosen by dev 0-999 bits alone, between the BCh attention and the refit;
   - the choice and the dev numbers are written here before freezing.
5. **The scoring script exists before confirm5 is opened.** `v6/compare001.py` is committed and run end to end on
   select. Its commit hash and sha256 are written here.

## Arms

**Q-LM (one block, one attention channel, no neural mechanism):**

- **Q1 (primary):** H1@3+K4@3, 100k representation, 15k attention, 30k readout. The native checkpoint.
- **Q1M (story level):** Q1 with the statistical story memory and the frozen dev parameters:
  - cache;
  - trigger;
  - signed previous-sentence reallocation;
  - in-sentence repetition term.

**Comparators (100k, seeds 1-3, 1 layer, no MLP, d 128; existing checkpoints, not retrained):**

- **Sentence level:** TF-ATT-1-S and TF-ATT-4-S.
- **Story level:**
  - TF-ATT-1-ST and TF-ATT-4-ST alone;
  - the same two **with the same statistical memory** fitted on dev for each model. This is the matched control: it
    separates the architecture's contribution from the memory's.

## Data

- confirm5 is TinyStories validation stories 3,000-3,999: 14,148 sentences.
  - 239 exact-duplicate stories (3,065 sentences) are excluded, as BLOCK-PARITY-001 registered.
  - Vocabulary and `<unk>` handling are as in `tools/ts_prep.py`.
- **Sentence level:** every confirm5 sentence. Tokens are words plus END, as on select.
- **Story level:**
  - Stories are chunked by `v6/story001.py`'s 256-token rule. The memory history restarts at each chunk, as on select.
  - The story-end class is excluded, as STORY-CONTEXT-001 does.
  - The Q-LM and transformer token streams must be identical. This is asserted.

## Measures and criteria (registered now; the same as LEARNING-CURVE-001 §7.5.1 and BLOCK-PARITY-001)

**The difference.** d = Q-LM − transformer, in bits per token, with a paired story bootstrap: 10,000 resamples of
confirm5 stories, `np.random.default_rng(0)`. It is computed against the seed mean **and** against each seed.

**The margin.** δ = 0.05 bits.

**Verdicts:**

- **Better:** BLOCK-PARITY-001's counting rule. The 95% interval against the seed mean excludes 0, |d| ≥ 0.05, and d
  is beyond the seed range (better than every seed).
- **Non-inferior:** the upper 95% bound of d is below +δ, against the seed mean and against each seed.
- **Equivalent:** the 90% interval of d (TOST at 5%) lies within [−δ, +δ], against the seed mean and each seed.
- **Otherwise:** "comparable" or "worse", as the intervals say.

**Wording.** Results are stated in exactly these words. "Ahead", "crossed" and "parity" are not used unless the
matching verdict holds.

**Primary contrasts (sentence level):**

1. Q1 vs TF-ATT-1-S.
2. Q1 vs TF-ATT-4-S.

**Secondary contrasts (story level):**

3. Q1M vs TF-ATT-4-ST alone.
4. Q1M vs TF-ATT-4-ST with the same memory (the matched control).
5. Q1M vs TF-ATT-1-ST with the same memory.

**Breakdowns** (reported, but they carry no verdict):

- retrieval-eligible vs not-eligible tokens;
- frequency bands;
- position.

Retrieval-eligible prediction is not described as identity copying.

**Generation** (descriptive only, no verdict):

- the GEN-BIND measures on confirm5 story starts:
  - 2-sentence prompts;
  - 3 generated sentences;
  - 8 samples;
  - T = 1;
  - common-random-number seeds;
- for Q1M with the in-sentence term, and TF-ATT-4-ST.

## Conduct

- **One run.** confirm5 is opened by one invocation of the frozen script, and every arm is scored in that run.
  - A crash before any number is printed may be rerun once, and the crash is logged.
  - Nothing is changed after a number has been seen.
- **Everything is reported,** including unfavourable verdicts and the per-seed numbers.
- **confirm5 is spent** for these arms. Any later model needs a new sealed split (confirm6), built and sealed the same
  way, before it is compared.
- **The manifest records:**
  - the engine and research revisions;
  - the checkpoint ids;
  - the backend;
  - the split and seal hashes;
  - the wall time.

## Outputs

- `docs/tables/compare-001.json`;
- `docs/results/compare-001.md`;
- the per-token arrays in `runs/compare001/` (local).
