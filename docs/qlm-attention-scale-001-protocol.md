# QLM-ATTENTION-SCALE-001: does predictively learned attention close the 100k gap?

**Status:** frozen 2026-11-30 ~00:30Z, before any 100k run. ATTENTION-LEARN-003's BC arm is still
running; this protocol fixes in advance how its outcome selects the 100k arm.

**Hard budget:** 5 hours of wall clock from 00:22Z, so a **deadline of 05:22Z**, including the
rest of ATTENTION-LEARN-003. The run stops cleanly at the deadline, keeps every completed result
and resumable state, and reports incomplete arms as incomplete.

**The question:** the original single-block results at 10k and 100k on select were:

| size | Q-LM F1 | TF-ATT-4 | gap |
|---|---|---|---|
| 10k | 5.499 | 5.202 | +0.297 |
| 100k | 5.016 | 4.176 | +0.840 |

At 10k, learned attention now reaches about 5.266 (gap +0.064). Does it also close the gap at 100k,
or does the deficit grow with data as it did before? And where does CPU training time go at that
scale?

## Model and data (fixed now)

- **Base:** `ckpt/fblock-F1-100k`, qualified in BLOCK-PARITY-001: d = 64, eq1 of width 17, bands
  (1, 3, 7). Embeddings, value table, eq1, candidate set (every earlier word) and the single block
  are fixed across arms.
- **Fitting positions:** both learning steps (attention and readout) use the **first 15,000
  training sentences**, the same budget as the checkpoint's own readout (199,474 positions).
  - This keeps the arms comparable with each other and with the recorded 100k results, and it fits
    the budget.
  - **Limitation:** BLOCK-PARITY-001's control showed the 100k readout is data-limited (F3 gained
    0.126 with a 40k readout). Every arm here shares this limitation.
- **Data roles:** every choice and early stop on dev 0-999; report on select (dev 1000-2999);
  confirm5 sealed.

## Arms, in order

| order | arm | attention | rounds |
|---|---|---|---|
| 1 | **U-100k** | uniform; readout refit (FBLOCK rule) from the checkpoint's W, with the revision 1 warm start | — |
| 2 | **S1** | the **strongest mechanism from ATTENTION-LEARN-003**: the arm with the lowest chosen-round dev 0-999 at 10k among B, BC and CP, ties to fewer parameters. Learned from uniform with the same alternating rule | up to 3 |
| 3 | **B-100k** | query-dependent bands, only if S1 is not B and time remains | up to 3 |

The mechanism is as in ATTENTION-LEARN-001 to 003: an attention step with the readout frozen,
L-BFGS-B, at most 200 iterations, dev 0-999 every 10, stop after 30 without improvement; then a
readout step (FBLOCK's ML rule). Rounds are chosen on dev 0-999. Strict admissibility applies:
**a step stopped by the deadline is a budget stop, and makes its arm incomplete.**

**Scoring:** each arm is scored on select through the engine, using native learned relevance,
uniform attention and the readout, immediately after it completes. Results are written
incrementally.

## Measurements

- Select bits per word, broken down by position band (the context available), frequency and
  retrieval eligibility.
- Contrasts with the 95% story bootstrap: S1 − U-100k, B-100k − U-100k, S1 − B-100k.
- **References** (not re-run):
  - Q-LM F1-100k original: 5.016;
  - TF-ATT-1: 4.472, TF-ATT-4: 4.176 and TF-FULL-4: 3.954 (6k steps);
  - TF-ATT-4 at 24k steps: 4.021.
- **Scaling comparison:** the gap to TF-ATT-4 at 10k and 100k for U and the learned arms.
- **Cost:**
  - wall clock per step;
  - evaluations per step;
  - training positions per second;
  - peak resident memory.
- **Profile, per evaluation of the attention step:**
  - attention (scores, softmax, read);
  - vocabulary scoring (logits and log-sum-exp);
  - gradient (the readout gradient and the back-projection through the softmax read);
  - and the readout-fit time per step, separately.

## Readings

A difference counts if its 95% story-bootstrap interval excludes 0 and its size is at least 0.05.
- **S1 − U-100k counts (negative):** learned attention improves on uniform at 100k.
- **Gap change:** whether (best Q-LM − TF-ATT-4) at 100k is smaller than the original +0.840, and how
  it compares with the 10k gap. Descriptive; one size step.
- **B-100k against S1:** whether query-dependent bands keep pace with data, under the
  non-inferiority rule of ATTENTION-LEARN-003.

**Not in scope:** new mechanisms (decay, gating), multiple channels, more readout data, the 40k
readout, generation.

**Execution and conduct notes** (before the 100k launch):
- **Backends:**
  - readout fitting: native Rust;
  - select scoring: the native Rust engine, cross-checked against numpy;
  - attention-learning loss and gradient: numpy, the validated reference. No native gradient path
    exists, and none is written during this budget;
  - optimiser: scipy;
  - pair construction: a one-time Python setup.
- **Recorded per run:** the engine commit and module path.
- **Profile:** attention, vocabulary scoring, gradient, optimiser and Python overhead (step time
  minus the three), and the native readout fit, separately.
- **Fit outcomes** are categorised as early stopping, convergence, iteration cap, deadline stop
  and numerical failure. Only the first two are admissible.
- **Smoke check:** before launch, an end-to-end smoke run (300 sentences, 3 iterations, written to
  scratch) exercised every path: U, B with qb, engine and numpy parity, the contrasts and
  incremental results.
- **Launch:** the run waits for ATTENTION-LEARN-003 to write its results, because the strongest
  arm is chosen from them.

**Operational guarantees** (verified before leaving the run unattended):
- **The deadline is enforced in both optimisers.** The attention step and the native readout fit
  check it in their callbacks.
- **An external watchdog** (`runs/attnscale-watchdog.sh`) sends SIGTERM to the 003 and 100k
  processes at 05:22:00Z and SIGKILL at 05:24:00Z.
- **State and result files are written atomically** (temporary file, then rename), so the last
  valid state survives any kill.
- **Resume was tested in smoke mode:**
  - a run stopped before round 3 resumed only round 3 and reproduced the uninterrupted result
    exactly;
  - a deadline inside a readout fit was recorded as an *interrupted* round, not a completed one;
  - incomplete arms are re-entered on restart, and only complete arms are skipped.
- **The launch gate** (`runs/attnscale-gate.py`): 003's B and BC must have chosen rounds with
  every step admissible, and the registered contrasts must be written.
- **Recorded at startup:** the loaded Rust module path, its sha256 and its mtime, with the engine
  HEAD.
