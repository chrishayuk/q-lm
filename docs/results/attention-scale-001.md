# QLM-ATTENTION-SCALE-001: learned attention at 100k (morning report, 2026-11-30)

**Protocol:** `docs/qlm-attention-scale-001-protocol.md`, frozen before the 100k launch.

**Run:**
- 00:47:22Z to 02:41:38Z (1 h 54 min), inside the 5-hour budget (deadline 05:22Z);
- every arm complete;
- no deadline stop, no interruption, no resume needed.

**Tables:** `docs/tables/attnscale-100k.{json,log}`; per-round state in `runs/attnscale/100k/`.

**Checkpoints:**
- `ckpt/fblock-F1-100k-att-learnBC` (43e608f2…);
- `ckpt/fblock-F1-100k-att-learnB` (7cfdaaeb…).

Both hold the learned relevance (M, bb, qb) and the matched readout, and both reload from disk to
reproduce the recorded select scores exactly (per-token gap 0; `v6/derive_learned.py`).

**Execution:**
- engine d4dfe0e;
- `qlm-engine-track/target/pyrepr/qlm.so`, sha256 88522629…, mtime 2026-11-29T23:52:12Z;
- readout fitting and select scoring: native Rust;
- attention loss and gradient: numpy, the validated reference;
- scipy L-BFGS-B;
- the engine's select scores equal numpy's to 1e-6 for every arm (an assertion).

**Data:**
- the F1-100k representations are fixed (embeddings, value table, eq1, every earlier word as a
  candidate, one block);
- attention and readout are fitted on the **first 15,000 training sentences** (199,474 positions),
  the checkpoint's own readout budget;
- choices on dev 0-999; reported on select (development); confirm5 sealed.

## Result

| arm | learned | parameters | dev 0-999 (rounds 1/2/3) | outcomes | select |
|---|---|---|---|---|---|
| Q-LM F1-100k, original (damped) | — | — | — | — | 5.016 |
| **U-100k:** uniform, readout refit | readout | 0 | 4.8813 | early stopping | **4.8069** |
| **B-100k:** query-dependent bands | qb | 68 | 4.7865 / 4.7685 / 4.7627 | all admissible | **4.6790** |
| **BC-100k:** bands + per-word content | qb + M | 357 | 4.7657 / 4.7420 / 4.7352 | all admissible | **4.6474** |

**How each fit stopped:**
- all steps ended by early stopping, except B round 1's attention step, which ended by optimiser
  convergence; both are admissible;
- round 3 was chosen for both arms.

| contrast | diff [95% story bootstrap] | counts | 0-1 | 2-4 | 5-9 | 10+ | retrieval-eligible | rarer words |
|---|---|---|---|---|---|---|---|---|
| **BC − U** | **−0.1595 [−0.1721, −0.1471]** | **yes** | −0.030 | −0.120 | −0.190 | **−0.227** | −0.135 | −0.308 |
| **B − U** | **−0.1279 [−0.1397, −0.1167]** | **yes** | −0.030 | −0.096 | −0.135 | −0.198 | −0.083 | −0.211 |
| BC − B | −0.0316 [−0.0366, −0.0265] | no | −0.000 | −0.023 | −0.055 | −0.029 | −0.051 | −0.097 |

## Scaling: the gap to TF-ATT-4 (select)

| model | 10k | gap | 100k | gap |
|---|---|---|---|---|
| Q-LM original | 5.499 | +0.297 | 5.016 | +0.840 |
| Q-LM uniform (refit) | 5.3371 | +0.135 | 4.8069 | +0.631 |
| Q-LM B (68 parameters) | 5.2655 | +0.064 | 4.6790 | +0.503 |
| **Q-LM BC (357 parameters)** | **5.2574** | **+0.055** | **4.6474** | **+0.471** |
| TF-ATT-1 | 5.410 | | 4.472 | |
| TF-ATT-4 | 5.202 | 0 | 4.176 | 0 |
| TF-ATT-4, 24k steps | | | 4.021 | |

## Readings

1. **Learned attention generalises to 100k, and its gain doubles.**
   - BC − U is −0.160 at 100k, against −0.080 at 10k. B − U is −0.128, against −0.072.
   - Both count. The gain again grows with context: −0.03 at positions 0-1, −0.23 at 10+.
   - Learning is stable at scale: every step was admissible, and the rounds improved dev
     monotonically. BC's third attention step found nothing further; its readout step did.
2. **The gap to TF-ATT-4 narrows from +0.840 to +0.471, but does not close. The deficit still
   grows with data.**
   - At 10k, BC closes 81% of the original gap; at 100k, 44%.
   - BC's gap is 8.6 times larger at 100k than at 10k. The original's was 2.8 times larger.
   - **BC beats TF-ATT-1 at 10k (by 0.153) but trails it at 100k (by 0.175).** Single-head parity
     holds at 10k and does not hold at 100k.
   - Part of the remaining gap is not attention. All Q-LM arms fit the readout on 15k of the 100k
     sentences, and that readout is data-limited: in BLOCK-PARITY-001, F3 gained 0.126 from a 40k
     readout. Embeddings and values are also fixed. This run does not separate these factors.
3. **Per-word content matters more with data.**
   - BC − B is −0.032 at 100k, against −0.008 at 10k. Its interval excludes 0, but the difference
     is under the threshold.
   - Under ATTENTION-LEARN-003's non-inferiority rule, B is still non-inferior to BC within 0.05:
     the interval [−0.037, −0.027] lies above −0.05. The margin is shrinking.
   - The content gain is on retrieval-eligible tokens (−0.051), positions 5-9 (−0.055) and now
     rarer words (−0.097). At 10k, content *hurt* rarer words (+0.034), which looks like overfitting
     that more data removed.
   - "Bands for context, content for recall" holds, and recall's share grows with data.
4. **The band preference becomes more query-dependent.** B's query parts of qb have norms 1.3-4.9
   at 100k, against 1.1-1.7 at 10k; the largest is for the distant band. Its constant parts keep a
   recency gradient: +0.41, +0.63, −0.06, −0.98. This reading is descriptive.

## Cost: where CPU time goes

Attention steps total 5,094 s over 338 loss-and-gradient evaluations, each over 199,474 positions:

| part (attention step) | seconds | share |
|---|---|---|
| vocabulary scoring (8,526-way logits and log-sum-exp), numpy | 2,784 | **54.6%** |
| gradient (readout gradient, back-projection through the softmax read), numpy | 2,028 | **39.8%** |
| attention (scores, softmax, read), numpy | 279 | 5.5% |
| optimiser and Python overhead | 3 | 0.06% |

- **Per evaluation:**
  - 15.1 s, about **13,200 training positions per second** for loss and gradient;
  - the attention itself takes 0.8 s of that.
- **Per step:**
  - attention steps took 514-1,278 s (34-85 evaluations);
  - native readout refits took 144-273 s (563 s for U from the checkpoint);
  - over the run, attention steps were 74% of the time and readout fits 26%.
- **Memory:** peak resident memory was 6.8 GB.

**The bottleneck is the vocabulary, not attention.**
- 94% of attention-learning time is the 8,526-way output layer, its forward and its gradient.
  Both run in numpy because no native gradient path exists.
- Attention, which is O(n) per token in BC, is 5.5%.
- So B's constant-cost form saves almost nothing in training at these sentence lengths. Its
  advantage is for inference on long contexts, and it is still unmeasured: the band-aggregate
  engine path is not built.

### Benchmark after the run: why numpy is slow here (2026-11-30)

The vocabulary forward and back-projection at the run's sizes: 199,474 positions, 128 inputs plus a
bias, 8,526 classes, random data, mean of 2 repetitions, same machine. Script:
`scratchpad bench_vocab.py`; the method is recorded here.

| implementation | seconds |
|---|---|
| numpy, as in the attention step: forward and (p − y) W_Rᵀ | 13.1 |
| — of which BLAS matmuls (forward 1.49, back 0.56) | 2.05 |
| — of which element-wise max, exp, log and sum, then exp again for p (single-threaded) | 11.1 |
| native `linear_nll` (forward only) | 1.09 |
| native `linear_nll_grad` (forward and a same-sized W gradient) | 2.04 |

- NumPy's matrix products already run in native BLAS, and they are only 16% of the time.
- 85% is element-wise work over 1.7 billion logits per evaluation, done twice, on one thread.
- The existing native readout kernel does the equivalent work (forward plus a gradient matmul of
  the same size) in 2.0 s, about 6.4 times faster.

This bounds what a fused native attention-step kernel should reach, but it is a proxy: the gain is
to be measured on the implementation itself.

**Measured on the implementation** (same day; engine `linear_nll_grad_input`; `v6/attngrad_bench.py`;
`docs/tables/attngrad-bench-100k.{json,log}`). The real 100k fitting data and BC-100k's round-3
parameters were used:

| per evaluation | numpy reference | native vocabulary path | speedup |
|---|---|---|---|
| training loss and gradient (199,474 positions) | 16.2 s | 3.0 s | **5.4×** |
| dev 0-999 loss only (14,199 positions) | 0.66 s | 0.14 s | 4.8× |

- **Parity:**
  - the loss is identical;
  - the attention-parameter gradient matches to 1.3e-14 relative (cosine 1.0);
  - the result is deterministic across calls.
- **The native 3.0 s:**
  - vocabulary 1.77 s;
  - numpy attention 0.90 s and attention gradient 0.35 s, which are now 42% of an evaluation and
    the next target.
- **Projected:** tonight's attention steps at these rates would take about 1,000 s instead of
  5,094 s. Readout fits (1,742 s) would then dominate.


## Recommendations for the next attention experiment

In order:

1. **First, native loss and gradient for the attention step.** This is engineering, not an
   experiment.
   - Move the fused logits, log-sum-exp and (p − y) back-projection into Rust, next to the native
     readout fit that already does the same vocabulary-sized work.
   - Validate it against the numpy reference: gradient parity, finite differences, and a smoke
     run that reproduces tonight's round 1.
   - It targets 94% of the training time. The achievable speedup has to be measured on the
     implementation; the benchmark below bounds it.
2. **Then ATTENTION-SCALE-002: separate the readout's data limit from attention.**
   - Fit U and BC with attention and readout on 40k sentences and on all of them, under the same
     protocol.
   - Without this, the remaining +0.47 cannot be attributed to attention.
   - Increase the two separately (advisor's refinement):
     - first, tonight's BC attention **frozen** with a larger readout fit;
     - then larger attention and readout fits together.
     Otherwise a gain cannot be assigned to either.
   - *Corrected:* an earlier version said the 357 attention parameters are not data-limited.
     Parameter count does not establish that; it is untested. The readout's data limit is
     measured (BLOCK-PARITY-001).
3. **Then, if a large attention share of the gap remains, strengthen content addressing.**
   - The content gain quadrupled with data and sits on recall and rare words. That is the side to
     strengthen, for example by learning the addressing vectors (eq1), which every experiment so
     far has kept fixed.
   - Learned decay and output gating are second: the bands already capture recency.
4. **The band-aggregate engine path** (with parity and drift tests on long sequences) should be
   built when inference or generation cost becomes the question. It does not affect training
   speed.

## Limitations and caveats

- **One size step and development results:** select only, not confirmation.
- **The readout and attention were fitted on 15k of the 100k sentences.**
  - The representations were trained on all 100k; the transformer references trained on all 100k.
  - So the comparison with the transformer understates what Q-LM's readout could reach. It does not
    isolate attention.
- **The transformer references** are single runs at 6k steps; TF-ATT-4 at 24k steps is 4.021.
- **Operational, carried from the protocol review:**
  - The deadline was not reached, so neither the in-optimiser deadline nor the watchdog was
    exercised in production. I stopped the watchdog at 02:42Z, after the run had finished.
  - The watchdog allows a two-minute grace period before SIGKILL.
  - Resumption after a forced kill is still not demonstrated; only resume after a clean stop was
    tested, in smoke mode.
  - U's admissibility check is weaker than the learned arms' (one readout fit, checked by its stop
    reason; it was early stopping).
