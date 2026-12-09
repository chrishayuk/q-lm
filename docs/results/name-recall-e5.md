# QLM-NAME-RECALL-E5: within-sentence contextual keys and an identity read (result)

**Protocol:** `docs/qlm-name-recall-e5-protocol.md` v2 (79fbd1f), frozen before any fit. **Code:** `v6/e5_fit.py`, a
labelled spike (principles.md §5: not merged into a model, a candidate or the engine). **Outputs:** `runs/e5/`
(`e5.json`, per-stage logs, fitted arrays, `E5-{C,K,KC}.npz`).

**Verdict: NEGATIVE. No arm passes the gate.** Nothing is ported to the engine (qlm-f0 ports only arms that pass).
The sealed confirmation frames C1–C5 stay sealed, because no arm was chosen.

## Parity

The research reconstruction of fr matches the engine. The maximum logit difference is 1.07e-14 and the maximum read
difference is 1.8e-15. fr scores 4.45676 bits/token on dev (validation lines 0–999).

## Results (F1–F5, 54 names; bootstrap 10,000 resamples, seed 0, paired over names)

| arm | keys | copy | readout | dev bits/token | S [95% CI] | S − S(fr) [95% CI] | swap | gate |
|---|---|---|---|---|---|---|---|---|
| fr | – | – | published | 4.4568 | +0.017 [−0.101, +0.138] | – | 1.9% (1/54) | – |
| R | – | – | refit only | = fr | = fr | 0 | 1.9% | FAIL |
| E5-C | – | yes | fr's | 4.4566 | +0.015 [−0.103, +0.136] | −0.0023 [−0.0025, −0.0022] | 1.9% | FAIL |
| E5-K | yes | – | refit | 4.4515 | +0.024 [−0.102, +0.153] | +0.0067 [−0.0054, +0.0196] | 1.9% | FAIL |
| E5-KC | yes | yes | E5-K's | 4.4513 | +0.022 [−0.104, +0.151] | +0.0047 [−0.0073, +0.0176] | 1.9% | FAIL |

- **R (readout refit alone).** fr's published readout is already the converged refit: `pread.fit_grouped_native`
  ran 785 iterations and completed. A further refit on the same values and attention is fr itself. A readout refit
  **cannot recover identity from the existing values.**
- **E5-K (contextual keys).**
  - The keys were stepped through fr's frozen readout. Dev fell from 4.4568 to 4.4504 (best at iteration 55,
    patience 20).
  - The readout was then refitted: 708 iterations, complete, gradient max 9e-8, 11,039 s.
  - The keys improve prediction by about 0.005 bits/token on dev. They do not recall the name:
    - S − S(fr) crosses 0 with the frozen readout (+0.006 [−0.006, +0.019]) and after the refit;
    - swap is unchanged.
- **E5-C (identity read, fr's attention).** β is one scalar per query class (8 k-means classes, seed 0) and was
  fitted on ordinary training text. The fitted β is [−0.19, 1.05, −0.06, −0.22, −0.16, −1.37, 0.30, 0.06]. The copy
  term is real (one class at +1.05) but has almost nothing to copy, because fr's attention on X is small.
  - S falls by a tiny but significant 0.002.
  - Dev cost: −0.0002 bits/token.
- **E5-KC.** Its β is close to E5-C's: [−0.24, 1.05, −0.03, −0.29, −0.08, −1.60, 0.23, 0.11]. It adds 0.0002
  bits/token on dev over E5-K, and nothing to name recall.

## Why: the keys do not route to the name (attention on X at the frame's last position, 270 frames)

| arm | median | mean | p75 | frames with weight > 0.5 |
|---|---|---|---|---|
| fr | 0.027 | 0.041 | 0.035 | 0% |
| E5-K | 0.036 | 0.057 | 0.047 | 0% |

- The pre-check showed that routing is the binding constraint. With all attention forced onto X, S rises to +0.49,
  although X still trails the best other name by a median 3.3 logits.
- The contextual keys raise the weight on X by about a third, from 0.027 to 0.036. That is nowhere near the routing
  the recall needs.
- The ordinary training text gives the keys little reason to attend to "the word after *named*". The fit took the
  0.005-bit general gain instead.
- The copy term multiplies attention, so it cannot work without routing. The registered expectation (keys alone
  struggle on swap) holds. It holds because routing did not move, not because of identity decoding: identity
  decoding was never reached.

## Repetition and contamination (protocol v2 admission)

Free generation from START, 300 sentences per arm, T 0.7 top-k 20, same seeds per arm (`runs/e5/gen.log`):

| arm | token repeats an earlier one | repeated trigrams | runs of 3 | mean length |
|---|---|---|---|---|
| fr | 0.061 | 0.0063 | 0 | 12.4 |
| E5-C | 0.059 | 0.0047 | 0 | 11.7 |
| E5-K | 0.050 | 0.0025 | 0 | 11.8 |
| E5-KC | 0.056 | 0.0035 | 0 | 11.8 |

- No arm with the identity read repeats more than fr. The copy term (β applied only where attention lands) does not
  act as an uncontrolled content reinforcer here. However, attention barely reaches earlier tokens, so this is weak
  evidence about the term in general.
- A one-token or two-token prefix has no attention pairs. Generation pads the batch with a dummy 3-token sequence and
  reads the real position. Frames of 3 or more tokens, which includes every NAME-RECALL frame, take the unchanged
  path.

- The protocol's full admission check was **not run**. That check is P(repeat | loop) and FREE − TRUE drift at
  k = 4..7, on dev 11000–12999. No arm passed the gate, so no arm is a candidate for admission. The free-generation
  repetition above is a screen only.

## What this means

- **Under fr's local learning rule, a supplied previous-word feature is not enough to learn binding.** The block
  had the feature and used it for a small general gain. It did not learn to address the name. Wording for the
  video: the previous-word feature is supplied by construction, and the block did not learn induction from it.
- **The identity read is not the missing piece while attention does not route.** This keeps the open problem at
  *addressing from language* (as in the integration night's finding), not at decoding.
- **Bounded exception closed.** This was a single exception to architectural convergence. It is closed with a
  negative result, and no further architectural variants follow from it.

## Provenance

- Code: `v6/e5_fit.py` (git log of that file; the `reference_sha` in each npz).
- Data: fr's TinyStories training sentences (N_att 15,000, N_ro 30,000) and the coop100k representations
  (`data/ts/embed-100000-svd-64.npz`, equal to `ckpt/fblock-F1-100k`).
- No NAME-RECALL frame was fitted on.
- Engine for parity and the native attention: qlm main e955b97, through `qlm.AttentionStep`.
- Threads: 3 for E5, 1 for BENCH-002 (4-core budget).
