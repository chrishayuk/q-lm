# QLM-GENERATION-001: learned attention's gain carries into generated sentences (100k)

**Protocol:** `docs/qlm-generation-001-protocol.md`, frozen 2026-11-30 (commit 89e37e5) before any
generation, with one analysis-crash amendment (23:05Z) that changed no reading.

**Run:**
- generation 2026-11-30T23:00:01Z–23:01:59Z, scoring 23:04:11Z–23:06:33Z (`docs/tables/gen001.log`);
- Q-LM on one CPU thread through the `qlm` CLI; transformers and judges on MPS;
- overlapped with the research session's short 1k experiments (LEARNING-CURVE-001's 10k
  qualification had been stopped).

**Data:**
- outputs in `docs/stories/gen001/`: 400 prompted continuations (P) and 100 unprompted (E) per arm
  and seed;
- tables in `docs/tables/gen001.json`;
- the blind reading set in `blind.txt`, with its key in `blind-key.json`.

**Qualification, before freezing:** every arm reproduced its recorded per-token select scores with
a gap of 0.0, and J1 its held score (protocol section 4).

> **Qualification, 2026-11-30T23:42Z (after the results; readings unchanged).** U-100k had one readout fit; B
> and BC had three rounds of attention steps, each followed by a readout refit. An exploratory 1k
> measurement by the research session (`docs/tables/explore/es-refit-1k.json`) found that giving
> uniform attention the same extra refits makes it as good as BC: early-stopped BC − U at 1k is
> entirely readout optimisation. Under the penalised readout, BC − U is −0.007 (n.s.).
> - **So BC − U and B − U here are not clean attention effects.** Nor is the 85% share derived
>   from them. They are not to be presented as "what learned attention adds" until a
>   refit-matched U exists at 100k.
> - **BC − B is matched,** since both had rounds, and so is the comparison with the transformers'
>   own training. The ordering reading compares arms with different readout optimisation.
> - The registered readings, and their computation, stand as recorded. This note qualifies their
>   interpretation.

## Per arm (P: 100 prompts × 4 continuations; transformers per seed)

| arm | select | J1 | J1-10 | J2 (bits/word) | self | length | end rate | distinct-2 |
|---|---|---|---|---|---|---|---|---|
| UNI (floor) | | 13.160 | 13.207 | 11.618 | 8.000 | 12.2 | 0.95 | 0.812 |
| U | 4.8069 | 6.549 | 6.975 | 8.967 | 4.662 | 9.9 | 1.00 | 0.721 |
| B | 4.6790 | 6.161 | 6.602 | 8.772 | 4.524 | 9.2 | 1.00 | 0.734 |
| BC | 4.6474 | 6.090 | 6.578 | 8.691 | 4.462 | 9.4 | 0.99 | 0.727 |
| TF-ATT-1 s1 / s2 / s3 | 4.474 / 4.496 / 4.445 | 5.904 / 6.135 / 6.030 | 6.465 / 6.735 / 6.558 | 8.709 / 8.954 / 8.890 | 4.673 / 4.819 / 4.771 | 10.1 / 9.9 / 9.7 | 1.00 | 0.699 / 0.714 / 0.734 |
| TF-ATT-4 s1 / s2 / s3 | 4.184 / 4.180 / 4.165 | 5.238 / 5.333 / 5.345 | 5.643 / 5.692 / 5.783 | 8.368 / 8.362 / 8.465 | 4.418 / 4.450 / 4.475 | 9.9 / 10.3 / 9.7 | 0.99–1.00 | 0.708–0.719 |

J1, J1-10 and self are in bits per token, lower is better. The `<unk>` rate is at most 0.001 and
the repeated-bigram rate at most 0.006 in every arm.

## Readings (paired bootstrap over the 100 prompts; counts at an interval excluding 0 and |diff| ≥ 0.05 on J1)

| reading | J1 | J2 | J1-10 | E (J1 / J2) | counts |
|---|---|---|---|---|---|
| **1. BC − U** | **−0.459 [−0.683, −0.228]** | −0.276 [−0.457, −0.092] | −0.396 [−0.654, −0.131] | −0.483 / −0.188 | **yes** |
| **2a. B − U** | **−0.388 [−0.625, −0.146]** | −0.195 [−0.381, −0.011] | −0.372 [−0.639, −0.107] | −0.539 / −0.419 | **yes** |
| 2b. BC − B | −0.071 [−0.268, +0.131] | −0.082 [−0.254, +0.089] | −0.024 [−0.224, +0.179] | +0.056 / +0.231 | no |
| 3. BC − TF-ATT-1 (3 seeds) | +0.068 [−0.135, +0.260] | −0.159 [−0.345, +0.017] | −0.008 [−0.225, +0.205] | +0.112 / +0.194 | no (the judges disagree in sign) |

Per seed, BC − TF-ATT-1 on J1 is +0.186, −0.045 and +0.060, and on J2 −0.018, −0.263 and −0.199.

**Degenerate-text guard:** no contrast triggered it. Distinct-2 differences lie between −0.007
and +0.012, and end-rate differences between −0.005 and 0.

**4. Ordering:** the five arms rank identically on select and on J1 (Spearman 1.0):
U > B > BC > TF-ATT-1 > TF-ATT-4.

## What it shows

1. **Learned attention improves generated sentences, not only the select loss.** BC's
   continuations cost 0.46 bits per token less than uniform attention's under J1. The out-of-domain
   judge (GPT-2), the length-matched reading and the unprompted set all agree in sign. Length,
   end rate and variety do not change, so this is not shorter or blander text.
2. **Most of the generation gain is distance.** Learned distance bands alone (B) give 0.39 of
   BC's 0.46 on J1 (85%). Content adds a further 0.07, which does not count here. This repeats the
   select-loss finding of ATTENTION-LEARN-002 (85% of the 10k gain from four distance biases) in a
   different measurement.
3. **BC and the one-head transformer cannot be separated in generation.** On select, BC trails
   TF-ATT-1 by 0.175 bits. In generation, J1 puts BC 0.07 behind and J2 puts it 0.16 ahead. Both
   intervals include 0, and the registered sign rule is not met. The four-head transformer is
   clearly ahead of both on J1, by about 0.8 bits.
4. **The judges respect the ordering.** J1 ranks the arms exactly as select does, and the unigram
   floor sits far below every arm (13.16 on J1).

## Limits

- **Every model is sentence-level.** Continuity across sentences, and keeping a character from one
  sentence to the next, was not measured and cannot be with these models (registered in advance).
- **The readouts are early-stopped and unpenalised** (ATTENTION-SCALE-001). LEARNING-CURVE-001
  section 7 qualifies their sizes at about 0.05 bits on select. If a penalised readout replaces
  them, this experiment is re-run, not patched.
  - At 1k, exploration (not yet qualified) shows how much the start can matter. From W = 0, U
    scores 6.761 on select; from an incompatible warm start it scores 9.653.
  - **So the directions here are reliable; the sizes (0.46, 0.39, the 85% split) are qualified by
    the readout rule**, as the select contrasts are. The penalised readout may change both U and BC.
- **The judges are judges.** J1 is a 4-layer transformer trained on the same data. J2 is out of
  domain and reads lowercase, space-separated text. Neither is a reading by a person; the blind
  set is for that.
- **These are development results:** dev 0-999 prompts, one sampling temperature, 100 prompts.
  confirm5 is sealed.

## Amendment 1: a refit-matched U (2026-12-01)

**Registered before it was run** (protocol Amendments; commit 5c80940). U is regenerated from
`ckpt/fblock-F1-100k-att-uniformU-refit3`: uniform attention, with its readout refitted three more
times, matching B's and BC's rounds. Its select score is 4.7547; the CLI reproduces it (4.754680).
Same prompts, seeds and sampling. Every other arm's outputs are reused byte for byte, since they
are deterministic and unchanged.

Generation ran 2026-12-01T00:17:39Z–00:17:56Z and scoring 00:18:00Z–00:20:39Z
(`docs/tables/gen001-amend1.{json,log}`; outputs in `docs/stories/gen001-amend1/`).

| reading (P; J1 counts at an interval excluding 0 and ≥ 0.05) | original (1-fit U) | **Amendment 1 (refit-matched U)** | J2 | J1-10 | E (J1 / J2) |
|---|---|---|---|---|---|
| BC − U | −0.459 [−0.683, −0.228], counts | **−0.334 [−0.536, −0.130], counts** | −0.234 [−0.381, −0.085] | −0.381 | −0.313 / +0.058 |
| B − U | −0.388 [−0.625, −0.146], counts | **−0.263 [−0.478, −0.046], counts** | −0.153 [−0.317, +0.018] | −0.357 | −0.369 / −0.173 |
| BC − B | −0.071 (n.s.) | −0.071 (n.s.; unchanged) | −0.082 | −0.024 | |
| BC − TF-ATT-1 | +0.068 (does not count; the judges disagree) | unchanged | −0.159 | −0.008 | |

**Other readings:**
- The ordering on J1 still matches select (Spearman 1.0, with U at 4.7547).
- No guard triggered. Against U, distinct-2 differences are +0.001 and +0.008, and end-rate
  differences −0.003 and 0.
- The refit-matched U writes no longer, no more varied, and no differently ending text than the
  1-fit U.

**What changes:**
- **Learned attention still improves generated sentences over uniform attention once refits are
  matched.** It's smaller than first reported: −0.33 against −0.46 bits per token on J1. GPT-2
  and the length-matched reading agree.
- About a quarter of the originally reported generation gain was extra readout optimisation.
- Distance-only bands (B) give −0.26 of BC's −0.33 on J1, about 79%. That is a ratio of matched
  contrasts, not a registered reading. B − U on J2 has an interval including 0.
- On the unprompted set, BC − U on J2 reverses sign (+0.058). This is descriptive; the E set is a
  robustness check.

**Qualification that stands:** the early-stopped readout rule (about 0.05 bits, path-dependent).
The penalised-rule versions remain future work.
