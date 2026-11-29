# QLM-BLOCK-PARITY-001: primary results (stage `primary`, 2026-11-29 18:44Z)

**Inputs:**
- frozen analysis `v6/parity_analysis.py --stage primary` (revision 4);
- the select split, dev 1000-2999, 25,865 tokens, in bits per word.

**Outputs:**
- analysis: `runs/parity/analysis-primary.json`, copied to `docs/tables/parity-analysis-primary.json`;
- 40 entries appended to `docs/results/compression-record.jsonl`.

**Data:**
- transformers: 3 seeds each;
- Q-LM: deterministic fits, every checkpoint engine-qualified, memory arms under memory semantics v2;
- confirm5 is sealed and was not read.

**Pending:** the sensitivity controls (the 24k-step and no-holdback transformers, and F3 with the
40k readout) are still running. They will be reported by `--stage controls`. Until then, every 100k
reading carries revision 3's open qualification.

## The arms (bits per word)

| size | F0 | F1 | F2 | F3 | TF-L0 | TF-FFN | TF-ATT-1 | TF-ATT-4 | TF-FULL-1 | TF-FULL-4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1k | 6.620 | 6.537 | 6.514 | 6.492 | 9.693 | 7.775 | 7.274 | 6.598 | 7.108 | 6.718 |
| 10k | 5.628 | 5.499 | 5.528 | 5.329 | 7.278 | 5.606 | 5.410 | 5.202 | 5.072 | 5.100 |
| 100k | 5.193 | 5.016 | 5.173 | 4.877 | 6.066 | 4.990 | 4.472 | 4.176 | 3.972 | 3.954 |

F3 at width 32, 100k: 4.924. TF-FULL-4 at width 64: 7.736, 5.518 and 4.320 at 1k, 10k and 100k.

## The frozen readings

A reading counts only if all three hold: its 95% story-bootstrap interval excludes 0, its size is
at least 0.05, and it exceeds the transformer seed range.

The **block** gap is F3 minus TF-FULL-4:

| size | gap | 95% interval | counts? |
|---|---|---|---|
| 1k | −0.226 | [−0.271, −0.182] | no: inside the seed range of 0.245 |
| 10k | +0.229 | [+0.201, +0.256] | yes |
| 100k | +0.922 | [+0.882, +0.964] | yes |

Scaling: the gap **widens** across both steps on both ladders.

| ladder | 1k to 10k | 10k to 100k |
|---|---|---|
| width-32 | +0.456 | +0.740 |
| mixed | +0.456 | +0.693 |

Q-LM gains 1.62 bits from 1k to 100k; TF-FULL-4 gains 2.76.

**Component shortfalls** are differences of differences: the transformer's saving minus Q-LM's
saving, at 100k.

| component | shortfall | 95% interval | Q-LM saves | TF saves | counts? |
|---|---|---|---|---|---|
| representation and decoding (F0 − TF-L0) | −0.873 (Q-LM better) | [−0.920, −0.828] | | | yes |
| retrieval alone: (L0−ATT4) − (F0−F1) | **+1.713** | [+1.655, +1.772] | 0.177 | 1.890 | yes |
| transformation alone: (L0−FFN) − (F0−F2) | **+1.056** | [+1.018, +1.092] | 0.020 | 1.076 | yes |
| transformation on retrieval: (ATT4−FULL4) − (F1−F3) | +0.082 | [+0.062, +0.104] | 0.140 | 0.222 | yes |

Retrieval and transformation alone also count at 1k and 10k. Transformation on retrieval does not
count at 1k or 10k: there, Q-LM's memory saves more on top of retrieval than the transformer's MLP
does.

**Breadth (heads):**
- TF-ATT-1 to TF-ATT-4 counts at every size: 0.675, 0.208 and 0.295 bits.
- With the MLP present, heads do not matter beyond 10k: FULL-1 to FULL-4 is −0.027 and +0.018.

**Width:** width 64 is worse than width 128 at every size: +1.018, +0.418 and +0.366.

## A caution on the component readings (an observation, not a frozen reading)

The differences of differences assume the two families start from comparable bases. They don't.
- **The two bases differ:** TF-L0 is 0.87 to 3.07 bits worse than F0. This is AdamW against the
  closed-form, ML-fitted readout at 6,000 steps with early stopping.
- **The transformer components start lower:** their savings are measured from a much weaker
  starting point, so they include some catch-up that Q-LM's closed-form base already has.
- **The registered shortfalls are upper bounds** on what each component lacks. The arm-against-arm
  endpoints are the complementary view.

**Endpoint gaps** (Q-LM minus transformer; positive means Q-LM is worse):

| size | F1 − ATT-4 | F1 − ATT-1 | F2 − FFN | F3 − FULL-4 |
|---|---|---|---|---|
| 1k | −0.062 | −0.737 | −1.261 | −0.226 |
| 10k | +0.297 | +0.089 | −0.078 | +0.229 |
| 100k | **+0.840** | +0.545 | +0.183 | **+0.922** |

At 100k, the retrieval endpoint gap (F1 − ATT-4):
- by retrieval eligibility: +0.934 where the target appeared earlier in the sentence; +0.834 where
  it did not;
- by position: +0.258 at positions 0-1; +0.916 at positions 5 and later.

## The largest architectural shortfalls

**1. Retrieval (what is read, and how it is used): the dominant shortfall at scale.**
- Both views agree:
  - the registered shortfall is 1.71 bits;
  - the F1 − ATT-4 endpoint is 0.84 bits;
  - even a one-head transformer is 0.55 bits ahead.
- Q-LM's reads save 0.18 bits at 100k. Attention saves 1.89.
- The gap is not mainly copying: it is nearly as large on tokens that did not appear earlier.
- It grows with position, so it is about using context in general.
- **The interpretation** (a hypothesis, not a result): Q-LM reads raw input embeddings, through
  fixed addressing. Attention learns what to retrieve (values) as well as where to look.
- This is the target of QLM-REPRESENTATION-001: **learned value representations**.
- Breadth is a secondary part. Attention-only transformers gain 0.30 bits from four heads over one;
  Q-LM has one route set.

**2. Transformation alone: large in the registered reading, small at the endpoints.**
- Q-LM's memory alone saves 0.02 bits at 100k. The FFN saves 1.08 from a weaker base.
- At the endpoints, F2 is only 0.18 bits behind TF-FFN at 100k, and ahead at 1k and 10k.
- The closed-form base already captures most of what a one-block FFN gives without context.
- The remaining shortfall is real but secondary.

**3. Data scaling.**
- The block gap widens with data: −0.23, then +0.23, then +0.92.
- Q-LM's closed-form components gain less from 100× more data than gradient-trained ones.
- At 1k, Q-LM matches or beats every transformer arm.

**Transformation on retrieval is close to parity:** +0.08 at 100k, and Q-LM is ahead at 1k and 10k.

## What this does not establish

- **These are select-split readings.** confirm5 is sealed pending review.
- **Sensitivity is pending.** If 24,000 steps improve the transformers at 100k, the transformer
  readings there are measured at a short budget. If the 40k readout improves F3, Q-LM's 100k arms
  are readout-limited. The controls stage will say which readings could reverse.
- **The interpretation of shortfall 1** (learned values) is a hypothesis for REPRESENTATION-001 to
  test. The data here doesn't separate value learning from query and addressing learning.
