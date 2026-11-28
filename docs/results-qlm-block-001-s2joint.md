# QLM-BLOCK-001 S2-joint results (100,000 sentences)

Plan: `docs/qlm-block-001-s2-plan.md`, revisions 1 to 3.

**Setup.**
- Native engine: graph reads (`qlm-graph`) and the signed decoder (`qlm-decode`). The decoder
  reproduces the dense reference's 4.9169 at 10,000 exactly.
- Fitted on development 0–999; scored on the select split (25,865 tokens).
- 1,000 generated sequences per arm, seed 1, each scored whole.
- Tables: `docs/tables/s2j-*-100k.txt`, `s2j-breaks-100k.txt`, `s2j-quality-100k.txt`.
  Sequences: `docs/stories/s2j/`.

## Prediction (select split, bits per token)

| arm | all | 0–1 | 2–4 | 5+ |
|---|---:|---:|---:|---:|
| S0, mixture | 4.0236 | 5.1317 | 3.8929 | 3.7942 |
| S0 + signed decoder | 3.9832 | 5.1320 | 3.8354 | 3.7497 |
| S1 + signed decoder (HMM roles) | 3.9769 | 5.1306 | 3.8178 | 3.7464 |
| cur (the current-word feature, no reads) | 3.9708 | 5.1272 | 3.8324 | 3.7318 |
| class (content attention, reads classes) | 3.9615 | 5.1272 | 3.8313 | 3.7172 |
| identity (content attention, reads words) | 3.9555 | 5.1272 | 3.8274 | 3.7088 |
| randmass (random reads, matched mass) | 3.9521 | 5.1272 | 3.8338 | 3.7009 |
| dist4 (the four nearest words) | 3.9514 | 5.1272 | 3.8338 | 3.6998 |
| *1-layer Llama (same tokens)* | *3.9583* | *5.142* | *3.861* | *3.697* |

- **Signed decoding alone gains 0.040 at 100,000.** At 10,000 it was −0.003.
- **The reads gain about 0.015–0.019 over cur,** at 5 and beyond. Learned identity
  attention is *not* better than the nearest-words or random controls.
- The block ties the 1-layer transformer on bits per token. This is not like for like: the
  transformer has 1.35M parameters and four minutes of training, while Q-LM's tables hold
  millions of counted bindings.

## Generation (1,000 sequences, unrestricted)

| arm | novel-context rate | breaks after novel contexts at 12 bits [95% bootstrap over sequences] | after familiar contexts | sentence proxy: mean, token-weighted |
|---|---:|---:|---:|---:|
| real held-out sentences | 18% | 5.7% [4.8, 6.5] | 3.1% | 3.538, 3.587 |
| S0, mixture (BLOCK-001 earlier) | 24% | 23.3% [21.8, 24.9] | 11.3% | 5.694, 6.038 |
| **S0 + signed decoder** | 20% | **18.8% [17.3, 20.3]** | 8.7% | 5.131, 5.378 |
| S1 + signed decoder | 19% | 18.0% [16.6, 19.5] | 8.2% | 5.044, 5.275 |
| cur | 20% | 19.7% [18.2, 21.3] | 8.2% | 5.071, 5.294 |
| identity | 20% | 20.7% [19.0, 22.4] | 7.7% | 5.117, 5.295 |
| class | 20% | 18.4% [16.8, 19.9] | 7.8% | 4.984, 5.198 |
| dist4 | 19% | 21.0% [19.2, 22.8] | 7.3% | 5.051, 5.239 |
| randmass | 19% | 20.4% [18.6, 22.0] | 7.6% | 5.069, 5.235 |
| *Llama, attention only* | 34% | 12.1% [10.5, 13.9] | 9.2% | 5.044, 5.179 |
| *Llama, 1 layer* | 31% | 10.6% | 7.3% | 4.649, 4.762 |

## Against the criteria

- **The joint signed decoder is what changes generation.**
  - Replacing the mixture: novel-context breaks fall from 23.3% to 18.8%, with
    non-overlapping intervals.
  - Sentence quality improves by 0.56 bits, to about the attention-only transformer's level.
  - It is the largest generation gain Q-LM has had, and it involves no attention.
- **S2's attention criterion fails.**
  - No reads arm beats the signed decoder without reads; every interval overlaps.
  - Learned identity attention does not beat dist4 or randmass (it is nominally worse).
  - Class reads and the roles do best, within noise.
- **Novelty is not held.** The signed decoders make fewer novel contexts than the mixture (about
  20% against 24%). That is closer to real text's 18%, but part of the break-rate gain may be
  conservatism, so the plan's "novelty held" condition is not met.
- **Still to do:** bootstrap of the differences between arms (the per-arm intervals here largely
  overlap); a second seed; the valid sentence rate (blind labels).

## Coverage (`v5/s2_coverage.py`; `docs/tables/s2j-coverage-identity-100k.txt`)

**Method.** The identity arm's 1,000 generated sequences, joined token by token with the judge's
break marks.

| generated tokens | tokens | with any read | mean reads | mean attention mass | a read supports the generated token |
|---|---:|---:|---:|---:|---:|
| after a novel context | 2,637 | 30.9% | 0.57 | 0.093 | 24.5% |
| after a familiar context | 10,333 | 33.9% | 0.70 | 0.115 | 31.4% |
| novel context, break | 546 | 19.4% | 0.25 | 0.061 | 4.2% |
| novel context, no break | 2,091 | 33.9% | 0.66 | 0.101 | 29.7% |
| familiar context, break | 799 | 15.4% | 0.20 | 0.049 | 4.6% |

- **Coverage is low.**
  - After a novel context, only 31% of tokens have any learned read, with mean attention mass
    under 0.1.
  - The word-to-word relevance table is too sparse: an exact (current word, earlier word) pair
    needs 5 occurrences and a measured gain.
- **Where tokens break, attention is nearly absent:** a read supports the broken token 4% of
  the time, against 30% where nothing breaks. This is a correlation (easier contexts may be the
  ones with reads), not a causal effect.

## Reading against the outcome table (plan revision 2)

**Corrected.** An earlier version of this section said the reads were found. That was not
measured, and the measurement contradicts it. The row that applies is **"sparse coverage in
novel contexts: learn feature-level rather than exact word-level relevance"**: addressing by
role or class, or by learned features (S3.1), before or alongside S3.

The joint signed decoder, rather than attention, is the component that moved generation.
