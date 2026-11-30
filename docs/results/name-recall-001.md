# QLM-NAME-RECALL-001: BC-100k's read does not recall which name; content finds it, distance drowns it

**Protocol:** `docs/qlm-name-recall-001-protocol.md`, frozen 2026-11-30T23:31Z before any run.

**Run:** 2026-11-30T23:31:48Z–23:32:17Z; 270 runs of `qlm block explain` (qlm main aa0c986), one
thread, on `ckpt/fblock-F1-100k-att-learnBC` (43e608f2…). Tables: `docs/tables/namerecall001.{json,log}`.

**Design:** 54 names × 5 single-sentence frames. The earlier name is substituted; everything else
is fixed.

## Readings

| reading | result |
|---|---|
| **1. Specific boost** S = read(N) − mean read(other names), mean over names (95% bootstrap over names) | **+0.028 [−0.078, +0.137]: does not count** (needs an interval excluding 0 and at least 0.25) |
| 2. Generic boost G (names against all words), and S / G | G = +0.109; S / G = 0.25 |
| 3. The read improves / worsens N's rank among the 54 names | 38.1% / 38.5% |
| 3. N is the top name, with the read / without it | 2.2% / 1.9% |

**By frame:**

| frame | distance to X | mean S | mean G | weight on X | X's content rank |
|---|---|---|---|---|---|
| F1 the girl named X … the girl named | 11 | +0.022 | +0.517 | 5.4% (of 14) | 1.2 |
| F2 a boy named X … the boy named | 10 | +0.021 | +0.079 | 5.4% (of 13) | 1.7 |
| F3 once there was a dog named X … the dog named | 7 | +0.047 | −0.117 | 12.4% (of 13) | 1.8 |
| F4 the cat named X … the cat named | 8 | +0.024 | −0.145 | 6.1% (of 11) | 1.7 |
| F5 my friend named X … my friend named | 8 | +0.024 | +0.213 | 5.8% (of 11) | 1.4 |

The content rank is the earlier name's rank among the candidates by content score (q M k), where
1 is the highest.

## What it shows

1. **The read does not carry the earlier name's identity.** Holding the sentence fixed and
   changing the name moves the read's push on that name by +0.03 logits on average, relative to
   other names. That is indistinguishable from 0. The read improves the name's rank no more often
   than it worsens it.
2. **The Lily example generalises.** There, the read raised every name about equally. Across 54
   names and 5 frames, it does the same. Whether that generic push is positive or negative depends
   on the frame (G ranges from −0.15 to +0.52).
3. **Content finds the name; distance drowns it.** In every frame the earlier name has the best or
   near-best content score of any candidate (mean rank 1.2 to 1.8). It still receives only 5% to
   12% of the attention, because it is 7 to 11 words back, where the learned distance preference
   is negative (8+ is one band at −1.162 on BC). Even where it is read, the value read is the
   name's own vector, which carries "name-like" more than "this name" through the readout.

## Limits

- One checkpoint (BC-100k), with its early-stopped readout (LEARNING-CURVE-001 section 7
  qualifies sizes, not this null's direction).
- Single-sentence frames only. Five frames, chosen in advance, not sampled from data.
- Logit parts are parsed at the CLI's printed precision (3 decimals). That is far below the
  0.25 threshold.

This is the registered baseline for identity-specific recall. Any later mechanism (story-level
context, extended bands, other value or key forms) can be measured against it unchanged.
