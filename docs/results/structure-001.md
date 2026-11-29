# QLM-STRUCTURE-001 stage 1: results (2026-11-29)

**Protocol:** `docs/qlm-structure-001-protocol.md` (frozen before any S0 or S2 per-token output).

**Inputs:** probability-space mixtures, with weights fitted by EM per position band and
cross-fitted across story-disjoint halves of select (dev 1000-2999, 25,865 tokens), at 100k.

**Tables:** `docs/tables/structure001.json` and `.log`.

**Reproduction gate passed.** S0 rescored at 3.983226 and S2 at 3.955794, against 3.9832 and
3.9558 recorded.

## Result

| mixture | bits | minus its better component [95%] | counts | weight on the second model, by band (fold 0: 0-1 / 2-4 / 5-9 / 10+) |
|---|---|---|---|---|
| **M(S2, F3)** (primary) | 3.9513 | −0.0045 [−0.0068, −0.0023] | no | 0.06 / 0.03 / 0.03 / 0.02 |
| M(S0, F3) | 3.9782 | −0.0050 [−0.0077, −0.0024] | no | 0.06 / 0.04 / 0.04 / 0.03 |
| M(S2, F1) | 3.9521 | −0.0037 [−0.0058, −0.0016] | no | 0.02 / 0.02 / 0.03 / 0.01 |
| M(S0, S2), lexical control | 3.9547 | −0.0011 [−0.0022, −0.0001] | no | — |
| M(F1, F3), embedding control | 4.8570 | −0.0196 [−0.0254, −0.0143] | no | — |
| **M(S2, TF)**, reference | **3.7824** | **−0.1734 [−0.1885, −0.1583]** | **yes** | **0.37 / 0.47 / 0.51 / 0.51** |

M(S2, F3) − M(S0, S2) = −0.0035 [−0.0057, −0.0012]; it does not count.

**Reading (frozen rule): not complementary at this resolution.** The intervals hold the mixture
weights fixed, so they are slightly optimistic. That does not affect a null.

## Where the second model helps (mixture minus S2, by group)

| group | + F3 | + TF |
|---|---|---|
| positions 0-1 | −0.001 | −0.028 |
| positions 2-4 | −0.004 | −0.152 |
| positions 5-9 | −0.008 | −0.243 |
| positions 10+ | −0.003 | −0.189 |
| top-50 words | +0.004 | −0.127 |
| ranks 51-500 | −0.005 | −0.193 |
| rarer words | −0.048 | −0.480 |
| retrieval-eligible | +0.002 | −0.215 |
| not eligible | −0.005 | −0.171 |

**Descriptive only:**
- per-token bits of S2 and F3 correlate at 0.876;
- F3 gives the target more probability than S2 on 28.4% of tokens;
- the unattainable per-token oracle is 3.717.

## What this says

1. **Under a probability mixture, the embedding-native block adds very little to the lexical
   model.**
   - At 100k, F3 earns 2-6% of the mixture weight.
   - It adds a measurable 0.0045 bits, with an interval excluding 0, but under the practical
     threshold of 0.05. F1 adds 0.0037.
   - The visible part of F3's contribution is on rarer words (−0.048, descriptive).
   - This tests only one way of combining the two families, a mixture of predictions. Other
     integrations remain untested and could do better: combining states, or structure-informed
     addressing.

2. **A one-layer transformer carries a great deal that S2 lacks**, and gets half the weight.
   - Its contribution grows with available context: −0.03 at positions 0-1, −0.24 at 5-9.
   - It is largest on rarer words (−0.48).
   - It is similar on retrieval-eligible tokens (−0.22) and others (−0.17), so it is general use
     of context, not copying.

3. **Together with BLOCK-PARITY-001 and CONTEXT-001, this narrows the problem.** Q-LM's deficit is
   not word statistics, which S2 matches the transformer on (3.956 against 3.958), or read
   capacity. It is the contextual information the transformer adds on top of word statistics. That
   is the target for ROLE-001 and what follows, and the S2+TF mixture is a measuring stick for it:
   - a Q-LM component counts as capturing that information when its mixture with S2 approaches
     M(S2, TF)'s 3.78;
   - F3 currently reaches 3.95.

**Not tested:** the grammar-induction learner; combining computational states; refitting either
family. confirm5 stays sealed.
