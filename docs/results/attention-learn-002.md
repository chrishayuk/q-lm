# QLM-ATTENTION-LEARN-002: content against position in learned attention (10k)

**Protocol:** `docs/qlm-attention-learn-002-protocol.md`, including its interpretation note.

**Setup:**
- the same mechanism and checks as ATTENTION-LEARN-001;
- every arm learned from exactly uniform, with strict admissibility (all steps of all arms ended by
  early stopping or optimiser convergence);
- choices made on dev 0-999; report on select (development); confirm5 sealed.

**Tables:** `docs/tables/attnlearn2-10k.{json,log}`.

## Result

| arm | learned | parameters | best dev 0-999 (round) | select |
|---|---|---|---|---|
| U | none | 0 | 5.3334 | 5.3371 |
| C | M only, s = q M k (content) | 289 | 5.2956 (2) | 5.2996 |
| **P** | bb only, s = bb[band] (position) | **4** | 5.2744 (3) | **5.2766** |
| CP | M + bb (ATTENTION-LEARN-001's L-U) | 293 | 5.2555 (3) | 5.2659 |

| contrast | diff [95% story bootstrap] | counts | 0-1 | 2-4 | 5-9 | 10+ |
|---|---|---|---|---|---|---|
| **P − U** | **−0.0605 [−0.0691, −0.0522]** | **yes** | −0.017 | −0.053 | −0.060 | −0.090 |
| C − U | −0.0374 [−0.0426, −0.0321] | no | −0.017 | −0.049 | −0.051 | −0.023 |
| CP − P | −0.0106 [−0.0165, −0.0047] | no | −0.010 | +0.007 | −0.020 | −0.014 |
| CP − C | −0.0337 [−0.0422, −0.0254] | no | −0.010 | +0.003 | −0.029 | −0.081 |

- **P's share of CP's gain over U is 0.85** (descriptive).
- **P's learned biases** (distance ≤1, ≤3, ≤7, more): +1.18, +0.60, −0.08, −1.71.
- **Effective reads at 10+** (of 13.2): P 8.56, C 12.42, CP 8.54 (ATTENTION-LEARN-001).

## Readings

1. **Learned distance weighting carries most of the learned-attention gain.** Four parameters
   recover 85% of it on select (P − U counts; CP − P does not).
2. **Content relevance adds a real but small amount beyond position:** −0.011, with an interval
   excluding 0, under the threshold. Per the interpretation note, that is not shown to be useless,
   and it matters next to a remaining gap of about 0.064 to TF-ATT-4.
3. **The long-range gain is position, not content.** At 10+, P gains −0.090 and C only −0.023.
   CP − C is −0.081 there. The growing gain with sentence position in ATTENTION-LEARN-001 was
   mostly learned recency weighting, not content-addressed retrieval of distant words.
4. **Selectivity comes from position.** P and CP concentrate equally (about 8.5 effective reads at
   10+). Content alone stays near-uniform (12.4).

## Implications (constant-cost attention)

- **Position-only attention can be executed exactly from four per-band value sums and counts**, at
  a constant cost per token in context length. Its attention memory is bounded: the last 7 tokens'
  values for the three near bands, plus the distant band's sum and count.
- With 4 parameters, it reaches 5.2766 at 10k: below TF-ATT-1's 3-seed mean (5.410), and 0.075 from
  TF-ATT-4 (5.202).
- **The next experiment, ATTENTION-LEARN-003, is query-dependent bands:** s_tj = q_t · a_band(j),
  68 parameters. It nests P exactly through eq1's constant component, and keeps the constant-cost
  form.

## Caveats

These are development results at 10k. The combined model's extra 0.011 has to be weighed against
its O(n) per-token cost.
