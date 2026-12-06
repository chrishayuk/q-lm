# QLM-GEN-004: contextual addressing (step 1)

Status: EXPLORATORY, 2026-12-06. Development data only (training sentences 0-29,999; early stopping on dev 0-999).
Select and confirm5 are not read. No checkpoint was written or changed.

## Question

Does attention addressed by *contextual* quantities do something that lexical addressing cannot? The quantities are
what a position itself read in the first pass, its occurrence posterior and its attended role, used as query and key.
In particular, does it bind? The GEN-003 binding diagnosis found the attribute accuracy exactly at 0.50. The cause:
weights depend only on token and distance, so the two object occurrences in "n1 had a a1 o and n2 had a a2 o, and n1
played with the" get the same weights whatever the query.

## Mechanism

Base: GEN-003's H2x, frozen (FR attention and readout; learned dV, V2, Ux). Added scores: (q_t Q)·(k_j K), a bilinear
query-key term (explicit bilinear addressing). It is learned by local credit through the frozen readout (the chain rule
across one frozen stage), with no neural layer.

| arm | query / key | rank | learned |
|---|---|---|---|
| CQK | first-pass states s1 (128 = [r1, H1, K4]) | 8 | Q, K (2,048) + a third head's value table V3 (545,728) |
| LQK | embeddings (64; the lexical control) | 16 | Q, K (2,048) + V3 |
| V3 | none (FR's lexical addressing) | | V3 only (value-capacity control) |
| CQK1 | first-pass states, on **head 1's own** scores | 8 | Q, K only (2,048); every value table frozen |
| LQK1 | embeddings, on head 1's own scores | 16 | Q, K only (2,048) |

Same data, optimiser (L-BFGS), penalty (1e-7) and early stopping for every arm. Gradients were checked against finite
differences on the largest-gradient coordinates (5e-8 to 2.6e-6).

## Results: step 1 (V3, CQK, LQK)

| arm | best dev bits (0-999) | vs H2x 4.3468 | trajectory (iteration: dev) |
|---|---|---|---|
| V3 | 4.3341 | −0.0127 | 10: 4.3341, 20: 4.3375, 30: 4.3601, 40: 4.3849 |
| CQK | 4.3343 | −0.0124 | 10: 4.3343, 20: 4.3409, 30: 4.3649, 40: 4.4006 |
| LQK | 4.3351 | −0.0117 | 10: 4.3351, 20: 4.3432, 30: 4.3827, 40: 4.4140 |

**Inconclusive by design.** The 545k-parameter value table dominates. All three arms reach the same small gain by
iteration 10, then overfit, and the addressing arms overfit *faster* than V3. Step 1 cannot separate addressing from
value capacity. Hence the addressing-only arms CQK1 and LQK1, which learn 2,048 parameters each and nothing else.

## Results: addressing only (CQK1, LQK1)

Only Q and K are learned: 2,048 parameters each. Every value table, the context map, head 2 and the readout keep
H2x's values. Any change is therefore addressing alone. (Iteration 0 is the random initialisation of Q and K, which is
worse than H2x.)

| arm | best dev bits | vs H2x 4.3468 | best iteration | trajectory |
|---|---|---|---|---|
| **CQK1** (contextual) | **4.3347** | **−0.0121** | 80 | 10: 4.3426, 30: 4.3380, 50: 4.3355, 80: 4.3347, 110: 4.3349 |
| LQK1 (lexical) | 4.3408 | −0.0060 | 30 | 10: 4.3411, 30: 4.3408, 60: 4.3409 |

**Contextual addressing is worth twice lexical addressing at equal parameters, optimiser, penalty and data**, and it
keeps improving for longer: 80 iterations against 30. Without a large value table there is no overfitting. These are
the first addressing-only gains in the series.

### Where the bits move (`gen004.py classes`; dev 0-999)

Tokens are classed by the target word: COPY (a content word already in the current sentence), NEW (a content word not
yet in it), FUNCTION (the rest).

| class (share of tokens) | H2x | CQK1 Δ | LQK1 Δ |
|---|---|---|---|
| copy (0.7%) | 7.04 | −0.015 | **+0.047** |
| new (42.1%) | 6.93 | −0.004 | −0.001 |
| function (57.2%) | 2.41 | **−0.018** | −0.011 |
| all | 4.347 | −0.012 | −0.006 |

## Binding probe (the GEN-002 minimal pairs, 96)

| | signed sensitivity (nats) | sd | attribute accuracy | attention on queried / other attribute |
|---|---|---|---|---|
| H2x (CQK1 at zero) | +1.0e-5 | 0.088 | 0.50 | 0.00344 / 0.00344 |
| LQK1 | −8.1e-6 | 0.088 | 0.50 | 0.00408 / 0.00408 |
| CQK1 | +1.2e-5 | 0.083 | 0.50 | 0.00240 / 0.00240 (differ by 6e-7) |

**No binding.** The contextual query does not move attention between the two attributes according to which name is
asked about.

## Why the loss improves without binding

1. **What the gain is.** Most of CQK1's gain is on function words: −0.018 bits over 57% of tokens, so about 85% of
   the total. The rest is on in-sentence copies (−0.015, a 0.7% class). The contextual query refines *where head 1
   reads* for syntax. A determiner, a preposition or a verb's object position is predicted better when attention uses
   the position's own read and role state rather than its word. Lexical addressing cannot do this, and on copies it
   does harm (+0.047): a word-keyed query pulls attention toward the wrong earlier occurrence.
2. **Why it does not bind.** The binding objective is rare in the training sentences. "X had a A O and Y had a B O ...
   Y ... the [B]" constructions almost never occur in 30k TinyStories sentences, so local credit has nothing to bind
   to. The probe also concentrates attention elsewhere: about 0.3% of head 1's mass lands on either attribute. The
   capacity is there. The query (s1(t) includes what "the" read) and the key (s1(attribute) includes what the
   attribute position read, its owner among it) can express the match. The data does not ask for it.
3. **Consequence.** Binding will not emerge from predictive loss on short sentences at this scale. It needs data in
   which the binding pays (multi-sentence stories, where the queried entity is in an earlier sentence: see QLM-BND-001),
   or a binding-specific training signal. A binding signal would be a task-specific correction, which the plan defers.

## Repeat on the stronger bases

CQK1 and LQK1 on H2xL+R (`GEN004_BASE=H2xL+R`, suffix `@H2xLR`: H2xL's tables from 100k sentences and the refitted
readout, all frozen; the Q and K fit on the same 30k sentences):

| arm | best dev bits | vs H2xL+R 4.2287 | best iteration |
|---|---|---|---|
| CQK1@H2xLR | 4.2222 | -0.0065 | 70 |
| LQK1@H2xLR | 4.2242 | -0.0045 | 20 |

On the stronger base, contextual still beats lexical, but by less: 1.4× rather than 2×, and both gains are about half
their size on H2x. Some of what contextual addressing found on H2x, H2xL's larger value tables already supply.
H2xL was not repeated separately: H2xL+R contains its tables.
