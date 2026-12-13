# QLM-VINDEX-003, stage A: rotary positions and grouped attention, in miniature

**Frozen 2026-12-13, 00:30, before any of it is implemented.** It starts only when QLM-VINDEX-002's outstanding gates have closed. Approved in principle by the owner
(second and third reviews, 2026-12-12): this model first, `sin`, `cos` and `pow` allowed as general mathematics, criteria frozen before execution.

**Question.** Can a Llama-style model be declared in the same form, with only those three additions, and match LARQL's reference bit for bit?

**Model.** `dense_f32_model`, as LARQL's own tests build it: 2 layers, width 64, 8 query heads sharing 2 key and value heads, head width 8, inner width 256, 128 tokens,
RMS norms, a gated SiLU block, separate output weights, rotary base 10,000. Seeded weights, so it shows nothing about trained values.
**Authority:** LARQL's `ReferenceBackend`, stepped, on that model's ordinary container. Read, never changed.

## Additions allowed

`map.sin`, `map.cos`, and `pow` (two operands, real, same type). Nothing else. Each refuses a result that is not finite. A need for anything more **fails the prediction**, and is
reported before it is added.

## Predicted arithmetic, read from the reference

| step | in the form |
|---|---|
| RMS norm | squares summed in f64, divided by the width, plus eps, root, inverse; multiplied, cast to f32, times the gain |
| rotary frequency | f64: `pow(base, (-2 i) / head width)` |
| rotary angle | position, from the count of rows already kept, cast to f64, times the frequency. `sin` and `cos` in f64, then cast to f32 |
| rotation | `x0 c - x1 s` and `x0 s + x1 c`, f32, pair `i` with `i + half` |
| grouped attention | the query reshaped to [2, 4, 8]; one more index letter in `contract`; no repeated keys |
| SiLU | `x * (1 / (1 + exp(-x)))`, in that order, f32 |

## Gates

| gate | passes if |
|---|---|
| A0 | every definition id, program id and test result of 002 is unchanged after the additions |
| A1 | 12 positions: logits, and the state after each attention and each block, bit-identical |
| A2 | positions 0 and 1 and a run of 200 positions, also bit-identical. The program declares no largest position |
| A3 | every defect below breaks bit-identity at some compared value |
| A4 | admission refuses: `pow` with integer operands, with mixed types, and a non-finite result at run time, leaving the state as it was |
| A5 | continuation at position 100 of 200, from a saved state, gives the same bits as an uninterrupted run |

**Defects (A3):** rotation applied to keys only; neighbouring pairs instead of halves; position off by one; frequencies computed in f32; query heads mapped to the wrong
group; mean subtracted in the norm; gate and up exchanged; sine negated.

Two of these may be too small to change any bit at this size: frequencies in f32, and position off by one, since a rotation depends only on distance in exact arithmetic. **They
are kept.** If either changes nothing, the gate fails as written, and is reported so.

## What would count against the form

A difference in bits that no ordering of existing operations removes; a need for an operation only transformers use; or a program much harder to read than the formula.

## Limits stated beforehand

- `sin`, `cos`, `pow` and `exp` come from the platform's mathematics library. The claim is for this machine and toolchain only.
- Nothing about trained models. That is stage B (GPT-2 small) and stage C (SmolLM2-135M), each with its own frozen criteria.
