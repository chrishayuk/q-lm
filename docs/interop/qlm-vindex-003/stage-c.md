# QLM-VINDEX-003, stage C: trained SmolLM2-135M

**Frozen 2026-12-13, 04:36, before anything here is implemented or run.** Stage A's program, unchanged but for extents and constants read from the plan. No operation is added.

**Question.** Do rotary positions and grouped attention stay bit-identical with trained weights, 30 layers, 9 query heads over 3 key and value heads, a rotary base of 100,000
and an output head shared with the embedding?

**Model.** The local Hugging Face cache, `HuggingFaceTB/SmolLM2-135M`, snapshot `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, 272 BF16 tensors. Read, never changed. LARQL's
encoder makes an ordinary container of it in scratch, which is deleted afterwards.
**Authority:** `ReferenceBackend`, stepped, on that container, stored representation.
**Operands.** BF16 widened to f32 by LARQL's operand store. Widening is exact. The declared-program form has no BF16 type, so **no container of the program is written** in this
stage: that is the missing storage type of `next.md`, reported, not worked around.

## Inputs, fixed now

From the generator of stage B, seed 20261214: four prompts of 8 tokens, one of 128, then one of 512, in that order.

## Gates

| gate | passes if |
|---|---|
| C1 | the four of 8 and the one of 128, every position: logits, and the state after each attention and each layer, bit-identical |
| C2 | the 512: the same |
| C3 | each of stage A's 8 defects breaks bit-identity on the first prompt of 8 |
| C4 | saved at position 64 of the 128 and resumed in a new machine: the same bits for the rest |
| C5 | `matvec`, `rotate`, `softmax` and `silu_gate` have stage A's ids |

Reported, not judged: time and peak memory; the ids of `rms_norm` and `attend`.

**Predictions.** All pass. `rms_norm` and `attend` get other ids than in stage A, because a width, a scale and a grouping are written inside them.
Two defects may be small at this size and are kept: position off by one, frequencies in f32.

## What would count against the form

As for stages A and B. The first unexplained difference stops the stage and is recorded before anything else is tried.

## Bounds

The test, one job: 2 threads, 4 GB, 60 minutes, through the shared runner. Encoding the container is part of that job. If the 512 does not finish in the time, C2 is
**not run**, and is not replaced by a shorter one.

## Limits stated beforehand

`sin`, `cos`, `pow` and `exp` are this machine's (macOS, Rust 1.98). Random tokens test arithmetic, not language. The weights stay in scratch and never enter QLM learning.
