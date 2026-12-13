# QLM-VINDEX-003, stage B: trained GPT-2 small

**Frozen 2026-12-13, 01:53, before anything here is implemented or run.** It starts after stage A has closed, whichever way that ends. No operation is added for it.

**Question.** The program of the miniature (QLM-VINDEX-002, gate N1), with other extents and trained weights: is it still bit-identical to LARQL's reference?
The miniature had seeded weights, 2 layers and 16 positions. It could not show large values, real cancellation in sums, 12 heads, 50,257 tokens or long contexts.

**Model.** The local container `transformer-series/models/gpt2.vindex3`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, all f32: 12 layers, width 768, 12 heads, inner width 3,072,
1,024 positions, output weights shared with the embedding. Read, never changed. Segment digests as its index states them are checked first.
**Authority:** `ReferenceBackend`, stepped, on that container, from its stored representation.
**The program** is the text of `tests/declared_program/program.rs` with a new `Shape`. Shape values come from the container's plan, not from memory: in particular eps
(9.999999747378752e-6, which is 1e-5 rounded to f32) and the score scale.

## Inputs, fixed now

1. The 13 tokens of LARQL's `examples/gpt2-interventions/prompt.tokens`.
2. Four random prompts of 8 tokens, then one of 128, from the generator of the miniature's test, seed 20261213, in that order.
3. One sequence of 1,025 tokens, continuing the same generator. The last must be refused.

## Gates

| gate | passes if |
|---|---|
| B1 | inputs 1 and 2, every position: logits, and the state after each attention and each layer, bit-identical |
| B2 | input 3: the same, at all 1,024 positions. Both refuse the next token, and the program's state is unchanged by the refusal |
| B3 | the miniature's six defects each break bit-identity on input 1 |
| B4 | saved at position 64 of the 128 and resumed in a new machine: the same bits for the rest |
| B5 | written as a declared-program container, opened again with the source unreadable, and run through `larql vindex3 program`: input 1 gives the same logits, and every operand has the bytes of its source |
| B6 | definition ids that do not depend on an extent (`project`, `softmax`, `gelu`) equal the miniature's |

Reported, not judged: time and peak memory of both; the production backend's distance from the reference on inputs 1 and 2; how often that distance changes the greedy choice.

**Predictions.** All pass. Only extents and limits change. `layer_norm` and `attend` get other ids than in the miniature, because a width or a scale is written inside them.

## What would count against the form

A difference in bits that no ordering of existing operations removes, a new operation, or a program that has to mention the trained values. The first unexplained difference stops
the stage and is recorded before anything else is tried.

## Bounds

One job at a time, 2 threads, 4 GB, 60 minutes, through the shared runner. If input 3 does not finish in that time, B2 is **not run**, and is not replaced by a shorter one.

## Limits stated beforehand

- `exp` and `tanh` come from the platform's mathematics library. The claim is for this machine and toolchain.
- Random tokens test arithmetic, not language. Nothing here measures quality, and nothing about serving speed follows from it.
- The container of B5 holds GPT-2's weights. It stays in scratch, is deleted afterwards, and never enters QLM learning.

## Amendment 1, 04:23, before any gate of stage B has run

**B5 cannot run as written.** `larql vindex3 program run` prints chosen words, not scores, and its vocabulary is words separated by spaces, which GPT-2's tokens are not.
B5 becomes, with nothing else changed:
- the container is written by `write_program_container` and opened by `ProgramContainer::open`, the code the command uses;
- every operand read back from the container has the bytes of its source, and input 1, run from the container's own program and operands, gives the logits of B1 bit for bit;
- `larql vindex3 program verify` and `inspect` accept it in a process that cannot read `gpt2.vindex3` (`sandbox-exec`).

Running the generator through the command line is left out, and is reported as not tested.
