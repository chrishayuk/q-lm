# QLM-VINDEX-003, stage A: result

**Passed, every gate, 2026-12-13 04:22.** LARQL branch `research/vindex-003` (on `research/declared-program` at `0559fabdf`), local, not pushed. Record: `results/stage-a.txt`.

| gate | result |
|---|---|
| A0 | FR, F3 and the exact memory imported again with the new code: containers (and so program and definition ids) identical to 002's, output bytes identical. GPT-2's N1 to N6 give the same counts as in 002. 002's 57 program tests, its session tests and LARQL's lint pass |
| A1 | 12 positions: 4,608 values (logits, after each attention and each block) bit-identical |
| A2 | 1, 2 and 200 positions: 77,952 values bit-identical. No region declares a largest position |
| A3 | all 8 defects noticed. The two I expected might be too small were noticed too: position off by one in 3,183 of 4,608 values (at most 2.2e-7), frequencies in f32 in 906 (at most 2.4e-7) |
| A4 | `pow` refused at admission on integers, on f64 with f32, on an integer with f64; `10^400` refused at run time, and the row appended before it in the same step did not stay |
| A5 | saved at position 100 of 200 and resumed in a new machine: 38,400 values bit-identical |

**Predictions.** Only `map.sin`, `map.cos` and `pow` were added, and nothing else was needed. The prediction held.

**How the arithmetic was matched.** Every step is in `crates/larql-vindex/tests/declared_program/llama_program.rs`.
- The rotation is written as `x C + swap(x) S`, with `S` holding `-s` on the first half. That is the reference's `x0 c - x1 s` and `x0 s + x1 c` exactly, because
  `a - b` equals `a + (-b)` and a sum of two terms does not depend on their order.
- The frequencies are `pow(theta, (-2 i) / 8)` in f64, the angle `position * frequency` in f64, then `sin` and `cos` and a cast to f32, in the reference's order.
- The norm gain is written with the plan's offset, added in f32, as the reference does.

**Two small costs to readability, no new operation.**
1. `range` accepts only a length the program already knows, so the rotary indices (0 to 3) and the swap index are written out as constants. That is 4 more statements per index.
2. The rotation reads as `x C + swap(x) S`, not as the textbook formula. A reader needs the note above.

**Limits, as stated beforehand.** `sin`, `cos`, `pow` and `exp` are this machine's and this toolchain's (macOS, Rust 1.98). Seeded weights, 2 layers, width 64: nothing about trained models.
The builder is 422 lines and its gates 370, beside 412 for GPT-2's builder. The runtime grew by 72 lines and its tests by 36.

**Next:** stage B (trained GPT-2 small), criteria frozen in `stage-b.md` before this result.

# Stage B: result

**Passed, every gate, 2026-12-13 04:34.** Trained GPT-2 small (`gpt2.vindex3`, revision `607a30d7…`), the miniature's program with no change but extents and constants
read from the plan. LARQL branch `research/vindex-003`, commit `caad4d100`. Record: `results/stage-b.txt`. One run, 293 s, peak 2.85 GB of the 4 declared.

| gate | result |
|---|---|
| — | the four segment digests match the container's index, checked first |
| B1 | the 13-token prompt, four of 8 and one of 128: 11,883,197 values (logits, after each attention and layer) bit-identical |
| B2 | 1,024 positions, the whole table: 70,337,536 values bit-identical. Both refuse the 1,025th, and the program's state is unchanged by the refusal |
| B3 | all six defects noticed on the prompt. The smallest: one sum taken in descending order changes 810,694 of 892,957 values, at most 1.2e-3; the norm in f32, 830,238, at most 2.4e-3 |
| B4 | saved at 64 of 128, resumed in a new machine: 4,396,096 values bit-identical |
| B5 (amendment 1) | written as a declared-program container (488 MB, 2.3 s); its 196 operands read back with their source's bytes; the prompt's logits from the container alone bit-identical; `larql vindex3 program verify` and `inspect` accept it in a sandbox that cannot read `gpt2.vindex3`; ordinary `larql vindex3 inspect` refuses it by version. Deleted afterwards |
| B6 | `project`, `softmax`, `gelu`: the same ids as in the miniature. `layer_norm`, `attend`: other ids, as predicted (a width and a scale are written inside them) |

**Predictions.** All held. No operation was added and no program text changed.

**Time, single runs on a shared machine, not a measurement of speed.** 1,025 tokens: reference 90 s, interpreter 127 s. 128 tokens: 10.9 s and 13.5 s.

**Reported but not run:** the production backend's distance from the reference, and how often it changes the greedy choice. The generator through the command line (amendment 1).

**What this adds to 002.** Trained values, real cancellation, 12 heads, 50,257 tokens and the whole 1,024-token context did not separate the program from the reference by
one bit. The miniature's caveat "nothing about trained weights or long contexts" no longer applies to GPT-2. It still applies to every other family. Stage C (SmolLM2-135M)
is next, with its own criteria, frozen before it runs.

# Stage C: result

**Passed, every gate, 2026-12-13 04:43.** Trained SmolLM2-135M (snapshot `93efa2f0…`), stage A's program with no change but extents and constants read from the plan:
30 layers, width 576, 9 query heads over 3 key and value heads, rotary base 100,000, output head shared with the embedding. One run, 171 s, peak 0.96 GB of the 4
declared. Record: `results/stage-c.txt`.

| gate | result |
|---|---|
| C1 | four prompts of 8 and one of 128: 13,393,920 values bit-identical |
| C2 | 512 positions: 42,860,544 values bit-identical |
| C3 | all 8 defects noticed. The two expected to be small: position off by one changes 570,943 of 669,696 values (at most 6.7e-4); frequencies in f32, 530,608 (at most 1.1e-3) |
| C4 | saved at 64 of 128, resumed: 5,357,568 values bit-identical |
| C5 | `matvec`, `rotate`, `softmax`, `silu_gate`: stage A's ids. `rms_norm`, `attend`: other ids, as predicted |

**Predictions.** All held. No operation added, no program text changed.

**Not tested, as stated beforehand:** writing the program as a container (the form has no BF16 type; the operands are BF16 widened to f32 by LARQL's store, exactly).

## The three stages together

One vocabulary, with `sin`, `cos` and `pow` added once, now runs GPT-2 (learned positions, LayerNorm, GELU) and a Llama layout (rotary positions, grouped attention,
RMS norms, gated SiLU), seeded and trained, bit for bit against LARQL's reference: 1,024 positions of GPT-2 small and 512 of SmolLM2-135M. Four definitions
(`matvec`/`project`, `softmax`, `rotate`, the activations) keep one id across sizes, so a kernel written for one serves every model that uses it.

What this does not show: other families (experts, sliding windows, softcapping, QK norms, state-space layers), quantised storage, speed (the interpreter takes about
1.3 times the reference's time), other machines (the trigonometry is the platform's).
