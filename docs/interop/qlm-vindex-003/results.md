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
