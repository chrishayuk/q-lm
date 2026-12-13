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

# Stage D: result

**Passed, every gate, 2026-12-13 04:47.** `arithmetic.abs_diff`, unrolled from its stored nodes (program id `ea4bea6d…`), against native qlm `9b21fdd` on the frozen
grid of 1,937 pairs. Record: `results/stage-d.txt`; native's results: `interop/abs_diff/native.json`, made by `native.py` before the program existed.

| gate | result |
|---|---|
| D1 | 1,866 pairs where every value native computes fits in i64: all 1,866 exactly native's result |
| D2 | 71 pairs where one does not: all refused, the state unchanged. 54 of them native refuses too (its result passes 64 bits); in 17, native answers and the form cannot, because native's intermediate `r2 = r0 + r1` passes i64 while its result does not |
| D3 | the reading of the nodes agrees with native wherever native answers; the third pass is never reached |
| D4 | all three controls fail. Guard dropped: 913 wrong. Comparison as "below or equal": 57 wrong (the equal pairs loop again and are refused). `max - min`: every value right, but it answers the 17 pairs above, so it fails D2 |

**The `max - min` control is the point of the stage.** On every value both give, it equals the acquired program. Only what is refused tells them apart. A check
of values alone would have called it the same program.

**Two test defects before the first valid run** (`results/failures.md`): the entry was named `step`, then the form required a `step` entry beside `begin`. Each time
every pair was refused at admission and no arithmetic ran. Those runs are not results.

**What it shows, and what not.** A bounded acquired program can be carried exactly, refusals included, in the form as it is. The cost: every node is computed whatever
the path (guards make that safe), the step count is not the native one (native: 1 or 3 steps; here, all of it every time), and "refuse unless" is written as an index
out of range. A program whose step count depends on a value (`multiply`) still cannot be expressed.

# Stage E: result

**Passed, every gate, 2026-12-13 04:53.** DEL1N cut at its exact stage: 001's base program and 002's exact memory, merged by `tools/compose_exact.py` with the
checkpoint's own settings (k_base 0.7, w 0.3, floor 1e-30, prefix [END]), against native `ComposedSession` at `e955b97` with only that stage configured.
Record: `results/stage-e.txt`.

| gate | result |
|---|---|
| E1 | 401 positions, 3,418,926 log-probabilities: every choice identical, largest difference 4.3e-14 (bound 1e-12) |
| E2 | imported twice: the same container and the same output bytes |
| E3 | all three controls fail: weights exchanged (up to 12.6), the prefix dropped (2.8), k_base = 1 (13.3) |

Reported: native's array and graph read paths give the same bits. The merged program runs in 30.7 s interpreted on one thread.

**No new operation, no new definition form.** The mix is 15 statements in the engine's order, including `z - (top + ln(sum))` rather than the program library's `log_softmax`
(`d - ln(sum)`), which rounds differently.

**Defects on the way, fixed before any result was counted** (`../qlm-vindex-002/results/failures.md`): the comparison tool requires the same stages on both sides, and
the native trace records only the composed scores, so the program's trace was cut to those (`tools/only.py`); the prefix control left its operand unread and was
refused at admission.

**This is not DEL1N.** It is DEL1N cut at 3a. The mask (3b), slots (3c), spelling (3d) and the numeric read are not represented. 3c and 3d are the real tests of the form
for QLM (`next.md`).

# Stage F: result

**Passed, every gate, 2026-12-13 04:57.** DEL1N cut at its mask evidence (3b): stage E's program plus the checkpoint's mask term (its array `mixture_mask_0`
as an i64 operand, its two weights, active once the end token has been pushed), against native `ComposedSession` with `[exact_log_linear, mask_evidence]`.
Record: `results/stage-f.txt`.

| gate | result |
|---|---|
| F1 | 401 positions, 3,418,926 log-probabilities: every choice identical, largest difference 4.3e-14 |
| F2 | imported twice: the same container and the same output bytes |
| F3 | all three controls fail: weights exchanged (up to 1.95), active from the start (1.77), "pushed" ignored (1.89) |

The term matters on these inputs: it changes 2,421,384 of the 3,418,926 native values, by up to 1.77. Native's read paths agree to the bit.
**No new operation.** "Pushed" is a region updated with `group` and `max`. The branch on activity is `a * x + (1 - a) * y`, which is exact for `a` in {0, 1}.
It is still not DEL1N: slots (3c), spelling (3d) and the numeric read are not represented.

# Stage 3c (slots): not attempted tonight

Stopped at 04:59 by the timebox: there was not enough time left to do it carefully, so nothing was frozen. What it needs, read from `e955b97` (`slots/`, `compose/rules.rs`), is below. It is an assessment, not a result.

- **Store.** A key-to-slot map holding (value, time). A write overwrites, so for a fixed vocabulary V and C slot classes it fits in two fixed regions, `[V, C]` values and times.
  A commit writes every value of a span into the subject's slots, plus a reverse link for each addressable value. Two values of one class in a span: the later one wins.
  **Open question:** can a later-write-wins write into one row be built from existing operations (`group` with `max` over positions, then `take`), or does it need a new
  indexed-write operation? This decides whether 3c needs a new primitive.
- **Read.** recency^age (`pow`, added in stage A); a successive read, one more step (an unrolled second pass, like `abs_diff`); weights combined by maximum; focus excluded, and consumed values excluded.
- **Rules.** The subject and focus come from the composition's rules over the label, question, pronoun and topic tokens (checkpoint `composition.slot_rules`). They are data plus case analysis, and the `bucket`/`take` patterns of stage D express such case analysis.
- **Learned read.** Count tables give λ(k), P(class | k, c) and the post-read continuation. The mix is linear (floored at 1e-300 in the log domain), not log-linear.

Estimate: the largest stage so far, possibly one new operation; to be frozen in daylight. 3d (spelling) is unread.

# E and F on DEL3-A4: result (2026-12-13 08:00)

Checkpoint `f5887d41`. Record: `results/stage-ef-a4.txt`. The artifacts stayed in the scratchpad and were deleted.

| gate | result |
|---|---|
| A4-E1 | **pass**: 401 positions, 3,418,926 values, every choice identical, largest difference 2.1e-14 |
| A4-F1 | **pass**: the same, 2.1e-14 |
| A4-id | **not met as worded.** The model ids differ (`a4a903cd…` against stage E's `2aafe8cc…`). The programs are *not* identical in structure: the `mix` definition differs in its two constants (k_base 0.65 / w 0.35 against 0.7 / 0.3). Every other definition is identical. |

**Why A4-id was not met.** The prediction behind it was wrong: `compose_exact.py` writes the mixture weights as constants in a definition, not as operands. A retrained weight therefore changes a definition id, not only a payload. Either reading may be right:
- weights as constants: the mix with its weights is a different function;
- weights as operands: the same function with other data.

That is a design question for the owner. It is recorded here, not changed after the fact. The mask weights are already constants too.

# Stage G (slots, 3c): result

**G1 and G2 passed. G3 was not met: control (d) did not fail.** 2026-12-13, 09:20. Record: `results/stage-g.txt`.
DEL1N cut at its slots. Stage F's program plus the slot memory, its rules and its learned read, against native `ComposedSession` with `[exact_log_linear, mask_evidence, slots]` at e955b97.

| gate | result |
|---|---|
| G0 | larql-program's tests pass on 19cd553ed, with `write_at`'s 6 among them |
| G1 | **pass**: 401 positions, 3,418,926 log-probabilities, every choice identical, largest difference 4.3e-14. The slot stage moves 682,080 native values, by up to 14.0 |
| G2 | **pass**: imported twice, the same container and the same output bytes |
| G3 | (a) `refuse`: the step is refused ("row 425148 of region g_val named twice") — fails as required. (b) no reverse links: up to 6.74 — fails. (c) no second hop: up to 6.76 — fails. **(d) condition ignored: 4.3e-14, so it does NOT fail.** |

**Why (d) did not fail.** The 401 positions hold no "?" and no ":". The condition path and the label rules never ran, so a program without them cannot be told apart on these inputs. G3 stays not met. Stage G-b was frozen afterwards with probe inputs that run them.

Time: 130 s interpreted on 2 threads; peak 0.84 GB.
**Qualification covers the final distribution only.** The slot memory's contents are not compared, because native records only the composed scores.

**Admission defects on the way, fixed before any gate ran** (`../qlm-vindex-002/results/failures.md`):
- `concat` refuses a runtime-length vector, so the sentinel past the span was replaced by a clipped lookahead, and "element or default" by a scratch region written with `write_at`;
- a definition called twice in one entry needs a label;
- a definition that is never called is refused, so the no-hop control replaces `g_weights` instead of adding a second one.

# Stage G-b: result

**Gb1 passed. Gb3 was not met: control (a) did not fail.** 09:31. Record: `results/stage-g-b.txt`.
These are 8 authored probe streams, 191 positions, with 5 ":", 9 "?" and 8 pronouns. The program is unchanged.

| gate | result |
|---|---|
| Gb1 | **pass**: 191 positions, 1,628,466 values, every choice identical, largest difference 3.6e-14 |
| Gb3 | (b) no reverse links: 9.18 — fails as required. (c) no second hop: 9.18 — fails. **(d) condition ignored: 0.72 — fails as required; the condition path now runs and matches native.** **(a) `refuse`: 3.6e-14, so it does NOT fail.** No probe span writes two values of one class, so `last` and `refuse` agree. |
| Gb-x | native's slot stage moves the probes by up to 24.1 (571,242 values) |

**G and G-b together.** Every mechanism the controls test is shown by a failing control on at least one of the two input sets:
- same-class overwrite (G (a));
- reverse links (G (b), G-b (b));
- second hop (G (c), G-b (c));
- the condition (G-b (d)).

Neither set does it alone, and neither gate is called passed. **No new operation beyond `write_at`.**
Not covered: spelling (3d), the numeric read, and slot memory contents.

# DEL3-A4 at 3c: result (09:35)
**A4-G1 passed on both input sets.** On `exact_inputs` (401 positions) and `slot_inputs` (191), every choice is identical and the largest difference is 2.1e-14. Artifacts were deleted.
DEL3-A4 is therefore portable to its slot stage, as DEL1N is. The A4-id note from 3a/3b still applies.

## Stage H: fitted parameters as operands (13 Dec, 12:20-12:36; harness at 19cd553ed by amendment 1)

| gate | result |
|---|---|
| H1 | **pass.** DEL1N within 4.26e-14 at 3a, 3b and 3c on exact_inputs, and 3.55e-14 at 3c on slot_inputs. DEL3-A4 within 2.13e-14 everywhere. 0 choices differ |
| H2 | **not met as worded.** The `program` sections are not equal as JSON: in DEL1N's entries, state statements omit an empty `"let"`, and in DEL3-A4's they write `"let": []`. DEL1N's base artifact was exported by last night's `export.py`, A4's by today's. The two parse to the same statement (`let` defaults to empty and is not serialised when empty), so the canonical program and its id are the same. Outside the gate: dropping empty `let`, the programs are equal at all three cuts, and the `definitions` are equal as JSON. Operand payloads and system graphs differ. The fitted scalars that differ (mix.k, mix.w; at 3b and 3c also m.g_seen, m.g_unseen) are all among the differing operands. The slot settings are equal in the two checkpoints |
| H3 | **pass.** product (3a) 13.3, g_exchanged (3b) 1.95, no_hop (3c) 6.76: each fails H1, so the operands are read |

**What it shows:** with parameters as operands, a refit (DEL1N → DEL3-A4) changes data only. Every definition id is unchanged. The A4-id finding of this morning is resolved for the definitions.
**What it does not show:** slot failure semantics and native state; slots stay partial.
**Record:** `results/stage-h.txt`. **Lesson:** compare programs in their parsed, canonical form, not as source JSON. Future identity gates will be worded that way, from the next frozen stage on.

## Stage A5: DEL3-A5 through 3a-3c (13 Dec, 12:37-12:50; harness at 19cd553ed by amendment 1)

| gate | result |
|---|---|
| A5-1 | **pass.** Same choice as native at every position, worst difference 2.84e-14, at 3a, 3b and 3c on exact_inputs and at 3c on slot_inputs |
| A5-2 | **pass.** A5's `program` equals DEL3-A4's as JSON at every cut (both exported by today's export.py): no new code |
| A5-3 | **pass.** The 13 operands that differ are all exact-memory data: x.count_1-5, x.ctx_2-5, x.next_2-5 (the counts rebuilt with 527 more answer pairs) |

DEL3-A5, the latest frozen delivery model, ports through 3a-3c with no new code. 3c stays partial (failure semantics and native state unqualified). Record: `results/stage-a5.txt`.
