# QLM-VINDEX-001: consolidated report

**Window:** 2026-12-12, 09:56 to 15:56. Experiments ended at 12:52, because the next
test that could change the recommendation (running a non-QLM model) was outside this window's permission. **For:** the owner's architectural review.
**Revisions:** qlm `e955b97`, larql `c964e417b` (source) and 0.5.0 (released reader). Neither engine, nor the VINDEX3 format, was changed.

## Answer

- **QLM can be represented without loss in a small, architecture-neutral declared program.** Four QLM models, up to
  the base of the delivery candidate, run from isolated artifacts with their checkpoints unreadable, and match native QLM at every
  compared stage. So does that candidate's order-5 exact memory, on its own. **The composed delivery system was not represented.**
- **VINDEX3 still cannot hold or run them today.** The artifacts are an experimental format. LARQL has not opened one.
- **It can be added without breaking VINDEX3:** as a second form beside the layer plan, under a new index version written only when
  the new form is used. This is a design supported by probes of the released reader, not a demonstrated migration.
- **Recommendation: approve a LARQL branch, not a change to the specification.** Widen the specification only if that branch opens
  FR *and* one non-QLM architecture executes through the same form with parity. Nothing here shows that second part.

## 1. Experiments and qualification

| experiment | result | limit |
|---|---|---|
| E1 portable FR | **pass**, all gates | 40 constructed sequences, 968 positions, one machine |
| E2 native kernels, by definition id | **pass** for FR and F3: bit-identical, 1 and 2 threads | **not** bit-identical for the delivery base, whose story corrections have no kernel and are interpreted |
| E3 F3 | **pass**, all gates; no model-specific operation | constructed ties included |
| E3 stretch: the delivery base `g3H2xLR` | **pass**, G1 G2 G3 G6 G7 | 16 constructed stories, 533 positions. No intervention gate: native refuses them on multi-read models |
| delivery candidate's **base** (`del1-nr7-em`: recent-sentence read, interaction block, refitted readout) | **pass**, G1 G2 G3 G6 G7; **no new operation**, as predicted | same stories; story-read weights compared only through the state |
| its exact memory alone (order-5 Kneser-Ney, 5.6 million rows) | **pass**, G1 G2 G3 G7; no new operation; interpreter bit-identical | 401 positions; 0.6 s each as a plain scan |
| E4 GPT-2, Mamba2 | pass static admission | **never executed.** No evidence about their numbers |
| continuation identity | **pass**: 1,038 resumed positions, every output bit-identical | not in the original protocol |
| dependency sets from the program | **pass**: 529 pairs derived as out of reach, none moved | not in the original protocol |
| released-reader compatibility | done: 1 fixture, 3 commands | one tiny Llama fixture |

The protocol was frozen before implementation. Each later target has an amendment with a prediction, committed before its code. All three
predictions held. No criterion changed.

## 2. Numerical parity and controls

Largest absolute difference from native, over every position. The gate is 1e-12.

| | FR | F3 | delivery base | candidate base |
|---|---|---|---|---|
| discrete choices that differ | 0 | 0 | 0 | 0 |
| logits, Rust interpreter | 7.1e-15 | 1.4e-14 | 1.8e-14 | 2.4e-14 |
| log-probabilities (full vocabulary), Rust interpreter | 1.8e-14 | 2.8e-14 | 7.8e-14 | 5.9e-14 |
| log-probabilities, separate numpy interpreter | 3.3e-13 | 6.6e-13 | 3.3e-13 | 1.2e-13 |
| logits, numpy interpreter | 1.8e-14 | 6.8e-13 | 1.6e-14 | 3.4e-14 |
| native kernels | bit-identical | bit-identical | 7.8e-14 (partial) | 4.6e-14 (partial) |
| interventions | 420, worst 2.5e-14 | 390, worst 2.8e-13 | not applicable | not applicable |
| corruptions refused, each for its own reason | 48 of 48 | 41 of 41 | 63 of 63 | 75 of 75 |

"Delivery base" is `g3H2xLR`, which the delivery session named first. "Candidate base" is the one its current candidate uses. For the
exact memory alone: distribution bit-identical in the Rust interpreter, 3.1e-15 in numpy, and the same rows found at every context length.

**Controls.** All 21 fail, as they must: the current word as a candidate, ties reversed, f32 operands, another weighting and state not
reset (FR and F3); opening term everywhere, sentence not cleared, heads exchanged and no class redistribution (delivery base);
a two-sentence window, maps reversed, no interaction, the original readout (candidate base); keys packed backwards, unknown contexts as zero mass, another discount (exact memory).
**For FR and F3, the f32 control changes no selection and no top-1 on any input.** A check of choices alone would have passed it.

## 3. Reproduce

Branch `research/qlm-vindex-001`, worktree `q-lm-vindex`, local only.

| | |
|---|---|
| build | `cargo build --release` in `interop/portable` (no qlm dependency) and `interop/native` (qlm pinned at `e955b97`) |
| FR, F3 | `interop/tools/qualify.sh CHECKPOINT NAME WORK DENY_DIR` |
| delivery base; candidate base | `interop/tools/qualify_story.sh CHECKPOINT WORK DENY_DIR`; the same with a fourth argument `candidate` |
| exact memory | `interop/tools/qualify_exact.sh CHECKPOINT WORK DENY_DIR` |
| dependencies; continuation | `interop/tools/deps.py ARTIFACT INPUTS WORK`; `qlm-portable-experiment resume ARTIFACT INPUTS FOREIGN` |
| descriptions | `interop/tools/describe.py OUT`, then `seal` and `check` |
| outputs | [`results/`](results/), [`compat_probe.json`](compat_probe.json) |

| model | checkpoint | artifact id |
|---|---|---|
| FR | `5082d7da2196…` | `811fe439579b…` |
| F3 | `3d59eadd42c4…` | `e4868dbee1fe…` |
| delivery base | `60cba131d359…` | `bae42be3d769…` |
| candidate base | `cb96be91147a…` | `2039981dfbfe…` |
| its exact memory | `cb96be91147a…` | `71eb66a4242f…` |

Artifacts are 20 to 148 MB, are rebuilt by the scripts, and are not committed.

## 4. Compatibility matrix, updated

The full matrix is in the [audit](README.md#3-compatibility-matrix). What the experiments changed:

| mechanism | was | now |
|---|---|---|
| f64 operands, banded bilinear address, candidate set, selection and weighting, weighted read, HMM role, projection, concatenated state, biased readout | read from source | **executed** (experimental form) |
| nearest-key memory; second head; contextual values; story memory; opening term | read from source | **executed** |
| interventions, dependency invalidation, continuation | argued | **executed**, for what section 1 states |
| recent-sentence read, interaction block, refitted readout | read from source | **executed** |
| exact (Kneser-Ney) memory | read from source | **executed**, alone. Its mixture with the base model was not |
| slots, spans, spelling, numeric read | read from source | not attempted. Slots change during a document, and spelling works on characters |
| acquired programs, effects, cycle, typed graph | needs a format change | same; design in [contracts](contracts.md) |
| Python `read_policy` scorer | cannot travel | same: it must become data or native code first |
| all of these inside VINDEX3 | no | **still no** |

## 5. Smallest common vocabulary · 6. Examples and counterexamples

Details: [generality.md](generality.md).

- About 20 plain operations, named definitions, declared state regions, and entries. No QLM operator, residual carrier or layer.
- Eleven operations appear in all five of the programs tabulated there. **No definition is shared** between QLM and the other two architectures.
- **Growth slowed.** FR and F3, designed for together, needed the first set. The delivery base added three, as predicted. The
  candidate base and the exact memory added **none**, as predicted. Review added one more: a declared limit on state. Ids never moved.
- **Meaning and speed separate.** "Every row whose key equals this one" is a scan when interpreted. With a binary
  search attached to the same definition id, every bit is the same and the run takes 9 s instead of 240 s. The kernel is valid only for
  sorted keys, so it checks that first and refuses otherwise.
- **Not covered:** loops and data-dependent termination (acquired programs), the bounded cycle, typed graph state, declared
  randomness, and inputs other than a token id. The delivery session's generation configuration already needs that last one.

## 7. Numerical and execution identity

Details: [contracts.md](contracts.md). The main points:

- Storage, decode, compute, accumulation, order, state, output, authority and tolerance are **nine separate declarations**.
- Choices must be equal. Values have a tolerance. Bit-identity belongs to one executor build on one machine.
- Operand, definition, program, artifact and continuation ids are shown. Execution, derived-model and evidence ids are design.
- **Found in QLM:** a model changed in memory keeps its original checkpoint id, so two different models can report one id. The
  engine session confirmed it by running two, and is adding it to its own list.

## 8. Fit with pre-training and mid-training

- **Pre-training:** the bilinear transformation `C[(A·u) ⊙ (B·r)]` fits on paper. `F(u, reads)·A` fits if its features are products or
  concatenations of named quantities. Neither was imported.
- **Mid-training:** acquired programs stay in `qlm-program`'s own form, as verified payloads, run only by `qlm-program`. No competing
  executor was built. **No capability-bearing checkpoint was tested**, so this is design.
- **Delivery** does not depend on any of this.

## 9. What the other sessions contributed

| session | effect |
|---|---|
| LARQL | new index version only when needed; refuse other pairings; the **server and CLI do not go through `LogitsSession`**, which my proposal had missed; conditions for a graph hash; a check of the Mamba2 description against its source |
| Rust engine | corrected two audit errors (derived-model id; which tolerance is relative); addition order is not contractual; what a capability's id leaves out |
| Delivery | chose the stretch checkpoint; named what `dv3c` adds and the token-origin input |
| Pre-training | supplied the two provisional shapes |
| Mid-training | no session was running: **not consulted** |

These are readings by other agents, not owner decisions.

## 10. Ladder

| level | state |
|---|---|
| V0 audit, V1 matrix | done |
| V2 lossless native representation | **shown in an experimental form**, not in VINDEX3 |
| V3 admission and inspection by LARQL | not started: needs decision 1 |
| V4 parity through LARQL | not started. The reference values and gates are ready |
| V5 stateful generation | sentence and story state shown outside LARQL; no generation run |
| V6 interventions | shown outside LARQL, for single-read models |
| V7 capabilities, V8 cycles | design only |
| V9 exact optimisation | dependency sets shown; no speed measured or claimed |

## 11. Proposed integration

Details: [proposal.md](proposal.md).

- Two sibling forms, one per component: today's layer plan, untouched, and a declared program.
- They meet at LARQL's existing `LogitsSession`. QLM kernels, if used, attach from an adapter crate, so neither engine depends on the other.
- **A new meaning must never be an optional field.** The released reader ignored unknown fields in all six places I tried, and
  `inspect`, `verify` and `exec` still succeeded. It refuses a new index version clearly.

## 12. Cost

**Estimates, not measurements.** Non-test lines, with tests likely to add as much again. Basis: the experiment (about 840 very dense lines
for the form, its admission and interpreter) and counts of files that name layer-plan types.

| part | lines |
|---|---|
| form, admission, reference interpreter | 1,500 to 2,200 |
| index 5 and the new graph form: read, write, refuse | 500 to 900 |
| f64 operand reader; runtime as a session | 500 to 1,000 |
| server and CLI variants | 500 to 1,000 |
| `inspect`, `plan`, `verify` | 300 to 600 |
| LQL: USE, STATS, INFER; refuse the rest | 300 to 700 |
| **first version** | **3,600 to 6,400** |
| later: capture and intervention by value path | 600 to 1,200 |
| later: DIFF by definition; COMPILE and patches | 700 to 1,400 |

The audit's estimate of 2,500 to 4,000 covered the form, f64 and executor only. Refusing by statement is what keeps the first version small.

## 13. Risks, open questions, decisions

**Risks**
- The vocabulary grew by four small steps. Without a rule it becomes the general graph language the specification rejects.
- Demand is narrow. **Only QLM needs this today.** No model LARQL already runs does.
- QLM is moving towards typed graphs and capabilities, the parts this form does not cover.
- Two forms mean two things to maintain. If QLM is the only user, running native QLM behind LARQL's session is cheaper and more honest.

**Open**
- Does any non-QLM architecture *execute* correctly in this form? Do bits match on another CPU?
- Speed. Rough only, on a busy machine and with every stage recorded: about 11 ms a position for the delivery base, 0.6 s for the
  exact memory. The interpreter is a reference, not a runtime.

**Decisions for the owner**
1. May a LARQL branch add the program form under index 5, with no merge and no specification change? *I recommend yes.*
2. What must be true before the specification widens? *I recommend: FR through LARQL, plus one non-QLM model executed with parity.*
3. Should the graph hash be required only under index 5, keeping ordinary containers byte-identical? *I recommend yes.*
4. Is the rule for new operations "two architectures, or a written exception"? *I recommend yes; `group`, `clear` and `min` would need the exception now.*

## 14. Next steps

1. Review this report, and settle decisions 1 to 4.
2. If approved: a LARQL branch that opens, inspects and verifies FR (V3), then runs it to the same gates (V4).
3. Run Mamba2 or GPT-2 on a tiny fixture in the same form against LARQL's executor. **This is the test that could end the proposal**, so do it
   early. It needs f32 in the interpreter and permission to run a non-QLM model.
4. Independently of that: hash the graph; give QLM's in-memory models their own id.

If decision 1 is no, the fallback is native QLM behind `LogitsSession`. It would give generation through LARQL, and it would say nothing
about VINDEX3.

No transformer weight, activation or extracted knowledge was used.
