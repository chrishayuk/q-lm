# QLM-VINDEX-001: can VINDEX3 represent and execute QLM natively?

**Date:** 2026-12-12. **Status:** the V0 and V1 audit, as written before the experiments. **Results and current
recommendations are in [`report.md`](report.md).** Corrections since are marked [corrected].
**Read at:** qlm `e955b97`, larql `origin/main` `c964e417b`, q-lm `a69bbce`. No engine or format was changed.
**Checked by:** the Rust engine session, three questions answered (12 Dec); its review of the QLM side of §3, §6 and §8
is applied below; it did not check the rows on exact memory, slots, spelling, capability addressing and the cycle. The LARQL session checked the five main VINDEX3 claims against `c964e417b`: all hold, with the wording
corrections now applied.
**Target:** FR, `ctx100k-ro30000-H1@3+K4@3-coopFR`, checkpoint id `5082d7da…`.

## 1. Answer

- **Today: no.** VINDEX3 cannot admit or execute FR. It refuses by name, correctly, and does not approximate.
- **The container layer fits.** Hashed segments, logical objects, operand closure, declared state and fail-closed
  admission are architecture-neutral ideas, and QLM needs all of them.
- **The program layer does not fit.** An executable VINDEX3 component is a fixed struct: embedding, then layers of
  {mixer, optional FFN} over an added residual, then norm and head. FR has no residual stream. Its state is a
  concatenation of four named parts.
- **FR itself is not the obstacle.** Written as data (10 typed operations and one recurrent state) and interpreted
  without the engine, it matches native QLM at every stage to about 1e-14.
- **This is a scope decision, not only an engineering one.** The VINDEX3 specification says it is *not* "a general
  neural-graph container", that it supports "decoder systems", and that its architecture is closed (§2, §21).
  "VINDEX3 is architecture-independent" is therefore not a claim the format makes today. Representing QLM natively
  means deciding to widen it.

## 2. Evidence from execution

### Probe A: is FR's computation expressible as a small declared program?

`probes/fr_program.json` is the program; `probes/probe_a.py` interprets it with numpy and compares with native qlm.
12 sequences (4 authored sentences, 8 random token sequences), 261 positions. Values are maximum absolute differences.

| run | scores | weights | state x | logits | full-vocabulary log-prob | route order | top-1 |
|---|---|---|---|---|---|---|---|
| f64 | 3.6e-15 | 6.1e-16 | 1.8e-15 | 1.2e-14 | **1.6e-14** | identical | identical |
| f32 | 1.1e-6 | 2.2e-7 | 3.2e-7 | 8.2e-6 | **1.2e-5** | identical | identical |
| control: current word also a candidate | – | – | 1.8 | 7.3 | 9.6 | 249 of 261 differ | 36 differ |

Interventions: 147 changes of a slot's weight, a slot's node or a whole route, re-executed from the program, agree
with native counterfactual replay to 2.7e-13 (median effect 0.40 nats, maximum 5.75).

What this shows: the operation list is sufficient for FR's predictions and for these interventions. What it does not:
anything about LARQL executing it, speed, or other QLM models. It is one checkpoint on one machine.

f32 keeps every top-1 and still moves the distribution about 7e8 times further than f64. This is the case the brief
warned about: matching top-1 hides a change of numerical contract.

### Probe B: what does VINDEX3 say when offered FR?

`probes/probe_b.py` exports honest inputs; the released `larql` 0.5.0 (planner semantics 25) judges them. The source
reading above is of a later commit.

| input | plan / encode | execute |
|---|---|---|
| FR, declared as `model_type: qlm` | refused, 37 blocking findings | – |
| one-layer Llama fixture, F32 | encodes | runs |
| the same fixture, F64 | encodes; `verify` passes, payloads byte-equal | **refused**: "stored as `F64`: unregistered representation" |

FR's 37 findings are: the unknown family, the undeclared layer census, 18 configuration keys nothing reads, and all 17
arrays ("no placement rule owns this group"). On the census the planner says that defaulting to softmax would be
"a fabrication, not a resolution". That is the behaviour this workstream needs.

So architecture and precision are two independent blockers. F64 is already *representable* losslessly; it is not
*executable*.

## 3. Compatibility matrix

Classes, from the brief: **1** direct today, **2** adapter, **3** new operator, **4** extended state semantics,
**5** format change, **6** incompatible. "Needs" lists what is missing beyond the program frame (gap G1), which every
executable row also needs.

| QLM mechanism | class | needs | evidence |
|---|---|---|---|
| Checkpoint id, per-array hashes | 2 | carry the QLM id and npy hashes as provenance; segments hash payloads, not npy files | `qlm-format/src/checkpoint.rs`; spec §5.3 |
| f64 operands: storage | 1 | – | probe B |
| f64 operands: execution | 3 | an f64 path; see G2 | `FloatDtype` (BF16, F16, F32), `widen`, `PlanBackend` |
| Integer arrays (exact memory, masks) | 5 | typed non-float operands with declared meaning | `SECTIONS.md`; U8 is used only as a quantised carrier |
| Vocabulary, tokenisation | 2 | word-level vocabulary, END (output only) and START (input only) declared | `model/mod.rs` |
| Embedding lookup | 1 in kind | f64 | `EmbeddingOp` |
| Bilinear score with distance bands and query-by-band term | 3 | none of the 6 mixers has it; position policies have no band bias | `address.rs:128` |
| Candidate set that excludes the current word | 3 | spans are Full, Sliding or Windowed; none says "strictly before current" | `address.rs:98`; `graph/policy.rs:217` |
| Selection and weighting (all / positive / top-k; softmax / damped / unit / uniform) | 3 | declared rule and tie order (score descending, then index); an optional candidate window; damped and unit weighting need a positive selection | `attention.rs:103`, `address.rs:196` |
| Weighted read; one route reused over a second table | 3 | a route as a named value that several reads consume | `role.rs` (attended role) |
| HMM occurrence role | 3 + 4 | a normalised multiplicative update; state that starts at `pi`, held in f64, reset per sentence | `hmm.rs:64`; `StateInitialization` has only `Zeros`, the state dtype only `Float32` |
| Project, centre, scale | 3 | small affine operation | `role.rs` |
| State as a concatenation | 5 | the plan's carrier is an added residual (or hyper-connection / attention-residual forms) | `execute.rs:195`; `opplan/layer.rs:179` |
| Linear readout with bias row | 3 | `OutputOp` has no bias | `opplan/layer.rs` |
| Key-value memory (F2/F3 models) | 3 | nearest-key selection, weights exp(-(d - d0) / tau) normalised (**not** attention's damped rule) [corrected], distance computed as its version says | `memory.rs` |
| Further heads, contextual values, story read, interaction block | 3 | reads over recorded states of earlier positions; a story-level scope | `heads.rs`, `story/`, `interact.rs` |
| Exact (Kneser-Ney) memory, mixtures, slots, spans, spelling | 3 + 4 + 5 | sparse keyed tables; per-document mutable memory | `SECTIONS.md` |
| Token graph | 2 for FR-type models | the array and graph paths are bit-identical, so the graph need not be stored; it is session state | `state.md` |
| Typed working graph, versioned effects, regions | 4 + 5 | typed nodes, edges, transactions; the state species are KV rows, latent rows and fixed buffers | `effects.md`; `exec/continuation.rs` |
| Acquired programs | 5 | a program object kind and an exact executor. As stored bytes they are portable already: canonical JSON, content ids | `qlm_program::capability::json` |
| Capability addressing | 3 + 5 | as above, plus counted tables | `capability_address/` |
| Bounded cycle | 5 | dynamic, budgeted control flow; spec §17 rules out a graph interpreter | `cycle.md` |
| `read_policy` scorer | **6 as stored** | the policy's name, description and parameters are stored and can travel; the computation that uses them is a Python callback and cannot. Needs a native or data-form policy: wanted by the engine owner, not scheduled | `PyReadPolicy`, the only non-test `ReadPolicy`; confirmed by the engine and delivery sessions |
| Replay with dependency invalidation | 2 | QLM has five ordered stages; a declared program gives the dependencies directly | `provenance.rs:42`; probe A |
| Tracing and interventions through LARQL | 3 | sites are attention and FFN carrier writes and heads; need sites named by program value | `exec/observe.rs:210`, `exec/intervene.rs` |
| LQL on a QLM container | 2, after the above | LQL binds `Vindex3Runtime`, which requires a closed `ComponentOpPlan` | `executor/vindex3.rs:79` |

No mechanism was found to be incompatible in principle. The single class 6 is an artefact of how one section is stored.
Rows beyond FR are read from source and documents, not tested.

## 4. The gaps that matter

- **G1. Program frame.** `ComponentOpPlan` is embedding → `Vec<LayerPlan>` → norm → output, and every `LayerPlan` must
  have a mixer (`pub attention: LayerAttention`, six variants). Spec §17.4 describes the right generalisation: "a
  component carries an ordered program of typed operations". It is recorded as landed, and for mixer-only decoders it
  has. The persisted frame is still a layer stack.
  Norms and FFN are optional, so a mixer-only layer is legal, but there is no form without an additive residual carrier.
  The nearest precedents are hyper-connections and attention residuals, which already change the carrier.
- **G2. f32 surface.** Codecs decode into `&mut [f32]` and `PlanBackend` takes and returns `f32`. Nothing narrows today: F64
  is refused by name. Design constraint: **any f64 path must bypass or refuse at the f32 surface**, because an F64 codec
  written to the current contract could only return narrowed values.
- **G3. State declaration.** A declared initial state can only be zeros (a session can resume from saved non-zero state,
  which is a different thing). Initial value from an operand, f64, and a reset scope ("sentence") are missing.
- **G4. Closed vocabularies.** `ObjectKind`, `ComponentRole`, `OperandRole` and `LayerAttention` are closed enums.
  Plugins add codecs, encoders, lowerings and continuations, but **not operations**. QLM cannot arrive as a plugin. See larql
  `docs/lowering-plane-inventory.md`, `docs/represent-codec-contract.md` and `docs/continuation-plane-inventory.md`.
- **G5. Dead operands.** FR carries `a_map`, a fitting artefact inference never reads. Operand closure would reject it,
  and should. The encoder must list it as carried but not executed, not drop it silently.

**The tempting shortcut to refuse.** FR's parts could be packed into a wider residual with masked projections, and the
bands into score biases. The HMM has no such form. The result would be a fictional transformer layer, and closure would
then certify the fiction.

## 5. Integration options

| | A. native runtime inside LARQL | B. native VINDEX3 | C. shared primitives | D. VINDEX3 owns the program, QLM kernels execute it |
|---|---|---|---|---|
| Fidelity | exact | about 1e-14 with independent kernels | depends on migration | bit-identical is the target, same kernels |
| Shows VINDEX3 is general | **no** | yes | no | yes, if the program drives execution |
| Duplication | none | a second set of operators | least in the end | little |
| Dependencies | LARQL → QLM | none | both → a new crate | an adapter crate → both; neither engine sees the other |
| Cost | small | medium to large | large | medium |
| Main risk | proves nothing about the format | two implementations drift | couples two fast-moving engines | an "FR" operator hidden behind a program label |

**Recommendation: D for execution, with B's small interpreter as the independent check.** A is a useful control only.
C should wait: share contracts first (§8), code later if at all.

- **Representation.** A component gains an alternative to the layer stack: a declared, acyclic, *bounded-vocabulary*
  list of typed operations over named values, plus state regions. Not a general graph language: no loops, no
  user-defined operations, and an unknown operation is refused.
- **Guard against opacity.** The test that the program is real, and not a label on an opaque model, is that editing it
  changes execution as predicted (probe A's control and interventions, run through LARQL).

**The strongest counter-argument.** VINDEX3's own precedent is coarse operators: Mamba2 and KDA each entered as one
judged operation. One `FBlock` operation would be cheaper for FR. I recommend against it because the engine already
supports 19 optional checkpoint features, so coarse operators would mean a new one for most of them. If only FR-type
models will ever be converted, the coarse operator is the better choice.

## 6. Numerical parity strategy

1. **Operands:** SHA-256 of every array's payload, source against container. Exact.
2. **Discrete choices:** candidate sets, selected nodes, their order. Exact.
3. **Same kernels (D):** every stage bit-identical to native, on the same machine and build. Not across CPU types: the
   readout product (`matrixmultiply`) picks its kernel by CPU feature. There, gate 4 applies.
4. **Independent interpreter (B):** every stage and the full log-probabilities within 1e-12 absolute. Probe A measured
   1.6e-14; QLM states a *relative* 1e-12 for block values against its Python reference, wider where a value passes through the F2/F3 memory; this gate is absolute [corrected].
5. **Interventions:** within 1e-11 (measured 2.7e-13).
6. **f32** may exist later as a separate representation marked approximate. It is never the canonical one.
7. **Controls in every run:** the wrong-candidate program must fail; the f32 run must fail gate 4.

FR is weak on one point: it keeps all candidates under softmax, so tie order affects only the order of summation. A
top-k model is needed to test tie-breaking. `fblock-F3-100k-m2` is the proposed second target: its
attention keeps the positive top 4 with damped weights, and its memory reads the 4 nearest keys.

## 7. Smallest credible experiment (V2 to V4)

| step | work | pass |
|---|---|---|
| E1 | Adapter crate outside both engines. Write FR as hashed segments plus the declared program; read it back; interpret it in Rust | gates 1, 2, 4, 5 from the container alone, with the checkpoint removed |
| E2 | The same program through `qlm-block` kernels | gate 3 |
| E3 | Second target, without new vocabulary except nearest-key selection | gates 1 to 4 |
| E4 (run second) | Describe one existing VINDEX3 model (GPT-2) in the same vocabulary, on paper | no operation's meaning has to change |
| — | **Review.** Only then: a LARQL branch adding the program form, F64 and the state fields, so `vindex verify` and `larql` open FR | V3 and V4 through LARQL |

E1 to E3 need no change to either engine, and they are *not* V3 or V4: until LARQL opens the container, the claim is
"a declared program is sufficient", not "VINDEX3 runs QLM".

**Stop conditions:** E3 needs a model-specific operation; or E4 shows the vocabulary serves only QLM. Either one means
VINDEX3 should stay decoder-scoped and option A is the honest integration.

E4 comes before E2 and E3, on the LARQL session's advice: it is the cheapest step that can stop the work.

**Effort (rough):** E1 to E3, about 1,000 to 1,500 lines. The LARQL branch, 2,500 to 4,000 for the program form, F64
and executor only. **The larger cost is probably elsewhere:** LQL, DIFF, COMPILE, patches, capture and interventions all
address layers and sites, so each must support a second program form or refuse it explicitly. The LARQL session expects
this to exceed the executor; it has not been estimated. For scale, admitting Mamba2
with schema 6 added about 2,500 lines of non-test source, and the conv-QKV hybrid about 1,700 over two commits. Both
kept the layer-stack frame; this would not.

## 8. Hardening both engines need

| concern | LARQL | QLM | proposal |
|---|---|---|---|
| Execution identity | `ExecutionIdentity`: model, pinned operands, lowering, process arithmetic | checkpoint id and engine revision; no per-run identity, and a model derived in memory **keeps the original checkpoint's id**, so two different models can report the same one [corrected: an earlier version said it had none] | agree the fields; QLM adopts the idea, not the type |
| Dependency and invalidation | source stamp invalidates prepared images | five ordered stages | derive both from declared program edges |
| Refusal kinds | `larql-execution`: a leaf crate with no LARQL dependencies | named refusals per module | the one plausible shared crate; not now |
| State lifecycle | declared regions, sealed with provider identity | regions, versions, budgets | agree on scope, initial value, dtype, reset |
| Conformance | fixtures per family | frozen references | a shared set of small fixtures with per-stage expected values. **Do this first** |

## 9. Risks and open questions

**For the owner**
1. Should VINDEX3's scope widen beyond decoder systems? The specification says no today. E1 to E4 can run before this
   is answered; the LARQL branch cannot.
2. Is bounded vocabulary the right limit for V7 and V8? Acquired programs and cycles need control flow that §17 rules
   out. My provisional view: store programs as content-addressed objects run by a declared exact executor, and keep
   cycles in the runtime.

**Risks**
- The vocabulary grows until it is the general graph language the specification rejects.
- VINDEX3 3.0 is still a candidate and its byte-level ABI is not frozen (§21). If it freezes before this is decided, the
  change may need a new generation.
- QLM's target architecture is moving towards the typed working graph. FR exercises none of it, so success on FR says
  little about V5 to V8.
- `del1-nr7-em`, the delivery candidate, has no acquired capabilities and depends on a Python scorer. It is not a V7
  target, and the delivery session knows of none.

## 10. Capability ladder

| level | state |
|---|---|
| V0 audit, V1 matrix | **done, for review** |
| V2 native representation | proposed (E1) |
| V3 admission and inspection, V4 parity through LARQL | need the scope decision |
| V5 stateful generation | state fields (G3); FR resets each sentence, so stories also need story scope |
| V6 interventions | sites named by program value; probe A suggests it follows from V4 |
| V7 capabilities, V8 composed graphs | need a program object and a suitable QLM checkpoint; none exists yet |
| V9 exact optimisation | after V6 |

No transformer weight, activation or extracted knowledge is used anywhere in this work.

## Reproduce

`probes/run.sh` (needs the FR checkpoint, a qlm Python environment at `e955b97` and `larql` 0.5.0). Outputs:
`probes/probe_a.out`, `probes/probe_b.out`.
