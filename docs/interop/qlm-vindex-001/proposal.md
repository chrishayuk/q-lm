# Proposal: an additive program form for VINDEX3 (for review; nothing here is implemented in LARQL)

**Constraint set by the owner:** backward compatibility. VINDEX3 must not break.
Source read: larql `c964e417b`. Released reader probed: `larql` 0.5.0 (`compat_probe.json`).

## 1. Compatibility rules

| rule | reason |
|---|---|
| C1. Existing containers stay byte-identical and take today's code path | nothing to migrate, nothing to re-qualify |
| C2. A container is written with the new **index version** only if it uses the new form | old releases keep reading every ordinary container made by a new release |
| C3. New meaning is never an optional field | released readers ignore unknown fields on the graph, components, objects, execution surface and index: `inspect`, `verify` and `exec` all succeed as if the field were absent |
| C4. Old readers refuse the new form by name | index version 5 gives: "does not support; supported: 1-2 (VINDEX2), 3-4 (VINDEX3)". Graph schema 7 also refuses, but advises re-encoding an *older* graph |
| C5. A new reader accepts graph schema 6 under index 3-4, the new graph under index 5, and refuses any other pairing | some code reads the graph after the index check |
| C6. `ComponentOpPlan`, `LayerPlan`, `PlanBackend`, the codec trait and the f32 path are not edited to carry the program | they are qualified; widening them would put that at risk |

C2, C4 and C5 were agreed with the LARQL session, which proposed C2's "only when used" and C5.

## 2. Shape

```text
index v3-4 ─ graph schema 6 ─ component ─ ComponentOpPlan (layers) ─ PlanBackend (f32) ─┐
                                                                                        ├─ LogitsSession ─ generation, sampling
index v5 ─── graph, new form ─ component ─ DeclaredProgram ────────── ProgramRuntime ───┘
```

- **Two sibling forms, one per component.** The program is an alternative to the layer plan, not a layer above it.
- **They meet at `LogitsSession`** (`larql-inference/src/vindex3/session.rs`). It is already format-neutral: `prefill`, `step`,
  `position`, "or anything that can advance one token and price a vocabulary". `generate_session` takes any of them.
- **The layer plan as a specialised form.** A definition has a content id. An executor may claim a definition it has a
  qualified kernel for, and otherwise interprets its body or refuses. A transformer layer could be described as such a
  definition, with today's executor as its kernel. That is a possible later *view* of existing plans. It is not needed
  for QLM, and no existing container would be rewritten to get it.

## 3. What has to be added

| item | where | note |
|---|---|---|
| index version 5, written only when needed | `larql-vindex` index reader and writer | the reader already accepts a range |
| component role and object kind for a program; its operands as ordinary objects | new graph form only | closed enums: an old reader fails at parse, so C4 must refuse first |
| declared program: regions, definitions, entries, observed stages | new module beside `opplan` | vocabulary in `generality.md` |
| static admission: types, closure, unused and carried operands | same | same discipline as `opplan` closure |
| F64 operands | an operand reader of the new runtime | not a codec: `decode_rows` writes f32, so an F64 codec could only narrow |
| state regions: dtype, initial value, reset scope | new runtime | not `RecurrentGeometry`, which declares zeros and f32 only |
| `ProgramRuntime` implementing `LogitsSession` | `larql-inference` | logits narrow to f32 at that trait; the f64 distribution needs its own accessor |
| a hash of `system_graph.json` in the index | required under index 5; optional in ordinary containers | today nothing in the index covers the graph. See the note below |

**The hash is an exception to C3**, and only because ignoring it loses a check and never changes what is computed. A new
reader that finds it must verify it; when it is absent, `verify` says "graph not covered". Writing it into ordinary
containers would make a re-encoded file differ from today's bytes, which conflicts with C2 read strictly. **Recommended:
only under index 5**, until the owner decides otherwise. (Conditions from the LARQL session.)

## 4. Surfaces that address layers

The LARQL session expects these to cost more than the executor. A first version can be smaller, because most surfaces can
refuse and LQL already has the mechanism. The server and CLI are the exception: each needs real work (its review found this).

**Failure rule.** After a failed step, a session is put back as it was or refuses to continue. The experiment puts it back.

| surface | today | first version | full support |
|---|---|---|---|
| generation, sampling, as a library | `generate_session` over `LogitsSession` | works | works |
| server, and `larql run` | hold a concrete `Vindex3Runtime`, `ResidentModel<B: PlanBackend>` and `KvState`; they do not enter through the trait | a second model variant that prefills through the trait and refuses resume | resume through the continuation id |
| `inspect`, `plan`, `verify` | graph and payloads | support | support |
| LQL | `Backend` enum; statements a binding does not serve return a capability refusal (`unsupported`) | a new variant: USE, STATS, INFER; the rest refused | SHOW STAGES, capture and intervene by value path |
| capture, observe, intervene | layer + site (`SublayerSite`), f32 vectors | refused | by value path: this is native to the program form |
| DIFF | one file, over `ComponentOpPlan` | operands only | definitions by content id |
| COMPILE, patches | layer-keyed overlays | refused | operand patches |
| representation, quantisation, measure | roles and layers | refused: the canonical form is exact | separate decision |
| KV engines, Metal, shards, layer RPC | layer plans | refused | not proposed |
