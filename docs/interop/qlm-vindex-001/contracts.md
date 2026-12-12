# Proposed contracts: numbers, identity, dynamic execution

Proposals for review. "Shown" means an experiment in this workstream demonstrated it; "design" means it did not.

## 1. Numerical contract

Nine fields, declared separately because none implies another:

| field | QLM today | why it is separate |
|---|---|---|
| storage | f64 | what the bytes are |
| decode | f64 | a codec may widen or narrow. LARQL's canonical decode is f32, so f64 storage there does **not** give f64 values |
| compute | f64 | products |
| accumulate | f64 | sums may use another width |
| order | ascending (reference) | changes the last bits. Shown: numpy's order gives up to 6.8e-13 |
| state | f64 | a session that keeps f32 rows is another model over time |
| output | f64 | LARQL's `LogitsSession` returns f32, a conversion that must be visible |
| authority | native qlm, at a named revision | who is right when two executors differ |
| tolerance | 1e-12, at every observed stage | what "agrees" means |

Rules:
1. **Narrowing is written down** (`cast`), never implied. Shown: mixing dtypes is refused, and f32-rounded operands fail the gate.
2. **Discrete choices have no tolerance.** Selection, order and tie rule agree exactly or execution has failed. Shown: f32 operands
   can keep every choice on these inputs and still fail on values, and reversed ties fail on choices. Both checks are needed.
3. **Bit-identity is a property of one executor build on one machine**, never of the format. The claim carries machine, build and
   thread count. Shown on one machine only.
4. **Grouping of additions is part of a bit-identity claim.** Shown: the delivery base stays within 1e-13 but is not
   bit-identical, because native accumulates the contextual value directly into the read.
5. **Exact or approximate is declared per mechanism.** An approximate one needs its own evidence; it never inherits this one's.

6. **A kernel may need more than the definition says.** Looking up a key by binary search is right only if the keys are sorted, and the
   definition holds for any keys. So the kernel checks, and refuses. Shown: a kernel claim is (definition id, conditions on operands).

## 2. Identity

| identity | covers | status |
|---|---|---|
| operand | dtype, shape, SHA-256 of the canonical bytes | shown |
| definition | parameters, body, results; not its name | shown: native kernels attach by this id, and an edited body has none |
| program | regions, definitions, entries, observed stages | shown |
| artifact (model) | program, operands, vocabulary, numerical contract, source ids | shown: 48, 41, 63 and 75 corruptions refused, each for its own reason |
| execution | artifact, executor build, which kernel ran each definition, threads, machine, interventions | design; matches LARQL's `ExecutionIdentity` |
| continuation | artifact id, step, every region, checksum | shown: resumed runs bit-identical; altered or foreign continuations refused |
| derived model | parent artifact id, the change, new id | design. An intervention is **not** a derived model: it belongs to the execution |
| **a warning from QLM today** | a model changed in memory keeps its original checkpoint id | so `id` alone is not evidence of which model ran |
| evidence | the executor, inputs, gates and result | design: a receipt beside the artifact, never inside its id |

- Derived data must be reproducible: the exporter rebuilt each source integer array from its converted form and compared hashes.
- `index.json` in VINDEX3 does not hash `system_graph.json`. For a program, whose meaning is in the graph, it must.

## 3. Dynamic execution (design, with what the evidence supports)

| capability | proposal | evidence |
|---|---|---|
| conditional execution | at the entry, by input id; bodies stay straight-line | shown: sentence boundary |
| dependency invalidation | derive from the program what each operand reaches, through state to a fixed point | shown: 529 (operand, stage) pairs derived as out of reach, none moved when perturbed |
| counterfactual replay | override a named value at a step; rerun | shown: 390 and 420 interventions within 1e-11 of native. The replay reruns the whole sequence; using the derived dependencies to skip work is design |
| capability selection | an address over capability ids proposes; `qlm-program` executes; the result enters a region with its provenance | design; exists in `qlm-block` |
| transactional effects | a step's region writes commit together or not at all | shown for one step: a failed step leaves every region unchanged. Effects over a typed graph are design |
| bounded cycles | a separate declared form: operators by id, beam, depth, work and state limits, goal test, kept chains | design; `qlm_block::cycle` is the executor. Not loops added to this vocabulary |

Every limit is declared or supplied by the caller. None is a hidden default. (An `append` region may declare the most rows
it holds; the experiment added this after review, as an optional field that moves no existing id.)

**Capabilities travel as payloads** (the boundary the engine session agrees with). `qlm-program` recomputes every id on load
and refuses a semantics version it does not implement (`qlm-program/1` today). The id covers the program, interface,
constants, step allowance, memory access and called operations. These sit **outside** it and must be declared:
- the allowed execution modes (acquired program, verified native, unverified native);
- the caller's work, store and ALU limits; how arguments are bound; the address that selects a program;
- effects, which have their own ids and refer to programs by id: a separate payload type.

Equal ids mean the same program. Different ids do not mean different functions.

## 4. Which of LARQL's exact mechanisms could serve QLM

| mechanism (larql `c964e417b`) | for QLM | condition |
|---|---|---|
| prefix reuse with exact history | yes: recurrent state and append regions are the whole continuation | the continuation id above |
| dense operation provider, worker split | no need at this size | |
| prefetch and mapped residency | possible; changes no value | operands are 20 to 130 MB, so little gain expected |
| f32, bf16 or quantised residency | **no**, not as exact | changes the model; needs its own declaration and evidence |
| fixed edges (`fixed_edge`) | no | LARQL declares it a different computation |
| position exits | the idea fits: predict only where asked | state must still advance at every step; not measured |
| demand by dependency | yes, from section 3 | not measured |

No speed claim is made for any of these.
