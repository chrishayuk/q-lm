# QLM-VINDEX-004 (proposal): invoking a native acquired program from a declared computation, and the smallest mixed model

**Status:** design only, 2026-12-13 morning. Nothing here is built and nothing is frozen. This document follows `../migration/unified.md`, sections 2 and 3, and replaces the
"invoke" sketch there with the execution contract as it is now being implemented. It asks the owner to decide six things (section 6).
**One-way rule, unchanged:** migration research may use neural evidence. None of it enters QLM's learning.

## 1. What exists today, and what is approved

| thing | where | state |
|---|---|---|
| program identity | `qlm-program/src/capability.rs:1-47, 141` (`Id`, `canonical`, `SEMANTICS = "qlm-program/1"`) | on `origin/main` 15facb9 |
| content-addressed library, dependencies by id | `capability.rs:154-250` (`Library::insert/get/merge/validate`) | on main |
| the one executor | `qlm-program/src/exec.rs:181` `call(op, args, alu, store_bits, caller_memory, &mut Work) -> Result<Vec<Value>, ExecError>`; `allowance` at :150 | on main. It checks limits, **not domains**, and returns **no receipt** |
| the model's library in a checkpoint | `qlm-block/src/model_library.rs` (section `capabilities/1`, ids checked on load, provenance beside the store) | on main |
| invocation inside QLM's cycle | `qlm-block/src/invoke/step.rs:25-91` (`Invocable`: id, op, `Domain`, work, store_bits; `apply_within`) | on main. Its domain is a two-value enum, and a refusal collapses to `None` plus one flag, so the reason is lost |
| the execution contract, version 1 | `qlm-archive/experiments/engine-readiness-2026-12-12/DOMAIN-CONTRACT-DRAFT.md` | **approved by the owner, with amendments, 12 Dec** |
| contract PR 1: record, `ContractId`, `Contracts::closed`, `Contract::admit`, `Outcome` | `~/chris-source/qlm-contract`, branch `engine/execution-contract`, uncommitted (read here, not touched) | in progress. It reproduces the worked example `49fc1486…` and mid-training's ten ids |
| PR 2: enforcement in the executor, nested calls, remembered results, **the receipt** | engine | not started |
| PR 3: contracts in checkpoints, evidence. PR 4: the shared QLM/LARQL conformance fixture file. PR 5: acquired-only execution | engine | ordered, not started |
| a contract for `abs_diff` | PR 1's fixture `tests/fixtures/execution-contracts-v1.json`: program `8335ee1017af3cd9…c416`, box [0, 200]², id `76047116a639e344…dee94`; box [0, 4096]², id `7ee87fff1f093080…a0a8`. Limits: total_steps 65536, result_bits 256, work_bits 1024, store_bits 4096 | draft records from mid-training. Both ids recomputed here from the written rule and they match |

**PR 1's outcome type, as written:** `Success(values)`, `NoContract`, `Malformed(Arity | NotInteger{argument})`, `OutsideDomain{argument}`, `Undefined` (reserved), `Exhausted(Limit)`, `Failed(ExecError)`.
`Limit` is one of `own_steps`, `total_steps`, `result_bits`, `work_bits`, `store_bits`. Each outcome has a fixed `name()` for traces.

**The declared program form** (`larql-program`, experimental version 5, branch `research/vindex-003`) has a closed set of operations, no control flow, and no conversion from a real to an integer.
`select` is the only way from reals to integers: it gives indices.
Kernels (`kernel.rs`) are its only way to run something other than the interpreter. They are deliberately unsuitable here: a kernel must agree with a definition's body, and an acquired program has no body in this form.
Its machine takes caller-supplied operands, kernels and a budget (`run.rs:32-80`).

**What is missing for invocation:** a receipt (PR 2), enforcement (PR 2), the shared cases (PR 4), an operation in the declared form, a place in the container, and an adapter between the two.
The owner said to design the interface and fixtures and not to invent a temporary contract while PR 2 is unbuilt. Everything below is that.

## 2. The invocation form

### 2.1 One new operation, `invoke`

```json
{"let": ["d"], "op": "invoke", "in": ["a", "b"],
 "program": "8335ee1017af3cd926a20b89fcd813feb56dce47b090cb50e700ed53f0b9c416",
 "contract": "76047116a639e34495e02d3ee7e5a63dea5b8cca748397733425f12aba3dee94",
 "results": ["i64"], "outcome": "o"}
```

- **Inputs:** i64 scalars, one per contract input, checked at admission against the contract's declared count. Bounds are **not** checked here. That is the executor's job (`Contract::admit`). Checking them here as well would be a second domain checker.
- **Results:** each one is `i64[k]` with a run-decided length k: 1 on success, 0 on any other outcome. `outcome` is an i64 scalar code from the table in 2.3. Both are ordinary values: they can be observed, overridden in counterfactuals, and read downstream.
- **Identity:** the statement's canonical form includes both ids. So the enclosing definition's transitive id, and the program's id, change when either the program or the contract changes. Neural definitions that do not call `invoke` keep their ids.
- **Admission:** refuses a contract whose record is not in the container, a contract whose `program` is not the statement's program, a contract whose bounds do not fit in i64 (the draft's VINDEX note, section 6), and `results` that do not match the contract's `outputs`.

### 2.2 Refusal: "contributes nothing" as an empty value, not an abort and not a fallback

A refusal can surface in three ways:
- **(a) Abort the step:** a typed error, with state left as it was. That is what every other refusal in the form does.
- **(b) A value the program branches on:** the form has no branches.
- **(c) An empty result plus an outcome code.**

**Recommendation: (c), with (a) available per statement as `"refusal": "abort"`.**
- (c) represents the draft's rule, "on any other outcome the capability contributes nothing", without fabricating anything. `take` of zero rows, then `reduce sum`, is exactly zero. So a downstream contribution vanishes, and no number ever stood in for the answer.
- The language model still produces a distribution, as section 4 of the draft requires, and the outcome is visible to whatever later chooses an answer.
- (a) suits programs whose step has no meaning without the result.
- (b) is rejected for now: it needs control flow, which `unified.md` section 4 leaves open.
- **Guard:** admission refuses any use of a result that is not shape-safe for k = 0. Allowed: `take` as indices, `reduce`, `length`, `group`. Refused: `take` with axis-0 index 0, or `reshape` to a fixed size. So no program can read a missing value as if it were there.

### 2.3 How the declared program sees each outcome

| PR 1 outcome | `outcome` code | results | step |
|---|---|---|---|
| `Success(values)` | 0 | k = 1, the value | continues |
| `OutsideDomain{argument}` | 1 | k = 0 | continues; the receipt names the argument |
| `Exhausted(limit)` | 2 | k = 0 | continues; the receipt names the limit |
| `Undefined` (reserved) | 3 | k = 0 | continues |
| `Failed(error)` | 4 | k = 0 | continues; the receipt holds the error and the nested-call path |
| `Malformed(_)` | none | none | **refused at admission** (count), or the step aborts (an argument not an integer cannot occur: inputs are i64) |
| `NoContract` | none | none | **refused at open**: a container that names a contract the adapter cannot load is not opened |
| (adapter) result outside i64 | 5 | k = 0 | continues; receipt `"unrepresentable"`. **Not a QLM outcome**, and never reported as `Failed` (decision 3) |
| (adapter) no adapter present | none | none | **refused at open, by name** |

With `"refusal": "abort"`, codes 1 to 5 abort the step instead, with the same receipt.

### 2.4 The host interface (larql-program stays a leaf)

`larql-program` defines a trait. An adapter outside it implements the trait with QLM's executor:

```rust
pub trait Capabilities {
    fn executor(&self) -> (&str, &str);                    // ("qlm-program", revision): recorded, never interpreted
    fn verify(&self, program: &[u8], contract: &[u8]) -> Result<(String, String)>; // the ids, recomputed by QLM's code
    fn invoke(&self, program: &str, contract: &str, args: &[i64], limits: &CallerLimits) -> Receipt;
}
```

- The machine takes `&dyn Capabilities` beside `&Kernels`. A `Capabilities::none()` refuses every container holding a capability.
- **The adapter** lives in the research repository (`q-lm-vindex/interop/adapter`) and depends on both crates. That gives no cycle, and neither engine depends on the other.
- **It does three things only:**
  - converts i64 to QLM integers and back;
  - calls the one executor with the contract enforced (PR 2);
  - copies PR 2's receipt.
- It holds no domain logic, no remembered results of its own, and no arithmetic.

### 2.5 Storage in the container

Each object is a sibling content-addressed object of version 5, alongside the declared program. Older readers already refuse version 5.

| object | stored as | named by |
|---|---|---|
| program | QLM's canonical capability bytes, unchanged, dependencies included | its QLM id, recomputed on open by the adapter (`verify`) |
| contract | its canonical record, byte for byte | its contract id, recomputed on open |
| evidence | its record, optional for research | its own id; never in the contract's id |

- The model id covers all three by digest.
- Changing a bound changes the contract id and the model id, never the program id.
- Altered bytes give an id mismatch and the container is refused at open.
- **A library** (not part of this proposal yet) would be one more sibling object. It would hold the engine's library record byte for byte (`id` = hash of the sorted entry ids, plus `derived_from`; QLM-CUM `REGISTRY-LIBRARY-PROPOSAL.md`). Its id would be recomputed at open and refused on a mismatch, so the container never gives a library a second id. Untested.

### 2.6 Budget, determinism, replay

- **Limits in force** are, per limit, the smaller of the contract's and the caller's.
- **The caller's limits** are part of the run's `Budget` (a new `capability` field). There is no default.
- **`total_steps` is one budget per machine step.** One token step is "one computation" (decision 4), so every invoke in a step draws from it.
- **No remembered results on this side.** Logical and physical steps are equal unless PR 2's executor reports reuse; if it does, both are recorded.
- **Replay:** each receipt holds what is needed to re-execute the call through the adapter. A replay must give the same outcome and the same values: a gate, in 3.3.
- The executor is exact and integer, so a change of executor revision is recorded but is not expected to change bits.

### 2.7 The receipt

Fields from PR 2, as the engine described them:
- program id and contract id;
- outcome with its cause, and the nested call's path;
- logical and physical steps;
- the limits in force.

**Additional fields VINDEX needs** (the engine asked; proposed here for PR 2 or for the adapter to add):
1. The executor's name and revision. The adapter's revision is kept separately.
2. Enforcement: `checked`, or `unchecked` (research only; a delivered container cannot load it).
3. The arguments as decimal strings, and the results as decimal strings: the canonical form's integer rule.
4. Whether the result was remembered (once PR 2 reuses results).
5. On the VINDEX side only, not asked of QLM: the model id, the step index, the statement path (`def/label/let`), and the code from 2.3.

## 3. The smallest mixed model: fixture MIX-0

An engineering fixture. It makes **no** claim about neural arithmetic or migration.
The neural part is synthetic, with fixed weights written for the fixture and labelled as such. GPT-2's miniature with `invoke` (`unified.md` section 3) comes second.

### 3.1 The model (one declared program, one entry `step`, input `token` below V = 16)

| # | statement | kind |
|---|---|---|
| 1 | `h = gelu(E[token] · W1)`, with E `f64[16, 8]` and W1 `f64[8, 8]` | neural |
| 2 | `la = h · Wa`, `lb = h · Wb` (`f64[16]` each) | neural |
| 3 | `ia = select(la, count 1)`, `ib = select(lb, count 1)` (indices, i64) | neural to integer, the form's only route |
| 4 | `a = ia * 20 - 40`, `b = ib * 20 - 40` (i64) | integer: operands from -40 to 260, so both sides of [0, 200] are reached |
| 5 | `d, o = invoke(abs_diff, contract 76047116…, a, b)` | **native acquired program** |
| 6 | `r = reduce_sum(take(R, d))`, with R `f64[201, 8]` | uses the result: zero when k = 0 |
| 7 | `logits = (h + r) · Wout`, with Wout `f64[8, 16]` | neural |

- The weights are chosen so that every argmax has a margin, which avoids ties.
- The 16 tokens are fixed to cover:
  - (i) both operands inside the box, in both orders and equal;
  - (ii) `a < 0`, so the outcome is outside the domain at argument 0;
  - (iii) `b > 200`, outside at argument 1;
  - (iv) both outside, where only the first is reported, as the executor reports it.

### 3.2 What it demonstrates

| owner's requirement | in MIX-0 |
|---|---|
| neural computation produces the capability's inputs | statements 1 to 4 |
| executed by its native mechanism | statement 5, through the adapter, by `qlm_program::exec` with the contract enforced |
| its result feeds later computation | statements 6 and 7 |
| refusal explicit and handled | code 1 with the argument, k = 0, so r = 0 exactly |
| coherent identity and execution receipt | model id over program, contract and declared program; one receipt per invoke per step |
| replaceable, inspectable, verifiable on its own | changing `program`/`contract` changes the model id and no neural definition id; the capability is checked at open |

### 3.3 Gates, to be frozen before anything runs

| gate | passes if |
|---|---|
| X1 success | for every token in group (i): the outcome is 0, `d` equals the result of a separate direct call of the native executor on (a, b), and the logits are bit-identical to the neural-only program run with the row `R[d]` injected by `Override` |
| X2 refusal | for every token in groups (ii) to (iv): the outcome is 1 with the right argument, k = 0, and the logits are bit-identical to the neural-only program |
| X3 neutral table | with R = 0, every logit is bit-identical to the neural-only program for all 16 tokens |
| X4 identity | the model id changes when the program id or the contract id changes; every neural definition id is unchanged; altered capability bytes, a missing contract and a missing adapter are each refused at open, by name |
| X5 receipts | one per step, every field present; replaying them through the adapter gives the same outcomes and values; two runs give identical trace bytes |

| control (each must fail the gate named) | expected |
|---|---|
| C1: `invoke` replaced by the unrolled dataflow `abs_diff` (stage D) | X4: another definition id, no receipt. Never reported as the capability |
| C2: the caller's `total_steps` = 2 | X1 fails for the pairs where `a < b`, which take 3 native steps: `Exhausted(total_steps)` |
| C3: contract [0, 100]² (a new id) | X1 fails for operands above 100; X4 shows a new model id and an unchanged program id |
| C4: adapter absent | refused at open |
| C5: a contract whose `program` is another id | refused at admission |

`abs_diff` inside a contract box has no counterpart of stage D's 17 extra refusals. Those came from operands beyond what the unrolled form could hold, and the box excludes them before the first step.

### 3.4 Built now, or after the contract

| part | can be built now, in an isolated research branch | waits for |
|---|---|---|
| `invoke` operation, admission rules, k = 0 guard, `Capabilities` trait, receipt plumbing in the trace, container storage and open-time refusal | yes, after the owner approves `invoke` (decision 1), tested with a **recorded-receipt double** that only returns receipts captured from the native executor; it executes nothing and is unit-test only | nothing |
| the adapter | no | PR 2 (enforcement and the receipt). Calling `exec::call` and checking bounds ourselves would be a competing domain checker |
| X1 to X5 and controls | no | PR 2, and PR 4 for the shared cases |
| draft shared cases in the canonical record form | yes (below) | PR 4 decides the file |

**Draft cases for PR 4, VINDEX-specific.** These are proposed record shapes. The PR 4 owner decides the final file.
```json
{"case":"abs_diff just inside","contract_id":"76047116…dee94","args":["0","200"],"limits_in_force":"contract","expected":{"outcome":"success","values":["200"]}}
{"case":"abs_diff just outside, argument 0","contract_id":"76047116…dee94","args":["-1","5"],"limits_in_force":"contract","expected":{"outcome":"outside domain","argument":"0"}}
{"case":"abs_diff 3-step pair under total_steps 2","contract_id":"76047116…dee94","args":["3","9"],"limits_in_force":{"total_steps":"2"},"expected":{"outcome":"exhausted","limit":"total_steps"}}
{"case":"bound beyond 64 bits","contract":"<abs_diff record with max 2^64>","expected":{"vindex":"refused at load: bound outside i64","qlm":"accepted"}}
```
(In the published file, ids are written in full. The steps for 3-step pairs come from stage D's native table: 913 of the 1,937 pairs took 3 steps.)

## 4. What Gemma M0/M1 would have to supply

LARQL has **not** started M0/M1 this window. Its owner instructions put IDENTITY-002, resident LQL and REUSE-002 first, and it will ask the owner to confirm the approval and its timing at about 09:40.
For a substitution to be expressible in this form, the investigation would have to establish the following:

| need | why the form needs it |
|---|---|
| **a boundary**: the sites (layer, component, positions) whose removal is causally shown to remove the arithmetic contribution | a definition boundary to cut at. If the mechanism is spread across many layers, a lossless rewrite must gather it first (`unified.md` section 4), or it is reported as not substitutable yet |
| **operands as discrete values**: whether the operands and the operation can be recovered exactly at a site | `invoke` takes integers, and the only route from reals is `select`. A decoder fitted on Gemma is neural-derived: allowed in migration research, never in QLM learning |
| **the result's encoding downstream**: what a replacement must write back, and where | statement 6's role. A write-back table fitted on Gemma is again migration-side evidence. Causal and representational evidence are kept apart, as LARQL proposes |
| what the original still feeds | which operands are freed when the original is removed; admission derives this |

Decodability alone justifies nothing (the owner's rule). MIX-0 uses a table, not Gemma's state, so it says nothing about any of the above.

## 5. Principles, section 5

- **Element:** acquired capabilities as model-graph objects, invoked from a declared computation.
- **Shared state:** the contracts and programs in the container, and the receipts in the trace. There is no private store.
- **Common contracts:** `qlm_program::exec` with PR 2's enforcement is the only executor and the only domain check, and the outcome names are PR 1's.
- **Learning:** none.
- **Generality:** `invoke` names no operation, model family or benchmark.

## 6. Open decisions for the owner

1. **Approve `invoke`** as one new experimental operation in version 5, plus the `Capabilities` host interface, built now with a recorded-receipt double, the adapter waiting for PR 2. Or wait for PR 2 entirely.
2. **The refusal form:** an empty result plus an outcome code by default, with `abort` per statement (recommended). Branches on an outcome stay deferred.
3. **A result that does not fit in i64:** is it an adapter outcome, `unrepresentable` (recommended), or should the engine fold it into `Failed`? A QLM-side change is not proposed.
4. **The scope of `total_steps`:** one budget per machine step, the token (recommended), or per session.
5. **MIX-0's neural part:** synthetic weights first (recommended, cheapest, no claims), then GPT-2's miniature. Or GPT-2's miniature directly.
6. **The receipt fields in 2.7:** whether to ask the engine to include items 1 to 4 in PR 2's receipt, or to have the adapter add them.

## 7. Owner rulings after the window (relayed by Delivery, about 11:20, 13 Dec)

- **Mixture weights become explicit operands,** not constants inside a definition. Independently acquired components are then composed and inspected without parameters hard-coded into execution. This also settles the A4-id finding from 003: a weight refit will change data, not a definition's id. Not yet implemented: `compose_exact.py`'s MIX definition still holds k, w and floor as constants.
- **`write_at` is approved in principle** as a generic indexed write with exact validation, refusal and atomicity. Its contract is to be agreed with the engine agent.
- Decisions 1 to 6 above are still open.
