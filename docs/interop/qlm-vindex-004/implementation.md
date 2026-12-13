# QLM-VINDEX-004: `invoke` as built (experimental, 13 Dec, larql `research/vindex-003`)

Approved by the owner about 11:25 (decisions-2026-12-13.md). Version 5 stays experimental. Nothing is merged.

## What is built
- **`invoke`** (`ir.rs`): `program` and `contract` (64-digit lowercase hex ids), `results` (≥ 1) and `refusal` (`empty` or `abort`). All four are in the statement's canonical form, so in the program id.
- **Admission** (`admit.rs`):
  - allowed in entries only, not in definitions (a definition stays pure and kernel-replaceable);
  - takes integer scalars;
  - gives `results` integer lists, each of a run-decided length (1 on success, 0 otherwise), then the outcome code as an integer scalar;
  - one (program, contract) pair cannot be used with two signatures;
  - every pair is listed in the report.
- **Host interface** (`capability.rs`): `Capabilities` with `signature` and `invoke`; `Receipt` (ids, outcome, logical and physical steps, native facts copied verbatim); `CallOutcome` with codes 0 success, 1 outside domain, 2 exhausted, 3 undefined, 4 failed, 5 unrepresentable. larql-program stays a leaf: it executes no acquired program and checks no domain.
- **Runtime** (`run/invoke.rs`):
  - `Machine::with_capabilities(host, CallBudget)` checks every pair's signature when binding. A program that invokes refuses to run without a host.
  - **Limits:** each call gets the smaller of the step's remaining share and the session's remaining ceiling. Steps spent stay spent if the step is later refused: they were executed. A reset restores the session ceiling.
  - **Checked on every receipt:** it must name the same program and contract, and a success must be within the limits given; otherwise the step is refused. Values come from the host only.
  - **Integration record per call:** step, statement path, typed arguments, limits, code, whether it aborted, and the receipt.
  - **`abort`:** the step is refused with the outcome's cause ("outside domain", "exhausted", "undefined", "failed", "unrepresentable"), and every state change in the step is undone.
- **i64 boundary:** a result outside i64 is the host's `unrepresentable` (code 5), never `failed`. Natively it is a success with a big integer. Lifting the boundary means adding arbitrary-precision integer values to the form; that changes the form, not the contract. It is documented in `capability.rs`.

## Tests, with a recorded-receipt double (plumbing only)
- `tests/invoke.rs`: success into later statements with native facts copied; refusal as an empty value plus a code (the sum is exactly 0); unrepresentable; abort undoing an earlier region write; the step share and session ceiling, and a reset; binding refusals; admission refusals; ids in the program identity; a lying receipt refused.
- `tests/mix0.rs`, the MIX-0 plumbing: synthetic neural weights choose the operands for 16 tokens. `invoke` is called and its result enters the logits through R[d]. The logits are bit-identical to the neural-only program with R[d] put in by counterfactual, or with nothing put in on a refusal. A zero table gives the neural program exactly. Receipts and values are identical across runs. The contract changes the program id, not the neural definitions' ids.
- **Where the receipts come from:**
  - successes replay native qlm's `abs_diff` (engine 9b21fdd; `interop/abs_diff/native_mix0.json`, 256 pairs, made by `native_mix0.py`);
  - refusals are synthetic: the engine has no contract check yet, so the test fixture applies the draft box [0, 200]² to make them. That is a fixture, not a runtime domain check.

## Not built, and not claimed
- **The adapter to QLM's executor:** it waits for engine PR 2 (enforcement and the receipt).
- **MIX-0's frozen gates X1-X5 and its controls:** they need the adapter.
- **Container storage of program and contract objects, and open-time verification (2.5):** next.
- **Native mixed execution:** not shown until the adapter runs the real executor.

## MIX-0 against the native executor: status, 13 Dec 15:10

- The engine's execution-contract stack #110–#114 is on qlm main at 24a39b0. That includes #111, checked execution, and #113, the shared conformance fixtures.
- **Open:** the engine says checked execution does not yet cover the invoke and cycle paths. X1–X5 wait for that.
- Asked the engine whether main has a public entry point that runs one acquired program by (program id, contract id), with typed integer arguments and a step limit, and returns the outcome and the native receipt. That is the call the host adapter needs. Answer pending; nothing will be built around it in the meantime.
- Until then MIX-0 qualifies the plumbing only (recorded-receipt double, larql 757368477).
- **Engine's answer (15:15):** main has `qlm_program::exec::checked::call_checked(op, plan, args, memory, work) -> Receipt` and `call_checked_under`. Their `Receipt` carries the program and contract ids, the arguments as seen, an outcome (Success, NoContract, Malformed, OutsideDomain, exhaustion and failure cases), the nested refusal path, the limits in force and the cost. These calls take a resolved operation and plan, not ids. There is no by-id call and no Python or CLI wrapper. The call the adapter needs (ids, typed integer arguments and a step limit, returning the outcome and receipt) does not exist yet. The engine has recorded it as a requirement, in the remaining R25 work, sequenced after R30. VINDEX waits and builds nothing around it.
