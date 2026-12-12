# QLM-VINDEX-002: protocol

**Question.** Can one additive VINDEX3 form execute both a transformer and QLM through LARQL, without changing anything that exists?
**Written:** 2026-12-12, before any code of the new form. Committed before any gate is run. Changes go in "Amendments", dated, with the reason.
**Base:** larql `751e8e0d7`. **Branch:** `research/declared-program`, worktree `larql-program`. No merge. No specification change.

## Owner decisions this follows

1. Existing containers, writers and execution paths stay unchanged.
2. The new form has its own index version, 5. The graph digest is required there, and this branch does not write it anywhere else.
3. `ComponentOpPlan`, `LayerPlan`, `PlanBackend` and the codec contract are not edited.
4. A new operation needs two architectures that use it, or a written case that it is a general primitive with a testable contract.
5. A canonical f64 prediction is never narrowed silently.

**Open conflict:** LARQL reports a separate owner instruction that *new ordinary* containers carry the digest too. That is for the owner.
Gate B1 compares this branch with its own base, so it holds either way.

## Design choice that carries most of the compatibility

`ContainerGeneration::V3` keeps reading index versions 3 and 4 only. The new form is opened by **new** entry points. Every existing
surface therefore treats index 5 as it does today: an unknown version, refused. A surface gains the new form only when code is added to it.

## B. Backward compatibility

| gate | passes if |
|---|---|
| B1 bytes | every file of every container that the public fixture writers produce is identical, base against branch |
| B2 execution | logits of those fixtures are bit-identical, base against branch, on the reference and production backends, stepped and resumed |
| B3 suites | LARQL's own suites (list below) pass on the branch, and no existing test file differs from base. A test that also fails on base is reported, not counted |
| B4 old readers | larql 0.5.0 and the base build refuse an index 5 container in every command that opens a container: non-zero exit, and the message names the version |
| B5 new reader | each existing surface either runs the new form or refuses it by name. A surface that returns success without using the program fails the gate |
| B6 pairings | refused: index 5 with the ordinary graph; index 4 with the program graph; index 5 without a digest, or with a wrong one; a container with both a program and a layer-plan component; index 6 |
| B7 frozen code | `git diff` is empty for `opplan/`, `graph/`, `represent/`, `encode/`, and the existing session trait. Every other existing file that changes is listed with a reason |

**Controls.** The B1 comparison must report a container with one changed byte and one with another index version. The B2 comparison must report a
logit with its last bit changed.
**Suites** (named by the LARQL session): larql-vindex library, `vindex3_container_parity`, `vindex3_gguf_dense`, `serialized_maps_are_ordered`,
`conformance_v1_*`, `e0_generation_boundary`, `ingestion_closure`, `lowering_closure`, `continuation_closure`, `architecture_contracts`; larql-kv
`continuation_mem_1`, `external_continuation_provider`; larql-lql `vindex3_lql`, `vindex3_diff`, `vindex3_compile`, `vindex3_compact`,
`vindex3_mutation`, `vindex3_infer_parity`, `vindex3_v2_parity`, `gate_b6`, `capture`, `weight_patch_lql`.

## N. The non-QLM model

The GPT-2 miniature of `fixtures_gpt2.rs`: 2 layers, width 16, 4 heads, 32 tokens, 16 positions, seeded values. No pretrained weights and no text.
**Authority:** `ReferenceBackend`, stepped, operands read from the encoded container's own stored representation.

The reference computes in f32, and inside its norms in f64. So the program declares exactly that, with each change of type written as a cast.
Operands come from the container, converted by nothing.

| gate | passes if |
|---|---|
| N1 exact | logits, and the state after each attention and each layer, are **bit-identical** to the reference at every position |
| N2 tolerance | reported only if N1 fails: largest difference at most 2e-5, LARQL's own bound for this fixture. N2 without N1 is recorded as *not exact* |
| N3 limits | the 17th position is refused by both, and the state is left as it was |
| N4 controls | each of these must fail N1: key and value exchanged; position off by one; a norm bias dropped; norms computed in f32; the score scale removed |
| N5 production | difference from `ProductionBackend` reported. Not a gate: it is a different implementation |

Inputs: the fixture's own 8 tokens, and 20 sequences of 1 to 16 tokens from a fixed generator.

**Predictions.** N1 passes. No operation is added to the vocabulary of 001. The interpreter needs one thing it lacks: real f32 values and the
f64-to-f32 cast. If N1 fails, or a transformer-specific operation is needed, that counts against the proposal and is reported first.

## A. Admission (V3), X. Execution (V4)

| gate | passes if |
|---|---|
| A1 | LARQL opens, inspects and verifies an FR container without the checkpoint, and names its operands, regions, definitions, entries and numerical contract |
| A2 | every corruption of 001 that applies is refused for its own reason, as are the new ones: digest, limits, unknown operation, a cycle of definitions, an operand neither used nor carried |
| X1 | FR through LARQL: 001's inputs and gates. Choices identical, values within 1e-12 of native, at every observed stage |
| X2 | FR through LARQL is bit-identical to 001's interpreter |
| X3 | F3, then the exact memory: the same |
| X4 | 001's controls still fail |
| X5 | running past a declared limit, or a caller's budget, is refused and leaves the state as it was |

## I. Identity and kernels

| gate | passes if |
|---|---|
| I1 | changing a called definition changes the id of every definition that calls it, at any depth. Renaming a definition changes no id |
| I2 | a kernel is used only if all of these match: transitive definition id, operand conditions, numerical class. Breaking any one of them stops its use |
| I3 | each run reports which kernel (name and revision) ran which definition, and what was interpreted |

## S. Numbers at the session boundary

| gate | passes if |
|---|---|
| S1 | the f64 distribution leaves the session bit-identical to the runtime's |
| S2 | asking the existing f32 interface for an f64 model is refused, unless the caller explicitly asks to narrow |
| S3 | integers: keys at 2^53 and beyond, and the i64 limits, are compared exactly. Overflow is refused. Integer to real and real to real conversions behave as documented |

An undeclared numerical class reads as **unqualified**, never exact (LARQL's four classes: exact, certified, empirical, unqualified).

**Functional replacement.** A kernel swap keeps the definition id. A different mechanism that does the same job is a new definition, so a new
model id, with its origin recorded. The two can never be confused.

## Not attempted here

Metal, quantised operands, the server, shards, adapters, KV engines, capabilities, cycles, an optimiser, and replacing any neural mechanism.

## Order and stopping

B protocol, N, A, X, S and I, then B again in full. **If N fails, integration stops** and the result goes to the owner.

## Amendments

### Amendment 1 (2026-12-12, 19:12, before any gate was run; from the LARQL session's review). All of these tighten the gates.

- **B4/B5, known gap.** `vindex verify` and other commands read the index without the generation check. Each is tested with an index 5
  container, not assumed. Commands that only move or list files (publish, link, cache, list) get their own row: "handles the files without claiming
  to understand them" passes; "reports it as a valid model" does not. If 0.5.0 reports success, that is a finding about the version number, and
  the gate stays as it is.
- **B7.** The diff is against the commit the branch is based on at that moment, and its hash is recorded.
- **N4** gains a control: one dot product summed in descending order must fail N1. The order of every sum is part of the contract.
- **N6 (report):** the reference stepped against the reference in batch. They may differ from each other.
- **A3:** admission of hostile declarations (enormous dimensions, deep nesting, definitions that expand exponentially, very many operations) refuses
  with checked arithmetic. It never panics and never allocates what was declared.
- **X5** gains a test: fail at the last operation of the last layer, retry, and compare bits with a run that never failed.

### Amendment 2 (2026-12-12, 20:40). N has passed; no other gate has run.

- **Digest.** The LARQL session quotes the owner as confirming, for both agents: ordinary containers newly written by LARQL carry an optional
  `system_graph_sha256` under index version 4; absence is reported as incomplete coverage; a wrong one is refused and never repaired; version 5 must
  carry it. This closes the open conflict above and changes no gate. This branch still writes nothing new into ordinary containers.
- **B4** gains the writers of larql 0.5.0: none of them may turn an index 5 container into one that opens.
- **N**, limit to state beside the result: a miniature of 2 layers and 16 positions says nothing about paths that differ only at longer contexts or
  larger widths.
- **Vocabulary.** Ids with no text (`end`) are declared in the index. Every id the program takes is a token or a declared special id, once.

### Amendment 3 (2026-12-12, 22:26, after the owner's review)

Before they run: the suites, the container tests, the exact memory and the kernel controls. None of these loosens a gate.

- **Version 5 stays experimental.** `larql-program` stays a separate leaf crate during the experiment.
- **Out of this branch:** the missing version checks and the digest of ordinary containers. LARQL owns both.
- **I2** gains controls on the sorted lookup: keys out of order, a negative stored key, a negative key asked for, and keys whose difference overflows.
  In each the kernel must not run, and the result or refusal must be the interpreted definition's.
- **Continuation** is checked at every position of the longest sequence of 001's inputs. The first run used the shortest, 3 positions.
- **Reproducibility:** the final FR, F3 and exact-memory runs start from a fresh import, twice, and give the same container and the same trace bytes.
- **Failures are kept** in `results/failures.md`, each marked as a harness defect, a test defect or an execution defect.
