# QLM-VINDEX-001: protocol for E1 to E4 (frozen before implementation)

**Frozen:** 2026-12-12, window 09:56 to 15:56. Criteria below are not changed after results are seen. Any correction to
the protocol is added as a dated amendment, with the reason, and the original line stays.
**Owner's constraint:** VINDEX3 backward compatibility. Any proposal is additive: every existing container, reader and
qualified path keeps working unchanged.

## Artifact

An **experimental portable program** (`qlm-portable-experiment/0`). It is not a VINDEX3 container, and it says so in its
manifest. It holds: raw little-endian operand payloads addressed by SHA-256, a vocabulary, a declared program in a
bounded operation vocabulary, state regions, a numerical contract, and the source identities. Reals in the manifest are
decimal strings, as in QLM.

- The program is made of architecture-neutral operations. Named **definitions** group them (for example the HMM filter).
  A definition's body is its meaning; its name is only a label.
- Every operand is either used by the program or listed as carried, with a reason. Never both, never neither.

## Inputs (no evaluation data)

`tools/inputs.py`, fixed seed, one set for both models: 8 authored sentences, 24 random-token sequences (lengths 1 to
80), 8 constructed repetition sequences (one token x20, two alternating, cycles) that force exact score ties.

## Reference

Native qlm at `e955b97`, `Model::run` in full mode and `Model::intervene`. The portable interpreter has no qlm
dependency and runs with the checkpoint folder made unreadable to it.

## Gates

| gate | criterion |
|---|---|
| G1 operands | every payload's SHA-256 equals that of the source array's data; every source array is accounted for |
| G2 discrete choices | selected candidates and their order identical at every position (route; memory keys for F3) |
| G3 independent interpreter | max absolute difference <= 1e-12 at every stage: route weights, reads, role inputs, memory weights and output, state, logits, full-vocabulary log-probabilities |
| G4 interventions | slot, weight, route, memory value, memory key, decoder column (those the model has): target log-probability within 1e-11 of native replay |
| G5 native kernels (E2) | every stage bit-identical to native, same machine and build, one thread and several |
| G6 admission | every corruption and malformed program in the list below is refused, each for its own reason |
| G7 determinism | two runs of the interpreter give identical bytes |

**Controls that must fail G2 or G3** (if one passes, the gate is not discriminating and the experiment is invalid):
current word also a candidate; ties broken the other way (on the tie inputs); operands rounded to f32; recurrent state
not reset between sequences; another weighting rule.

**Corruptions that must be refused:** a flipped byte in each payload; truncated payload; missing payload; edited
manifest; edited vocabulary; unknown operation; unknown field; undeclared operand; unaccounted operand; carried operand
that is used; wrong shape; f32 operand used as f64 without an explicit conversion; unsupported format version.

## E2

The same program, run with definitions **lowered** to public qlm-block kernels. A lowering is keyed by the hash of the
definition's body, so an edited body no longer matches and is interpreted (or refused in strict mode). Calling the whole
model does not count. Required: the report lists which definitions ran on which kernel, and at least addressing,
selection and weighting, weighted read, HMM filter, projection, memory and readout are native.

## E3

`fblock-F3-100k-m2` under G1 to G7. Every operation it needs beyond FR's is recorded. If it needs a model-specific
operation, that is a negative result for the vocabulary. Constructed ties: equal route scores at the top-4 boundary
(repetition inputs) and equidistant memory keys (a synthetic memory, interpreter against `Memory::activate`).
Stretch target, named by the delivery session: `...coopFR-story-open-g3H2xLR`, the base under the delivery candidate.

## E4

FR, F3, GPT-2 and Mamba2 in one vocabulary. GPT-2 and Mamba2 are **descriptions only**: no weights are loaded and
nothing is executed. They must pass the same static admission (shapes, types, closure). Counted against generality: any
operation whose meaning differs between architectures, any operation used by one architecture alone, and any semantic the
vocabulary cannot state. On paper only: an acquired arithmetic capability, a bounded cycle, and the pre-training
session's two provisional transformations.

## Stopping

E2 and E3 proceed if E1 passes and E4 finds no operation whose meaning must change. Otherwise the cause is investigated
first. All experiments stop at 15:56.
