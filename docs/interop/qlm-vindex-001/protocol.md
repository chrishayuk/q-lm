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

## Amendment 1 (2026-12-12, committed 10:51), written before the stretch target was implemented or run

E1 and E3 have passed on FR and F3 (`results/`). The stretch target has what neither model has: value tables, a second
head, contextual values from a first pass, and story memory across sentences (counts, two sparse tables, a class-wise
redistribution, a sentence-opening term). From reading native's source, the **prediction** is that it needs exactly three
additions and no model-specific operation:

| addition | why |
|---|---|
| `group` (sum or max by integer key) | counts, sparse-table products, class-wise log-sum-exp |
| `clear` (a region back to its initial value) | a sentence ends inside the stream; the story continues |
| an entry that accepts one given input id | END is executed differently from a word; every body stays straight-line |

If anything else is needed, it is reported as a failed prediction. Programs that do not use the additions must keep
their ids (FR, F3, GPT-2, Mamba2), which is also a test of additive evolution of the form.

- **Inputs:** `tools/story_inputs.py`, constructed stories only (authored sentences in several orders, random words,
  repetitions, empty sentences). No evaluation text.
- **Reference:** native `StorySession` (logits, readout input, corrected log-probabilities) and `Model::run` (routes, reads).
- **Gates:** G1, G2, G3, G6 (payload and manifest corruptions), G7 unchanged. G1 here includes a conversion: the checkpoint
  stores integer arrays (classes, table indices) as f64 and tables as row offsets. They become i64 and one row index per
  entry. The exporter must rebuild the source array from the converted one and match its SHA-256.
- **G4 does not apply:** native refuses interventions on models with more than one read, so there is no authority.
- **G5 is partial:** block definitions shared with FR should match the same kernels by id. Story definitions have no public
  kernel with that boundary and are interpreted. Reported, not gated.
- **Controls that must fail:** the opening term applied to every position; sentence state not cleared at END; the two
  heads' routes exchanged; class redistribution left out.

## Record of deviations (added at the end, 2026-12-12)

- Thread counts for G5 were 1 and 2. A first run asking for 4 was not admitted by the shared resource budget.
- Added without a frozen gate, and reported as such: continuation, dependency sets, atomic steps, a limit on append regions.
- `results/` is from the final code. Earlier runs, before the last changes, gave the same verdicts.
- The candidate base's and the exact memory's recorders each failed to compile once; their first completed runs are the ones reported.
- The final G6 text for an f32 operand was corrected after its first run: the refusal was right, but my expected message was wrong.
- The stretch target's f32 control was not run. Its four controls are those of amendment 1.

## Amendment 2 (2026-12-12, time is this commit's), written before implementation

**Target:** the base model of the delivery candidate, `del1-nr7-em` (`cb96be91147a…`), loaded with native's
`Model::from_checkpoint_base_only`. Beyond the previous target it has a read over the last three sentences (contextual query,
distance preference, one value map per distance), a rank-32 bilinear interaction block, and a refitted readout.
**Not covered:** the composition layers of the same checkpoint (exact memory, mixture, slots, spelling, numeric read, read
policy). Their arrays are listed in the artifact's source record as not exported, with that reason. This is not the delivered system.

- **Prediction: no new operation.** Candidates come from one append region of story words and one of their sentence numbers; `bucket`
  and `select` choose the window. If an operation has to be added, the prediction failed and the report says so.
- **Inputs, reference, gates:** as in amendment 1 (`StorySession`; G1, G2, G3, G6, G7). Story-read weights are not compared on their
  own, because native does not expose the position's query; they are covered through the state and everything after it.
- **Controls that must fail:** a window of two sentences; the distance maps in reverse order; the interaction block left out; the
  original readout in place of the refitted one.

## Amendment 3 (2026-12-12, time is this commit's), written before implementation

**Target:** the exact-context memory of `del1-nr7-em`, on its own: an order-5 interpolated Kneser-Ney model, 5.6 million rows, integer
keys. It has no state vector, no softmax and no dense stage, so it is unlike every program so far. This is the memory alone, not its
mixture with the base model.

- **Prediction: no new operation**, only `cast` used for the first time. A sorted-key lookup can be *stated* as a comparison with every row.
  That is slow, and it is the point: the body says what is meant, and a binary search would be a kernel for the same definition.
  If it can be stated but not run on these tables in reasonable time, that is reported as a limit.
- **Reference:** native `ExactMemory::dist` and the rows its `tables` give for each context length.
- **Inputs:** `tools/exact_inputs.py`: the authored stories, two random ones and the empty ones. Each stream starts with no history.
- **Gates:** G1 (with u64 and u32 as i64, converted exactly), G2 (rows found, at every context length), G3 (the distribution, 1e-12), G7.
- **Controls that must fail:** key tokens packed in the other order; contexts without rows treated as zero mass; discount 0.7.
