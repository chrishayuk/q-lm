# QLM-VINDEX-002: first review

**Question.** Can one additive VINDEX3 form execute both a transformer and QLM through LARQL, without changing anything that exists?

**Answer.** Yes, for what was tested. A GPT-2 miniature, two QLM models (FR, F3) and the delivery model's exact memory run from the same kind of container, through the same
small runtime, with the same vocabulary of operations. GPT-2 is bit-identical to LARQL's own reference. FR and F3 are within 3e-14 of native
QLM at every observed stage and byte-identical to 001's interpreter. Ordinary containers and their execution did not change.
QLM's exact memory, 5.6 million rows, is bit-identical to native.

**Recommendation.** Do not widen the production specification yet. Keep version 5 reserved and experimental. Section 9 gives the conditions.

**Every gate has closed** (2026-12-13, 04:08). Nothing is merged or pushed. LARQL branch `research/declared-program`, head `0559fabdf`, on `74cd7e49c`. Protocol: `protocol.md`, with 3 amendments, each
written before the gates it affects.

## 1. Results against the protocol

| gate | result | evidence |
|---|---|---|
| B1 container bytes | pass | 106 files from 16 containers, none different; the changed-byte control is noticed |
| B2 execution | pass | 92 executions on the reference and production backends, stepped, resumed and in batch; no bit differs; control noticed |
| B3 LARQL's suites | pass, after one fix | 5 crates, 13,507 tests, 0 failed (`results/b3.txt`). First run: one `larql-cli` failure, the branch's. It did not regenerate LARQL's list of commands. Regenerated, rerun clean. Lint and formatting pass |
| B4 old readers | **partial** | no released command accepts the container as a model, changes it, or writes one from it. Several refuse without naming the version (section 2) |
| B5 new reader | pass | base and branch gave the same text for all 42 commands. Only `larql vindex3 program` opens the form |
| B6 pairings | pass | 9 pairings of index and graph versions, each refused or opened as declared |
| B7 frozen code | pass | no change in the frozen paths. 8 existing source files gain 24 lines and lose none, and 2 generated files list the new command (section 8) |
| N1 GPT-2 | **pass** | 17,472 values bit-identical: logits, and the state after each attention and layer |
| N3 N4 | pass | 17th position refused by both; all 6 defects fail, including one sum taken in descending order (141 of 768 values, at most 3e-8) |
| N5 N6 | report | production differs from the reference in 6,807 values, at most 6e-8. Reference batch and stepped: same bits |
| A1 | pass | FR opened, described and verified by LARQL with the checkpoint and 001's artifact made unreadable |
| A2 | pass | 39 corruptions of FR, 32 of F3 and 39 of the exact memory refused, each for its own reason |
| A3 | pass | enormous shapes, nesting, exponential definitions, long programs: refused, no panic, nothing declared is allocated |
| X1 | pass | FR, F3: 968 positions each, every choice identical; largest difference 1.8e-14 and 2.8e-14; 420 and 390 counterfactuals within 2.8e-13 (bound 1e-11) |
| X2 | pass | the same bytes as 001's interpreter, and the same counterfactual answers |
| X3 exact memory | pass | 401 positions, 3,418,926 probabilities and every row found: **bit-identical to native**. Imported twice: same container, same bytes |
| X4 | pass | 4 controls each for FR and F3, 3 for the exact memory, all fail as they must |
| X5 | pass | a failure at the last statement, at a region's limit, or part way through a prompt leaves the state as it was; the retry has the same bits |
| I1 I2 I3 | pass | ids are transitive; each of the conditions stops a kernel; the receipt says what ran |
| S1 S2 S3 | pass | section 5 |

**The order was kept.** N passed (19:58) before any container code existed.

**Predictions.** N1 passed. No operation was added. The interpreter needed real f32 values and the f64-to-f32 cast, and nothing else. All three held.

**What the GPT-2 result does not show.** It has 2 layers, 16 positions and seeded random weights. It says nothing about paths that differ only at
longer contexts or larger widths, about speed, or about other transformer features (rotary positions, grouped attention, experts, quantised operands).

## 2. Compatibility

How existing behaviour is protected: `ContainerGeneration` still reads versions 3 and 4 only. The new form has new entry points beside the old
ones. An existing surface gains the form only when someone writes code for it.

| reader | ordinary container | version 5 container |
|---|---|---|
| larql 0.5.0 | unchanged | refused; nothing written from it |
| vindex 0.8.0 | unchanged | refused, but as a parse error, not by version |
| branch, existing commands | same bytes, same bits | refused, as at base |
| branch, `vindex3 program` | refused by version | opened |

The full table is `results/surfaces.md`. Three findings:

1. **The version number alone does not protect.** `vindex verify`, `vindex precision`, `vindex represent`, `vindex3 represent` and
   `vindex3 references --declare` never read the version, in 0.5.0 and at base. They refuse only because the new index has another layout and does not
   parse. That layout is therefore part of the safety, and is tested. A version check in those five is worth adding whatever happens here.
2. `larql link` registers a version 5 container without opening it. `larql list` then shows the version error beside its name. That is "handles the
   files without claiming to understand them".
3. No writer of 0.5.0 made a container that opens. `convert quantize fp4` left an empty temporary folder, on ordinary containers too.

Not tested: the server built from the branch (0.5.0's refuses with the version), Python bindings, the remote hydrator, and publishing for real.

**Digest.** Version 5 must carry the digest of its graph. This branch writes nothing new into ordinary containers.

## 3. Non-QLM parity

GPT-2 uses learned positions, norms with bias, scaled dot-product attention over a growing key and value region, and a GELU block. Each is written
in the operations 001 already had for QLM. The reference normalises in f64 inside an f32 model, and the program says so with two casts. Removing
those casts is one of the controls, and it fails. One global precision field could not have described this model.

## 4. FR through LARQL

`declared_program import` carried the program and every operand byte over unchanged: 17 operands, one of them (`a_map`) carried and unread, 8
definitions, 3 regions. There is no FR operator, no layer and no residual stream in it. 968 positions take 2.5 s on one thread.
A continuation names the model by the digest of its index, and another model refuses it. Saved and resumed at each of the 82 positions of the longest
sequence, FR and F3 gave the same bits for every later score. Imported a second time, each gave the same container and the same output bytes.

## 5. Precision at the session

- `ProgramSession` returns `Scores::F64` or `Scores::F32`: the type the program computed, with its bits. Checked on every position of FR and F3.
- The existing `LogitsSession` trait, sampler and generator are untouched. An f32 program runs behind them through `F32Session::lossless`.
- An f64 program is refused there. `F32Session::narrowing` rounds, and has to be asked for by name.
- The control: scores 1 and 1 + 1e-12. The f64 path picks the second. Rounded first, the tie goes to the wrong token.
- The new chooser has a greedy rule and a seeded draw, in f64. Greedy ties go to the lowest id. **The existing f32 sampler gives ties to the
  highest id.** That is a real difference between the two paths, and it is tested and written down.
- Integers stay i64. Keys at 2^53 + 1 and the i64 limits compare exactly, and overflow is refused. There is no conversion from a real to an integer.

## 6. Kernel identity and substitution

A kernel names the definition it implements by a transitive id: each call inside is replaced by the id of what it calls, so a change at any depth gives a
new id, and names do not matter. 001's ids were not transitive. Its results stand, because the one definition affected was always interpreted.

A kernel runs only if the definition id matches, its class is at least what the caller asks, and its own conditions hold for these operands. Otherwise
the definition is interpreted and the receipt says why. Two kernels for one definition are refused. Looking at, or replacing, a value inside a
definition forces interpretation.

**A gap found in 001's kernel.** Its sorted lookup checked that keys are sorted. The definition also subtracts keys, and refuses an overflow, which the
kernel would have answered. The conditions were "sorted", and needed to be "sorted, and not negative". No result of 001 is affected: its keys are
packed token ids. The lesson is that conditions must cover what the definition refuses, not only what it returns.

Measured through LARQL: the kernel answered all 1,604 lookups, the output bytes are those of interpreting, and the run took 4.7 s instead of 75 s (single runs on a shared
machine). With two rows of one table exchanged, it stood aside for that table only (401 lookups) and served the other three (1,203), and every bit was still right. On 12 small
tables it ran on the 7 where it is valid, and not on the 5 where it is not: unsorted, reversed, negative stored key, negative asked key, overflowing difference. Each time
the answer, or the refusal, was the definition's.

A different mechanism that does the same job is not a kernel. It is a new definition, so a new model id, with its origin recorded.

## 7. Computational database: what the programs already allow

A study, nothing built beyond the lookup.

| opportunity | evidence | worth doing? |
|---|---|---|
| exact physical alternatives | the lookup: 240 s interpreted, 9 s on a binary search in 001, same bits | yes, for definitions that scan what could be indexed |
| operand-aware lowering | the choice depends on facts about the operands, not the definition | needs the conditions above, checked once per table |
| reusable definitions | FR and F3 share `readout`, `weighted_read` and `log_softmax` by id, though written in two programs. The exact memory and GPT-2 share none | one kernel serves every model with that id. Little sharing across families |
| shared operands | FR stores `h1_p` and `k4_p`, the same 64 KiB, twice in its segment. 001 stored it once, by content | small here. Content addressing of operands would recover it |
| dependency-aware execution | 001 derived 529 (operand, stage) pairs as out of reach from the program alone, and none moved | yes: says what an edit can affect before running anything |
| incremental execution | FR's readout is 193 x 8,526 products of each step, against 257 x 257 for its filter. Caching earlier words would save almost nothing | not for FR. GPT-2's growing region already is the incremental form |
| inspection by named value | 810 counterfactuals used only names | already there |

The lookup is the one clear win, because its meaning (compare every key) and its best execution (an index) differ most. Dense products gain only from
faster arithmetic, and that changes bits: those kernels would be *certified* or *empirical*, never *exact*.

## 8. Complexity and maintenance

| part | lines | tests |
|---|---|---|
| `larql-program`: form, admission, identity, runtime, kernels, continuation | about 2,460 | about 880 |
| `larql-vindex::format::program`: the container | about 730 | about 370 |
| `larql-inference::program`: session and chooser | about 400 | about 240 |
| `larql vindex3 program`: three verbs | about 120 | none of its own |
| existing files | 24 added, 0 removed, in 8 source files; 1 name in 2 generated files | none changed |

`larql-program` depends on serde, serde_json and sha2. 25 operations, no control flow, no recursion, no gradients. The lasting costs:

- **The vocabulary is a promise.** Each operation fixes an order of summation, a rounding and an error. Every later executor must match it.
- A second sampling path, with another tie rule.
- A second reader for index and graph, kept apart on purpose.
- LARQL will ask why this is a crate and not a module. It is a leaf so that the experiment could not touch anything. That has to be settled before
  any merge is proposed.

## 9. Recommendation

The form is general enough to continue, and additive enough to be safe. It is not ready to be a promise to anyone else. Before widening the
specification:

1. A transformer with **trained weights**, realistic context and width, and rotary positions or grouped attention. If that needs a
   transformer-specific operation, the claim of generality weakens.
2. A version check in the five commands of section 2.
3. A measured speed target. The interpreter is a reference, not something to serve from.
4. Crate or module, decided with LARQL.

**A known limit:** there are no loops. Most programs QLM acquires repeat a number of times set by an input's value, so they cannot be declared in this
form, only called from it or, when short, unrolled (`next.md`, stage 4).

**Unsupported, and refused by name or absent:** Metal; quantised operands; the server; shards and remote hydration; adapters and patches; KV engines;
capabilities and cycles; more than one component; a program beside a layer plan; text encoding beyond whole words; a limit on growing state unless
the program declares one; top-k, top-p and repetition penalties on f64 scores (there is no field for them, so they cannot be ignored silently).

## 10. Your decisions, 2026-12-12

1. Version 5 stays experimental. No merge and no change to the production specification.
2. `larql-program` stays a separate leaf crate during the experiment.
3. Version 5 requires the digest. The optional digest in ordinary containers is LARQL's to qualify, outside this branch (their draft #944).
4. The missing version checks are LARQL's, as a separate change. They have taken them.
5. Next: `next.md` (a staged test of generality) and `hybrid.md` (a design only, for the first neural to non-neural substitution).
6. `next.md` and `hybrid.md` are approved in principle, in order: a Llama-style miniature, trained GPT-2 small, SmolLM2-135M, the acquired `abs_diff`,
   then composed QLM sections. Criteria are frozen before each run. General numeric operations may be added; operations for one model family may not.
7. No general loops in `larql-program`. An acquired capability is a sibling form, invoked by a program, and there is no second capability executor.
   The contract between them is approved and is built in QLM first. Nothing of it is implemented here.
8. The hybrid experiment follows trained GPT-2 parity. Replacing neural arithmetic is a design only (`../migration/`).
