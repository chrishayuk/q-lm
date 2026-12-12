# Neural and explicit computation in one model, and migration between them

**Status:** design, 2026-12-12. Nothing here is built. It follows the owner's direction of tonight and starts after QLM-VINDEX-002 closes.
**Aim:** one model may hold neural operations, statistical operations, retrieval and acquired programs. A mechanism can be replaced by another, with
its lineage kept, its cost measured, and a way back.
**One-way rule:** migration research may use neural evidence. None of it enters QLM's learning: no activations, probes, layer choices, rules or scores.

## 1. Sibling forms, common contract

Forcing everything into tensor operations would lose what an acquired program is. So VINDEX3 would hold several program forms, and fix what they share.

| form | decides what runs | today |
|---|---|---|
| layer plan | the architecture | production, untouched |
| declared dataflow program | data dependencies | version 5, experimental |
| executable capability | values: compare, jump, repeat, refuse | QLM's `qlm-program`, not in VINDEX3 |
| composition | which of the above, over what | not designed. A dataflow program with invocations may be enough |

What every form must state, so that one can call another:

| contract | dataflow today | capability today | missing |
|---|---|---|---|
| typed inputs and outputs | shapes and types, proved at admission | integers and truth values, any size | one naming of types. i64 against unbounded integers |
| identity | transitive id of the meaning | content id of the canonical form | nothing. Each keeps its own rule, named beside the id |
| dependencies | derived | called ids | nothing |
| state | declared regions | none between calls | nothing |
| effects | none possible | none on the caller | stated as "pure", and checked |
| budget | the caller's, for a step | steps, work, bits, store, all the caller's | a declared upper bound |
| precision | type of every value, order, class | exact | nothing |
| refusal | an error that leaves state as it was | an error with a reason, never a value | the contract's outcomes (section 2) |
| domain | a bound on a step's input | none. Mid-training and the Rust session own the checked form | the shared contract, with its own id |

## 2. A capability as an object in the container

- **Stored** as QLM's own canonical bytes, unchanged, as a content-addressed object. Not translated and not "simplified". `abs_diff` stays subtract, compare, jump.
- **Identified** by QLM's id, which is recomputed on load by the code that owns that rule.
- **Described** beside it: types, domain, evidence, resource bounds. These never change its id. They do change the model's.
- **Run** by QLM's executor, behind a small interface that LARQL defines and an adapter implements: verify this object; run it on these integers within
  these bounds; return integers or a refusal. LARQL does not depend on QLM. Without the adapter, a container that needs one is **refused by name at open**.
- **Invoked** from a dataflow program by one new operation, `invoke`: the capability's id, integer inputs, declared output types, declared bounds.
  It is architecture-neutral: anything callable behind that contract fits.

**The shared contract** (`qlm-archive/experiments/engine-readiness-2026-12-12/DOMAIN-CONTRACT-DRAFT.md`) is approved by the owner, with amendments, and not implemented. QLM builds it first, after its
self-contained checkpoint, and nothing is built here until its shared cases exist. It has separate program, contract and evidence ids; independent bounds in
version 1; undefined cases kept out by the bounds; nested calls checked; one implementation of execution and enforcement. Its worked example gives the same id when
recomputed here from the written rule. What it means here:

- **Three identities, not one:** the program, its execution contract, and the model. My first version put the contract beside the definition without an id of its own. Now
  `invoke` names *both* the program's id and the contract's, and the receipt records the contract actually used. Changing a contract changes its own
  id and the model's, never the program's.
- **Its form:** one canonical JSON, owned by `qlm-program`. The container carries it as it is, the adapter enforces it, and LARQL does not write its own version. Version 1 has
  typed inputs with independent bounds, negatives included. Relations such as b > 0 come later, so a program that needs one is **unavailable** until then.
- **No record, no call.** Draft records exist (`qlm-archive/experiments/mid-math/domains/records-draft.json`). They are not used until the form is approved.

**Outcomes of a call,** as that contract names them: success, no contract, malformed call, outside domain, undefined, exhausted, failed. Only the first carries a value. **Declined** is not one of them: it is an answer the model's
selection can choose. A language model must still produce a distribution after all the others, and there the first version of this design was wrong. It allowed the program to name a *fallback value*. A made-up number would then pass for an answer:
for "( 3 minus 9 ) times 2" the right outcomes are -12 or unknown, never 12. So:

- `invoke` returns the outcome and, only on success, the value. Nothing downstream may read a value without its outcome.
- On any other outcome the capability **contributes nothing**. What may answer instead depends on the declared mode (below). The receipt counts each one, by kind.
- How a refused route weighs against other answers is a statistical question. It is mid-training's experiment, not part of this form.
- Another program may be tried only for the *same goal*.
- An outcome is not a probability. Whether a call was valid, and how confident the model is, stay separate. An integer too large for i64 is a refusal.

Unrolling `abs_diff` into tensor operations stays useful as a test of the dataflow form. It is a **different definition**, and is never reported as the acquired
program having migrated.

## 3. The smallest mixed model (M2, M3)

It tests composition, and claims nothing about migration.

- The GPT-2 miniature as it stands, plus one `invoke` of `abs_diff`. Its inputs are the numbers that two earlier tokens stand for, read from a small
  table. Its result selects one row of a second table, which is added to the logits.
- **Passes if:** (a) with the result row zero, every logit is bit-identical to GPT-2 alone; (b) the capability's answers are native QLM's, in both orders,
  equal inputs included; (c) on each non-success outcome the logits are bit-identical to GPT-2 alone, and the outcome is counted; (d) the trace shows the call, its id, inputs and steps; (e) a container with the
  capability altered, missing, or without an adapter is refused; (f) the model's id changes when the capability does, and GPT-2's definition ids do not.
- It is **augmentation**: the number is handed over by a table, not by the model's own state.

## 4. Substitution as an operation

Three kinds, never mixed:

| kind | definition | model id | evidence needed |
|---|---|---|---|
| physical optimisation | same | same | same bits, or a stated class |
| lossless rewrite | new | new, equivalence recorded | proof or bit-identity over a stated domain |
| architectural migration | new | new | behaviour kept or improved, on measures fixed beforehand |

A migration declares one of three modes. It is part of the program, so of the model's id:

| mode | when the capability gives no value | what may be claimed |
|---|---|---|
| augmentation | the original mechanism was never removed, and answers | nothing about migration |
| migration with fallback | a *named* fallback runs, as its own branch in the program | partial. The share of calls that fell back is always reported |
| **full substitution**, the target | the original is gone. Another valid route to the same goal, or decline | migration |

The danger is a fallback nobody declared: a hybrid that quietly uses the old mechanism when the new one refuses. Two guards. In full substitution the original's operands are
absent, so admission refuses any program that still reads them. Elsewhere the receipt records, for every step, which branch ran and why. Each result reports the neural
computation still needed, how often the fallback ran, and accuracy **with and without** the steps that fell back.

This needs a branch on an outcome, which the dataflow form does not have. Evaluating both and choosing by weight would not do: the fallback would run every time, and nothing
would have been saved. How to express it is open, and is decided with `invoke`, not before.

Steps of a substitution, and what already exists:

1. **Name the boundary:** the values a mechanism reads and the values it gives. Definitions already have exactly that. A mechanism spread over parts of several
   definitions needs a lossless rewrite first, qualified alone, that gathers it into one.
2. **Check the fit:** same input and output types. Admission does this.
3. **Reconnect:** callers call the new definition. Their ids change, all the way up. That is correct.
4. **Remove what is dead.** Admission already refuses a definition nobody calls and an operand nobody reads. So the operands a migration frees are *derived*, and
   cannot be claimed while anything still uses them.
5. **Record lineage:** parent model id, kind, definition replaced, replacement and its source, who chose it and on what evidence, qualification report.
6. **Reverse:** the parent is untouched and named. Going back is opening it. A smaller child cannot rebuild its parent alone, and must not claim to.

**When are two components exchangeable?** Equal shapes are not enough, for QLM parts or neural ones. What a component would have to declare, for delivery's registry and for VINDEX3
to agree on, with neither depending on the other:

| declaration | available today |
|---|---|
| meaning of its inputs and outputs, not only shapes | types and shapes; meaning only as a definition id |
| state and operands it needs | derived, for a declared program |
| its definition, and its dependencies | yes, by id |
| **what it was fitted against:** the id of the model up to that point | **no field in QLM checkpoints.** Only `sections_base` and source files |
| numerical class and domain | class in the program; domain by the contract, once approved |
| evidence | a separate record, by the contract's pattern |

"Fitted against" matters most. It is what a swap breaks while everything still loads.

**Two measures, always both:** behaviour (absolute loss against the original, and the recovered share) and computation really removed (products per token, operands
and bytes freed, and the neural dependencies that remain). Replacing a function without removing its computation is reported as exactly that.

## 5. LQL, later

No syntax is proposed for release. Each verb the owner sketched needs a fact the container must hold first:

| verb | needs | have it? |
|---|---|---|
| `DESCRIBE COMPUTATION`, `DEPENDENCIES OF` | definitions, ids, reach of each operand | yes, for version 5 |
| `TRACE COMPUTATION` | named values of a run | yes, where `observe` names them |
| `CREATE MODEL ... FROM`, `REPLACE COMPUTATION ... WITH CAPABILITY` | a boundary, a capability object, lineage | no |
| `VERIFY MODEL`, `COMPARE MODELS ... ON` | a named qualification set and its recorded result | no |
| `DIFF MODELS` | definitions compared by id | easy: equal ids are equal meaning |
| `COMPACT MODEL` | unread operands | derived at admission |

A name such as `arithmetic` would have to be bound by evidence, by a person. A model does not come with that label.

## 6. Order

1. Close QLM-VINDEX-002.
2. `next.md` stages 1 to 3: the vocabulary on real transformers.
3. The capability object and `invoke`, with `abs_diff`, then the smallest mixed model. They need your approval, as one new operation and one new object.
4. The induction hybrid (`hybrid.md`): substitution where the original is the standard.
5. Arithmetic (`math-migrate.md`): substitution where correctness is the standard.

4 comes before 5 because its mechanism is already located, and it tests the substitution steps without also depending on finding one.
Not now: a planner, an optimiser, automatic discovery of boundaries, any change to the layer plan or to production LQL.
