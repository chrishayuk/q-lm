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
| refusal | an error that leaves state as it was | an error with a reason, never a value | what the calling model does next (section 2) |
| domain | a bound on a step's input | none. Mid-training and the Rust session own the checked form | the shared domain expression |

## 2. A capability as an object in the container

- **Stored** as QLM's own canonical bytes, unchanged, as a content-addressed object. Not translated and not "simplified". `abs_diff` stays subtract, compare, jump.
- **Identified** by QLM's id, which is recomputed on load by the code that owns that rule.
- **Described** beside it: types, domain, evidence, resource bounds. These never change its id. They do change the model's.
- **Run** by QLM's executor, behind a small interface that LARQL defines and an adapter implements: verify this object; run it on these integers within
  these bounds; return integers or a refusal. LARQL does not depend on QLM. Without the adapter, a container that needs one is **refused by name at open**.
- **Invoked** from a dataflow program by one new operation, `invoke`: the capability's id, integer inputs, declared output types, declared bounds.
  It is architecture-neutral: anything callable behind that contract fits.

**The shared domain form is proposed, not approved** (the Rust session's, for the owner to review). One canonical JSON form, owned by `qlm-program`: inclusive
bounds for each input, negatives included, and relations between two inputs, or an input and a constant. It is checked at execution, nested programs included, and a
refusal names the program and the failed condition. It fits this design without change: the container carries that JSON as it is, the adapter enforces
it, and LARQL does not write its own version. `invoke` would always require a domain, so a program with no record is refused. Draft records exist
(`qlm-archive/experiments/mid-math/domains/records-draft.json`, `abs_diff` on all pairs in 0..200 and in -40..40). They are not used until the form is approved.

**Refusal must be declared, not improvised.** A capability may refuse at run time, and a language model must still produce a distribution. Two choices: the whole
step is refused, or the program names a fallback value and the receipt counts each use. No silent default. An integer too large for i64 is a refusal.

Unrolling `abs_diff` into tensor operations stays useful as a test of the dataflow form. It is a **different definition**, and is never reported as the acquired
program having migrated.

## 3. The smallest mixed model (M2, M3)

It tests composition, and claims nothing about migration.

- The GPT-2 miniature as it stands, plus one `invoke` of `abs_diff`. Its inputs are the numbers that two earlier tokens stand for, read from a small
  table. Its result selects one row of a second table, which is added to the logits.
- **Passes if:** (a) with the result row zero, every logit is bit-identical to GPT-2 alone; (b) the capability's answers are native QLM's, in both orders,
  equal inputs included; (c) a refusal follows the declared path and is counted; (d) the trace shows the call, its id, inputs and steps; (e) a container with the
  capability altered, missing, or without an adapter is refused; (f) the model's id changes when the capability does, and GPT-2's definition ids do not.
- It is **augmentation**: the number is handed over by a table, not by the model's own state.

## 4. Substitution as an operation

Three kinds, never mixed:

| kind | definition | model id | evidence needed |
|---|---|---|---|
| physical optimisation | same | same | same bits, or a stated class |
| lossless rewrite | new | new, equivalence recorded | proof or bit-identity over a stated domain |
| architectural migration | new | new | behaviour kept or improved, on measures fixed beforehand |

Steps of a substitution, and what already exists:

1. **Name the boundary:** the values a mechanism reads and the values it gives. Definitions already have exactly that. A mechanism spread over parts of several
   definitions needs a lossless rewrite first, qualified alone, that gathers it into one.
2. **Check the fit:** same input and output types. Admission does this.
3. **Reconnect:** callers call the new definition. Their ids change, all the way up. That is correct.
4. **Remove what is dead.** Admission already refuses a definition nobody calls and an operand nobody reads. So the operands a migration frees are *derived*, and
   cannot be claimed while anything still uses them.
5. **Record lineage:** parent model id, kind, definition replaced, replacement and its source, who chose it and on what evidence, qualification report.
6. **Reverse:** the parent is untouched and named. Going back is opening it. A smaller child cannot rebuild its parent alone, and must not claim to.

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
