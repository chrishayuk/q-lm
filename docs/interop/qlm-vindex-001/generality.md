# E4: one vocabulary for five programs

*Later in the window two more programs ran in the same vocabulary with nothing added: the delivery candidate's base model (27 operations) and
its exact-context memory (17, including the first use of `cast`, and no dense stage at all). The tables below are the original five.*

FR, F3 and the delivery base were **executed** and matched native QLM. GPT-2 small and one Mamba2 layout are
**descriptions**: they pass static admission (names, shapes, types, state, operand closure) and were never run, so nothing
here is evidence that their numbers would be right.

## The smallest vocabulary that covers them

| kind | operations | why it is needed |
|---|---|---|
| values | `const`, `take`, `slice`, `reshape`, `concat` | tables, layouts |
| arithmetic | `add` `sub` `mul` `div` `max` `min`; `contract` (named indices); `map` {neg, exp, log, square, sqrt, tanh, softplus}; `reduce` {sum, max} | every dense stage of all five |
| addressing | `select` (filter, optional count, tie rule), `bucket`, `length`, `range` | candidates are chosen, and the choice is part of the result |
| grouping | `group` {sum, max} | counts, sparse tables, class-wise normalisation |
| state | `read`, `write`, `append`, `clear` on declared regions | what survives a step |
| structure | `call` of a pure definition; entries `begin`, `step`, or for one given input | grouping and conditional execution at the entry |
| dtype | `cast` | in the form, used by none of the five; kept because mixing dtypes is refused |

Use by program (32 distinct operations counting each `map`, `reduce` and `group` function; `cast` not counted):

| | FR | F3 | delivery base | GPT-2 | Mamba2 |
|---|---|---|---|---|---|
| distinct operations | 21 | 21 | 26 | 20 | 19 |
| definitions | 8 | 7 | 14 | 5 | 4 |
| state regions | 3 | 1 | 9 | 13 | 48 |

- **In all five:** add, call, concat, const, contract, div, map.exp, read, reduce.sum, reshape, take.
- **Only in QLM programs:** bucket, range, select, map.log, group, clear, min. **Only in the two others:** slice, map.sqrt,
  map.tanh, map.softplus.
- **Used by one program alone:** group, clear, min (delivery base); map.tanh (GPT-2); map.softplus (Mamba2). Each is an
  ordinary mathematical operation, but by the protocol this counts against generality: one user is not evidence of reuse.
- **Definitions:** the delivery base reuses seven of FR's eight by content id, and their native kernels with them. F3 shares
  three with both. QLM and the two other architectures share **none**, not even softmax: GPT-2's normalises every head over all
  positions, and QLM's follows an explicit selection. The common ground is the operations, not the definitions.

## What the exercise found

1. **Describing other architectures found errors that QLM alone had hidden**, all before the first build: no elementwise
   maximum (Mamba2 clamps dt); softplus needs its numerical form named; begin and end tokens had been mandatory.
2. **Two append regions cannot be proved equally long.** GPT-2's keys and values had to become one region whose row holds both.
   Admission refused the first version. Honest, but a real restriction.
3. **The prediction for the delivery base held.** Reading its source predicted three additions (`group`, `clear`, an entry for
   one input), and it needed exactly those. Programs that do not use them kept their ids and bytes.
4. **Review found a fourth addition:** a declared limit on an append region. GPT-2's context length was only implied by a table
   lookup. It was not in my prediction, because I had looked at what computes and not at what must be refused.
5. **Conditional execution at the entry was enough** for a sentence boundary. A branch inside a body has not been needed yet.

## Counterexamples: what this form does not cover

| case | why | consequence |
|---|---|---|
| acquired programs (`qlm-program`) | loops, data-dependent termination, exact integers of any length, calls by id, work limits | carry them as a verified payload and run them with `qlm-program`. Do not re-express them |
| the bounded cycle | a beam over typed graph nodes, proposals, commit and discard of regions | a second declared kind: driver configuration, operator ids, budgets |
| typed working graph | nodes and edges with provenance; a region here is only a tensor | same |
| mixture of experts | selects which operands to use; expressible by `take` on a stacked table, but that hides residency | not tested |
| sampling | random state is not declared | outside the program, as in LARQL's session today |
| batches, several sequences | one sequence at a time | an executor's concern |
| inputs beyond a token id | DEL2, the delivery session's generation configuration, needs each token's origin (observed or generated) to decide what is admitted to memory | an entry takes one integer today; it would need typed extra inputs |

**The two provisional pre-training transformations** (on paper, per the protocol). The bilinear one, `C[(A·u) ⊙ (B·r)]`, is three
`contract`, one `mul` and an `add`. For the feature map `F(u, reads)·A`, the final product is one `contract`; whether `F` fits
depends on its features. Products and concatenations of named quantities do. Neither is imported as a target.

## The existing layer plan beside a more general form

| option | what it means | backward compatibility | verdict |
|---|---|---|---|
| A. one generic form; layer plans translated to it | every model re-expressed | existing containers must be re-qualified | reject: breaks the owner's constraint |
| B. program embedded in the layer plan as one operator | "FR" as an opaque layer | keeps the schema | reject: opaque, and excluded by the brief |
| C. **two sibling forms**, chosen per component | layer plan unchanged; program for what is not layered | existing containers, bytes and code path unchanged | **recommended** |
| D. C, plus a derived view of a layer plan as definitions | a layer gets a content id; today's executor is its qualified kernel | nothing stored changes | possible later; only if DIFF or cross-architecture analysis needs it |

What supports C over A is measured: matching a definition's id to a kernel gave bit-identical results for FR and F3. It also
showed the limit. In the delivery base, a kernel boundary that splits one accumulation in two changed the last bits.
So a layer plan could be *described* as a program, but its bits would be preserved only by keeping today's executor whole.

## Limits of the two descriptions

The LARQL session read both. It found no wrong step in Mamba2 against `exec/mamba2.rs`, with four limits: one group only; the
window is stored as [K, CD] where LARQL's is [CD, K]; no upper bound on dt, which is right only when declared unbounded; and eps
fixed at 1e-5. The state write multiplies in another order, so f32 bits would differ. It checked GPT-2 against the public
layout, not line by line against its executor.
