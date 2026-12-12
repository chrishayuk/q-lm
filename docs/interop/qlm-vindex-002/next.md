# Next qualification: does the vocabulary stay general as models get more complex?

**Status:** proposal, 2026-12-12. Nothing here is built or run. It starts only when the open gates of `report.md` have closed.
Each stage names the smallest useful test, what would count against the form, and what it costs. Nothing needs downloading.
Costs are estimates from FR's measured rate, about 0.7 billion products a second on one thread.

| stage | smallest useful test | authority | gate | cost |
|---|---|---|---|---|
| 1 trained GPT-2 small | the pinned 13-token prompt of LARQL's `gpt2-interventions`, 4 random prompts of 8 tokens, then one of 128 | stepped `ReferenceBackend` on the local `gpt2.vindex3` | bit-identical logits, and the state after each layer | about 124 M products a token, so about 0.2 s; about 1 GB |
| 2a rotary and grouped attention, miniature | LARQL's `dense_f32_model` (a Llama layout, seeded weights) | the same, on its own container | the same, with every defect failing | seconds |
| 2b the same, trained | SmolLM2-135M, in the local cache: 9 query heads, 3 key and value heads, 30 layers | the same | the same, 4 prompts of 8 tokens | like stage 1 |
| 3 composed QLM | delivery's frozen `DEL1N` (`cb96be91...8846c`), one section at a time | native `next_log_probs` of the composed session, not only the parts | choices identical, 1e-12 | section by section |
| 4 an acquired capability | `arithmetic.abs_diff`, two nodes, at most 3 steps | native `Library.call` | exact integers, refusals included | seconds |

**Order:** 2a, 1, 2b, 4, 3. The cheap miniature goes first because it can refute the claim in seconds. Stage 3 is the largest and comes last.
**Stop** a stage at its first unexplained difference. Record it before trying anything else.

## 1. Trained GPT-2

The miniature could not test: large values, real cancellation in sums, 12 heads, 50,257 tokens, long contexts. The program text is the same, with
other extents. Operands come from the container's stored form, converted by nothing. The 128-token prompt is there because attention sums grow with
the context, and a difference in summation order shows there first. Predicted: passes, with no change but sizes.

## 2. Rotary positions and grouped attention

**Two functions and one operation are added: `map.sin`, `map.cos` and `pow`.** The owner approved them as general mathematics. A table of sines and cosines would
have given the program a last position that the original does not have. Prediction: nothing else is needed.

- Rotary: `x0 cos - x1 sin` on the two halves of a head, with the angle computed as the reference does: the frequency in f64 from `pow`, times the position, then sine
  and cosine in f64, then a cast to f32.
- **These functions come from the platform's mathematics library.** So do `exp`, `log` and `tanh`, already in use. Their last bit can differ between machines and
  compiler versions. Bit-identity is claimed only for the machine and toolchain named in the result. Elsewhere the class is empirical until measured.
- `pow` needs its error cases stated: a result that is not finite is refused, as elsewhere.
- A table stays available as a **kernel** for the rotary definition, within a declared bound of positions and with its own check.
- Existing definitions keep their ids, because none of their operations change. That is tested.
- Grouped attention: one more index letter in `contract`.
- RMS norms and the gated block use operations GPT-2 already used. SiLU is written with `exp`, `add` and `div`, in the reference's own order.

**What counts against the form:** a difference in bits that no ordering of existing operations removes, or a need for an operation that only
transformers use.

SmolLM2 stores BF16, which the form cannot store. The converter would widen it to f32, which is exact, and record that. If widening has to be refused,
that is a missing storage type and is reported as such.

## 3. The composed QLM model

`DEL1N` predicts with its whole composition, in this order: base, exact counts combined log-linearly, mask evidence, slots, spelling, numeric read.
The base and the exact counts are already represented separately.

| step | adds | expected difficulty |
|---|---|---|
| 3a | base and counts, weight 0.3, renormalised | low. Needs the sorted lookup for speed |
| 3b | mask evidence | low |
| 3c | slots | **unknown.** Its rules decide from values (questions, labels, pronouns). The form has no branches, so each rule must become a mask or a selection |
| 3d | spelling | **unknown.** It adds outputs beyond the 8,526 base entries, so the result may have an extent that only the run decides |
| left out | numeric read | its `read_policy` is scored by Python. There is no native authority to qualify against, and I will not create one |

3c and 3d are the real test of generality for QLM. Leaving out the last section means the result is **not** the delivered model, and must not be called that.
Delivery's `selfcontained/` traces are for checking only, never for fitting or choosing.

## 4. An acquired capability

**A limit is already known, before any run: the form cannot express most acquired programs.** Mid-training reports that the useful ones loop a number of
times set by an input's *value*. `multiply` adds repeatedly: 6 x 7 and 6 x 20 both take 13 steps. Even `max2` counts upwards. The form has no loop.

Three ways forward:

| way | consequence |
|---|---|
| a. unroll a bounded program | only for programs with a small fixed bound. `abs_diff` never exceeds 3 steps |
| b. call a capability from a program | the capability stays native and is named by its own id. An effect, not a definition. LARQL could not run it without QLM's executor |
| c. add a bounded loop to the form | the largest change possible to it: a step's cost would depend on values. One architecture needs it today, so it fails your rule for new operations unless argued as a general primitive |

**Proposed test of the dataflow form:** a, with `abs_diff` (stored in qlm's `curriculum001-library.json`), over a grid of pairs that includes equal values, both orders, zero and
the i64 limits. The unrolled program must follow the stored nodes: compare, jump, repeat. Writing it as `max - min` would give the same numbers and be a
*different mechanism*, so a new definition. Native integers have no largest value and the form's are i64: where they part, the form must refuse.

**Decided by the owner:** no loops in `larql-program`. b becomes a sibling form: the native program as a content-addressed object, designed in `../migration/unified.md`
section 2. The unrolled copy is a different definition, and is never reported as the acquired program having migrated.

**Confirmed as the first two programs** (the owner, through the mid-training session): `abs_diff`, then `multiply`, because it loops on a value and is right
only on part of its inputs. `abs_diff` is way a. `multiply` can be unrolled only for a first input below a stated bound, which is a narrower program with its own
identity. In general it needs way b. Native qlm stays the reference, and no second capability executor is built.

### The domain of a capability

Native `multiply(-3, 4)` gives 0. A faithful copy keeps that. The requirement (mid-training's draft, `qlm-archive/experiments/mid-math/DOMAINS.md`) is that each
acquired program carries input and output types, validated domain, preconditions, evidence, dependencies and resource bounds, checked at every call,
nested ones included. What the form can say today:

| needed | today |
|---|---|
| input types | one integer input for each step, from 0 up to a bound. Two inputs take two steps |
| output type | yes, derived at admission |
| dependencies | yes, by transitive definition id |
| resource bounds | the caller's budget for a step, not a bound the program declares |
| a bound on a **definition's** parameters | **no** |
| a relation between inputs, such as b > 0 | **no.** No operation means "refuse unless" |
| negative inputs | **no**, as a step's input. Only as operands or computed values |
| evidence | only as free text in `source` |

So a domain cannot be declared or enforced here yet. The parser refuses unknown fields, so adding these later needs a new form name, and an older reader will
refuse the container rather than ignore the domain. I will not add the fields before something checks them: a recorded domain that nobody enforces
reads as a guarantee. The natural place is a contract beside each definition, checked by the runtime at every call before a kernel is chosen. Changing a
domain would leave the definition's id alone and change the model's id.
