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
| 4 an acquired capability | one program the engine already runs; which one is for mid-training to say | native qlm | exact integers, refusals included | seconds |

**Order:** 2a, 1, 2b, 4, 3. The cheap miniature goes first because it can refute the claim in seconds. Stage 3 is the largest and comes last.
**Stop** a stage at its first unexplained difference. Record it before trying anything else.

## 1. Trained GPT-2

The miniature could not test: large values, real cancellation in sums, 12 heads, 50,257 tokens, long contexts. The program text is the same, with
other extents. Operands come from the container's stored form, converted by nothing. The 128-token prompt is there because attention sums grow with
the context, and a difference in summation order shows there first. Predicted: passes, with no change but sizes.

## 2. Rotary positions and grouped attention

**Predicted: no new operation.** The reasoning, from LARQL's reference arithmetic:

- Rotary: `x0 cos - x1 sin` on the two halves of a head. `slice`, `mul`, `sub`, `add` and `concat` say it.
- The sines and cosines come from a power and two trigonometric functions, which the vocabulary lacks. They depend only on the position, so a table of
  them is an operand. It is **derived** from the configuration, not read from the checkpoint. The container must say so, with the rule that made it.
- This costs something real: the table has a last row, so the program has a longest context, where the original has only a recommended one.
  If that is not acceptable, the alternative is two new functions of `map`, which needs your agreement.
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

Open until mid-training answers. The question that matters: does the program need a loop whose length depends on its input? The form has none. A
capability with a bounded number of steps fits as one step per input, with regions as its state. One without a bound does not, and the honest result
would then be "a capability is called from a program, not expressed as one". That is also how QLM treats it: an effect handled by the engine. No
second capability executor will be built here.
