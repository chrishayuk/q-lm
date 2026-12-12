# NEURAL-MATH-MIGRATE-001: replace neural arithmetic by an acquired program

**Status:** design only, 2026-12-12. No target model is chosen, and no mechanism has been located.
**Question.** Can arithmetic that a trained model performs inside itself be switched off, and done instead by a program QLM acquired independently, so that the
model becomes more accurate and the old mechanism is no longer used?

Success is being **right**, not agreeing with the original. Where the original is wrong and the hybrid right, that is the point.

## What makes it a substitution and not a calculator

| | operands come from | original mechanism | result goes |
|---|---|---|---|
| external tool | text the model writes | still there | into the text |
| augmentation | the prompt, parsed by us | still there | added to the output |
| **substitution** | the model's own state at the boundary | **disabled** | back into that state |
| migration | the same | **removed**, and its operands with it | the same |

## Which acquired programs are good enough

From qlm's library of 42. This limits the claim, so it comes first.

| program | is it acquired computation? | limits |
|---|---|---|
| `arithmetic.add` | **hardly.** One node that calls the engine's supplied addition | exact on integers |
| `arithmetic.abs_diff` | yes, two nodes with a jump | tested natively on one pair so far tonight; at most 3 steps by reading |
| `arithmetic.multiply` | yes, repeated addition with a loop | wrong on negatives; steps follow the first input's value |
| `arithmetic.quotient`, `remainder` | yes, with loops, by their form | domains not recorded |

So addition is the easiest to find in a neural model, and the weakest evidence for "independently *acquired*". The claim should rest on **multiplication** on
non-negative inputs, with addition as the rehearsal. No program is used outside a recorded, tested domain; those records do not exist yet (mid-training, Rust session).

## Stages and gates

| stage | passes if | stops if |
|---|---|---|
| M0 a task worth replacing | on the chosen model, held-out accuracy is well above chance and well below 1 | near 1: nothing to gain. Near chance: nothing to replace |
| M1 locate | disabling a named set of components costs arithmetic at least 3 times more, in bits, than it costs ordinary text | no such set. Then arithmetic is spread out, and that is the result |
| M2 decode | both operands and the operation are read from the state **before** the located set with at least 99% accuracy on unseen pairs | below 99%: the reader would set the ceiling, not the program |
| M3 substitute | with the set disabled, the program's result written back drives the answer | see controls |
| M4 improve | accuracy on unseen problems above the original, 95% interval above zero; larger operands reported apart; ordinary text within 0.02 bits | |
| M5 remove | operands freed, derived by admission, above zero; products per token fall | replaced in function only: report it so |

Thresholds are proposals, to be fixed before each stage runs.

## The weak point: reading in and writing back

Two pieces stand between the model and the program: one turns state into integers, one turns the integer into state. Both are fitted on the neural model, so both
are **neural-derived**, and belong to the hybrid, never to QLM. They are also where the experiment could fool us. A reader could compute the answer itself. A writer
could simply force the output. Controls:

1. **Change the program.** With subtraction in place of multiplication, the model must give the *difference*. If it still gives the product, the program is not in use.
2. **Change one operand** after reading. The answer must follow the program's new result.
3. **Reader alone:** can the answer be read from the state *after* the disabled set, with no program? Any accuracy there is leakage.
4. **Writer alone:** write a wrong number. The answer must be that wrong number, in fluent text. This shows what the rest of the model does.
5. **Same place, other text:** numbers in prose with nothing to compute must not trigger a call.
6. **Who decides to call?** That decision is part of the mechanism. If we decide it from the prompt, the result is augmentation.

Four models are evaluated apart: original, disabled, original with an external calculator, substituted. The calculator will probably do best on accuracy. What the
substituted model must show beyond it is that the neural mechanism is *gone*.

## Why removal will be hard

Blocks are shared. The same weights that help with a sum also serve other words, so disabling them at the positions of a sum frees computation there and frees **no
operand**. Full removal needs components used only for arithmetic, which a general model may not have. A likely honest end for a first experiment: M4 reached, M5
partly, with the remaining neural dependencies listed.

## Choosing the first target

| candidate | for | against |
|---|---|---|
| a small general model already here (SmolLM2-135M, Qwen3-0.6B) | the real question | arithmetic may be weak, or spread out |
| an arithmetic-trained model already here (`v11-tinystories-115m-mathonly-ckpts`, by its name) | the mechanism may be strong and local | a constructed setting. I have not opened it |
| a tiny transformer trained for the purpose | easiest to understand | proves least, and is model training, which this workstream does not do |

**Smallest credible first step: M0 and M1 only, on one existing model, with two-operand problems whose answer is one token.** It needs no new format, no capability
object and no program. LARQL's existing interventions may be enough. It decides whether the rest is possible.

**Open, with owners:** what LARQL has already located (asked); domains of the acquired programs (mid-training, Rust session).

Published work on arithmetic inside language models exists and should be read before M1 is frozen. I have not checked it, and nothing above relies on it.
