# NEURAL-MATH-MIGRATE-001: replace neural arithmetic by an acquired program

**Status:** design only, 2026-12-12. Nothing run. It builds on LARQL's June record in `chris-experiments/arithmetic_mechanism/` (A0 to A14), quoted here and not
rerun by me.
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

## What is already known

Gemma 3 4B, addition, one token for each digit. All from the June record.

| finding | strength | consequence |
|---|---|---|
| Each operand digit is held as a mod-10 wheel at its own token. Rotating the units wheel changes the answer as if the operand had changed (0.77, 0.87 and 0.61 of cases at L0, L8, L16; magnitude and random controls 0.00) | causal (A2c, A2e) | operands can be read from the model's state |
| Place comes from the token's position | causal (A2d) | a reader needs the positions too |
| Swapping a whole operand at its tokens changes the answer up to L20, and no longer at L24. All output digits settle together | causal, n=20 (A4e) | the sum is formed, and the operands stop mattering, inside one band |
| No small set of neurons is necessary | causal (A2b) | **there is no component to swap for an adder** |
| No usable form of the *sum* was found (R2 at most 0.41, transport at most 0.01) | a method null, not proof of absence (A2e) | what to write back is unknown |
| The operation cannot be told apart from the forming answer across wordings | probe (A7) | the choice to add is not readable early |
| Accuracy on plain sums: 0.917 at 2 digits, 0.167 at 8, 0.00 at 16 and 24 | n=12 each (A10) | there is room to improve from about 8 digits |
| Writing the right digit at L30 gives 0.92 at 24 digits. A push on the output logits did the same as the L30 write on additions | A9, A9b, A10 | **that route is already built, and it is a calculator beside the model** |

The last row sets the bar. Any result a push on the logits could reproduce is augmentation, however deep the layer it was written at. A9b found that writing the digit
at L16, L20 or L24 while the answer is being produced worked just as well, so *depth alone proves nothing*.

## The target this suggests: replace a band, not a component

> Operand digits at their tokens -> **[ formation of the sum, about L20 to L24 ]** -> the answer position

- **Read:** the digits from their wheels at the operand tokens, before the band.
- **Disable:** cut the attention from the answer positions to the operand tokens inside and after the band. The model then cannot use its operands there. This is a
  cut in *routing*, so it needs no component to be the adder. My proposal, untested.
- **Compute:** the acquired program.
- **Write:** at the end of the band, at the answer position.

Two things could end it. The cut may not remove arithmetic, because the operands travelled by another path. Or it may remove copying and fluency too.

## Which acquired programs are good enough

From qlm's library of 42. This limits the claim, so it comes first.

| program | is it acquired computation? | limits |
|---|---|---|
| `arithmetic.add` | **hardly.** One node that calls the engine's supplied addition | exact on integers |
| `arithmetic.abs_diff` | yes, two nodes with a jump | tested natively on one pair so far tonight; at most 3 steps by reading |
| `arithmetic.multiply` | yes, repeated addition with a loop | wrong on negatives; steps follow the first input's value |
| `arithmetic.quotient`, `remainder` | yes, with loops, by their form | domains not recorded |

So addition is the easiest to find in a neural model, and the weakest evidence for "independently *acquired*". The claim should rest on **multiplication** on
non-negative inputs, with addition as the rehearsal. **But the causal evidence above is for addition only.** I found none for multiplication. Mid-training has
answered: addition is a supplied primitive of the engine by the owner's decision, so QLM learns to *call* it and will not acquire it from smaller steps. Therefore:

- An addition experiment is a **rehearsal with a supplied operation**. It can show that substitution works. It cannot show an *acquired* capability replacing a neural one.
- The full claim needs **multiplication located in the neural model first**, starting again from M0.
- No program has a recorded domain today. Multiplication is first in mid-training's order. No program is used outside a recorded, tested domain; those records do not exist yet (mid-training, Rust session).

## Stages and gates

LARQL's advice is taken: whether a boundary exists is asked first, because everything else depends on it.

| stage | question | passes if | otherwise |
|---|---|---|---|
| M0 baseline | is there something to gain? | held-out accuracy on 5 to 8 digits is above chance and below 0.8 | another size or model |
| **M1 boundary** | does any place carry the answer as a *number*? | both parts of "M1 in detail" below | **stop: there is nowhere to write a program's result.** That is a result |
| M2 cut | can the model's own sum be switched off? | from some starting layer, accuracy falls to chance, ordinary text loses at most 0.02 bits, copying a number stays at least 95% | spread over other paths: stop, report |
| M3 read | are the operands in the state? | every digit of both read before the band, at least 99% on unseen numbers | the reader would be the ceiling |
| M4 substitute | does the program now do the work? | with the cut on, the answer follows the program, and the controls below hold | |
| M5 improve | is it better? | above the original on unseen problems, 95% interval above zero, longer numbers reported apart | |
| M6 remove | what is really gone? | products and operands freed, derived by admission | replaced in function only: say so |

Thresholds are proposals, to be fixed before each stage runs, with sample sizes. The June accuracies come from 12 problems a cell (0.917 is 11 of 12), too few to
place a model above or below 0.8.

### M1 in detail

Corrected after LARQL's review, on two points where the first version was wrong.

1. **One position is not the whole answer.** The model writes one digit at a time, and later digits are computed again from the operands, which are still there.
   Patching one position could fail where a boundary exists, or pass for the wrong reason. So start with problems whose answer is **one digit**. Only if that passes,
   go on to longer answers, patching every answer position from the matching step of the donor run, with prompts of equal length. Score each digit and the whole.
   *Passes if* the answer becomes the donor's in at least 90% of cases at some layer from L16 to L26.
2. **It must carry the number, not the printed digit.** "Differs from a push on the logits" was too weak: nearly any patch differs somewhere. Instead, take the state from a
   prompt answered in digits and patch it into one that must answer in **words**, and the reverse. *Passes if* the donor's number comes out in the other
   format, clearly more often than with two controls: a push on the digit logits, and a donor with another result. The distance from a logit push is still reported.
   If nothing crosses formats, what follows the band is a digit being printed, and a program's number has nowhere to go.
   "Which sum is larger" is not used as the second format: the model was near chance on it without any intervention (A12).

One-digit products are few, so for multiplication this first step has little data. Its sample must be settled before it is frozen.

### M2 in detail

- No attention cut was found in the June record (a text search by LARQL, not a check of every script).
- LARQL cannot express it exactly. The nearest is `docs/v3-intervene-3-source-value.md`: set the stored values to zero at chosen tokens and layers. The attention spent on those tokens
  is then lost, not redirected. Every later position is affected, not only the answer. It has not been checked on this model. A cut for chosen queries would be a new edit, for
  LARQL to decide on.
- **Negative control:** a cut starting at L24 should change nothing. The useful one starts at L20 or earlier.
- **Confound:** operand information may already have moved to `=` or to the answer position. So the cut is run from several starting layers and the whole curve is reported.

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

## First target and first step

**Gemma 3 4B, addition**, because it is the only model with this evidence. It is larger than I would like. The smaller models on this machine (Gemma 3 270M and 1B,
Qwen3-0.6B) have no recorded arithmetic baseline, and the located layers would not carry over: the 12B run already showed the band moves with the model (A14).

**Smallest credible step: M0 and M1 only, for addition and multiplication side by side.** Two operands, one model, forward passes, no training, no new format and no program. It decides whether the rest is
possible. It is a LARQL mechanistic experiment, so it belongs there and needs your agreement to run.

| open | owner |
|---|---|
| does a boundary exist (M1) | LARQL |
| recorded domains for the acquired programs | mid-training, Rust session |
| where a neural model multiplies | LARQL |
| the capability object and `invoke` (`unified.md` section 2) | this workstream, after 002 |

The June plans cite published work on this question. I have not read it, and nothing above relies on it.
