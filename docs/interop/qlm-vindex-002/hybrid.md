# The smallest credible hybrid: one explicit address inside a trained transformer

**Status:** approved in principle, to run after trained GPT-2 parity. Design only until then, 2026-12-12. Design coordinated with the LARQL session, which holds that project's
mechanistic records and reached the same candidate independently.

## Three things that must not be confused

| | what changes | identity |
|---|---|---|
| exact substitution | how a definition is executed | same definition id, same model id. A kernel |
| **architectural migration** | the mechanism | new definition, new model id, origin recorded. **This document** |
| acquired capability | nothing is replaced: QLM learned it by itself | its own identity. Not part of this |

Nothing from this experiment may enter QLM: no weights, no activations, no choice of heads, no rule and no score. The traffic is one way.

## Question

Can the learned addressing of an attention mechanism be replaced by a rule a person can read, with its content left as it was, and keep the behaviour
it is responsible for?

## Candidate

The five strongest induction heads of GPT-2 small in LARQL's record: L5H5, L5H1, L6H9, L7H10, L7H2. On repeated text each looks for the word that
followed the current word last time.

- **Replaced:** for these heads, the scores and their softmax. The rule: equal weight on every earlier position whose *previous* token is the current
  token. If there is none, all weight on the first position.
- **Kept:** their value and output matrices, every other head, every block.
- **State added:** the tokens seen. It is an ordinary growing region.

All five together, because LARQL's record shows the work is shared: changing one head's value moves the answer from 0.9667 to 0.9644, and changing all
five replaces the answer. With one head, any replacement would look good.

It is the smallest case that is a real migration: a different mechanism, with a different dependency (it reads token identities, not queries and
keys). It also matches how QLM is built, where address and read are separate.

## Arms

| arm | the five heads | purpose |
|---|---|---|
| base | unchanged | reference. Must be bit-identical to stage 1 |
| rule | the rule above | the test |
| zero | no contribution | the size of what there is to lose |
| wrong offset | weight on the earlier copy of the current word, not on the word after it | a readable rule that should fail |
| uniform | equal weight on all earlier positions | is any address good enough? |
| other heads | the rule given to five other heads of the same layers, drawn by seed | is it these heads, or any? |

## Measure, stated before running

Loss in bits per token, on three sets: repeated random tokens (second half only), ordinary text with repeated phrases (tokens inside the repeat), and
ordinary text with no repeats.

    recovered = (loss of zero - loss of rule) / (loss of zero - loss of base)

1. **Headroom first.** If zeroing the five heads costs under 0.5 bits on repeated random tokens, the experiment cannot answer the question and stops.
2. **Pass:** recovered at least 0.8 on repeated random tokens and at least 0.5 on repeated phrases, with the lower end of a 95% interval over
   sequences above those numbers.
3. **Specific:** wrong offset and uniform each recover under 0.2. Other heads do worse than zero.
4. **No harm:** on text with no repeats, the rule costs at most 0.02 bits over base. This is the likeliest failure: these heads may do
   something else there, and the rule then puts all weight on the first position.

5. **Absolute loss** against the original is reported beside the recovered share, for each of the three sets apart. They are never averaged.

### What is really removed

GPT-2 keeps the queries, keys and values of all 12 heads of a layer in one matrix. So the experiment has two steps:

1. **A lossless rewrite:** that matrix is split by head and by role. It must be bit-identical to stage 1 before anything is replaced.
2. **The replacement.** Admission refuses operands nobody reads, so the freed ones are derived, not claimed.

By the shapes, five heads free 5 x 2 x 64 x 768 = 491,520 weights and 640 biases: **0.4% of the model**. Their projections cost 491,520 products a token of about
124 million, also 0.4%, plus their score sums, which grow with the context. This experiment is about replacing a mechanism, not about speed, and the report must say so.

Reported for every arm: products a token, operands and bytes freed, and the neural parts still needed by the replaced heads (their values and outputs, the
embeddings, and every earlier layer that feeds the values).

If the shared rule fails, the failure stands. Rules for single heads would be a new experiment, frozen again.

The thresholds are proposals. They are fixed before the first run on the test sequences, after at most one look at separate development sequences.
All arms and all five numbers are reported, whatever they are.

## What each outcome would mean

- **Pass:** one addressing mechanism in one small trained transformer can be stated as a rule. It does not show that a transformer can be migrated, that the
  content can be replaced, or that the rule was learned without the neural model. A person wrote it, and a neural model told them where.
- **Passes on random tokens, fails on ordinary text:** the rule describes a laboratory behaviour. Useful, and not a migration.
- **Fails with headroom:** the heads do more than the rule says. That counts against step-by-step migration, for the mechanism best understood.

## Before it could start

1. Stage 1 of `next.md` passes on trained GPT-2. Otherwise a difference could come from the representation.
2. Your agreement to run it. The LARQL session's input was advice on the design only.
3. A place for `origin` in the container: the model id it came from, the definition replaced, who wrote the new one, and how the heads were chosen. Today
   there is a free `source` field, which is enough for an experiment and not for a format.

Size: about 124 M products a token, so 6 arms on 100 sequences of 50 tokens is about 30,000 tokens, or two hours on one thread in the interpreter.
