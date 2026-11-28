# FBLOCK-TRACE-001: learning from the computation's own history (graph-native credit assignment)

Written after FBLOCK v0 and during the readout diagnostic, before any trace code or result.

## Why

FBLOCK's stages are fitted one-directionally:
- embeddings from co-occurrence;
- attention from embedding residuals;
- memory from averaged corrections;
- the readout from next-token discrimination.

No stage learns whether it helped the final prediction. A transformer closes that loop by
differentiating through the computation. Q-LM's computation is explicit, so it can be retraced
and replayed instead:
- **provenance** says what each prediction used;
- **counterfactual replay** measures what an alternative would have done.

For an operation i on a prediction:

    C_i = L(without i, or with an alternative) - L(original)

Positive means the operation (or the original choice) helped. Unlike a gradient, this is the
measured effect of an actual intervention, and it applies equally to discrete choices: which
node was read, which memory key, which feature.

## The trace (a first-class record per prediction)

| element | recorded |
|---|---|
| input | the embedding row and its version |
| addressing | the candidate nodes and their relevance scores |
| reads | the selected nodes, their weights and values |
| transformation | the selected memory keys and their contributions |
| state | the resulting contextual representation |
| outcome | the target probability and the loss |
| interventions | the alternative and the change in loss |

**The evaluator is the readout,** frozen during a cycle. That needs the readout diagnostic
first: a poor readout makes a poor judge of interventions.

## Arms (each learning cycle is measured on held-out data)

| arm | what is refined from trace evidence |
|---|---|
| T0 | nothing: FBLOCK as fitted (the baseline) |
| T1 | memory values: each key's value is re-estimated from the interventions that improved the target probability |
| T2 | attention: relevance re-fitted to measured read utility, C(read j) = L(without j) − L(with j), in place of the embedding-residual proxy |
| T3 | embeddings: words that need the same corrections, or are helped by the same reads, are pulled together. Revised by factorising the accumulated utility relations (joint factorisation with co-occurrence), then the consumers are refitted |
| T4 | alternating: T1, T2 and T3 in turn, over several cycles |
| control | matched random interventions: the same number of updates, with random signs and targets |

**Splits.**
- Trace evidence comes from training positions.
- Each cycle's decision to keep a change uses development 3000-4999, which is disjoint from the
  readout fit (dev 0-999) and the select split (dev 1000-2999).
- Feedback must improve unseen examples, not only reinforce the model's own decisions.

**Measured per cycle:**
- held-out bits per token;
- generation (breaks after novel contexts with intervals, novelty, quality);
- compute cost: interventions per position, seconds per cycle, and trace storage.

**Pass:** a refinement arm beats T0 and the matched random control on held-out bits, by more
than the control's spread, and does not lower generation quality.

## Structural learning (later, named)

Because the operations are discrete, trace evidence can also change structure:
- split a feature that is serving two roles;
- merge two that do the same job;
- create a memory entry where interventions repeatedly want one;
- delete edges and keys that consistently worsen predictions.

That follows T1-T4 if they work.

## Not claimed

Retracing alone assigns no credit, and the loop is not guaranteed to converge or improve.
Efficiency is part of the experiment from the start: targeted interventions, cached
intermediate states, and statistical aggregation over examples.
