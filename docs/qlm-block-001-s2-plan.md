# QLM-BLOCK-001 S2 plan: content-based attention inside the sentence

Written before any S2 code, after BLOCK-001's dissection and LINGUISTIC-001's first results.

## The objective, revised by measurement

- **Not long-distance agreement.** No model at 100,000 sentences tracks agreement across a
  distractor, the well-generating transformers included.
- **Not better combination of predictors.** S4a did not help.
- **Not another predictor.** S1's roles carry part of speech and number, but as a mixture
  component they did not improve generation.
- **The target: generalisation in new contexts.**
  - Q-LM generates fewer novel contexts than the transformers, yet breaks about twice as
    often after them (23% against 11–12% at 12 bits).
  - An attention-only transformer predicts real text *worse* than Q-LM, yet generates better.
  - So the purpose of attention here is to form the next word from what the earlier words
    of the sentence *are* when no exact n-gram is available, instead of discarding context
    by back-off.

## The operation

**One addressing operation over the sentence so far** (the working graph, native kernel).
- **Address:** the current node's query features match earlier nodes' key features through
  a learned relevance table.
- **Read:** the addressed nodes' **features** are read, not their successors: identity,
  lexical class, and roles, as the arm specifies.
- **Write:** the read features go onto the current node as a type of their own, which is the
  shared state.
- **Decode:** the next token is predicted from the current node's accumulated features: a
  conjunction of the current word with what was read, backing off (WG-003's mechanism, now
  over sentence-internal reads).

The block's output is the node state. The decoder is outside it.

**Learning the relevance table by what the read is worth to the decoder** (not by successor
match). For each candidate (query value, key value) pair, its relevance is the held-out
decoder gain from reading that key, counted on training sentences. This is selection by
measured downstream value, by counting and EM, with no gradient.

## Arms (sentence-level, 100,000 sentences; all against S0 and the transformers)

| arm | attention reads |
|---|---|
| S2a | word identity of addressed nodes |
| S2b | static lexical features (class) |
| S2c | HMM roles |
| S2d | identity and roles together |
| S2-dist | control: addressing by relative distance only, no learned content relevance (reads identity) |

## Criteria: novel-context reliability, measured together with novelty

| measure | direction |
|---|---|
| break rate after novel contexts (judge > 12 bits; also 8, 10, 14) | down, against S0's 23% |
| novel-context rate | held or up: a lower break rate from more conservative copying does not count |
| break rate after familiar contexts | down |
| generated sentence quality proxy (1,000 sequences, unrestricted and top-p 0.9) | down |
| select-split bits per token, by position | reported; not the selection criterion |
| minimal pairs | reported; not optimised |
| valid sentence rate (blind labels) | when the labels exist |

**An S2 arm counts if it lowers the novel-context break rate by at least a quarter of the gap
to the attention-only transformer (23.3% to 12.1%), with the novelty rate not lower than S0's,
and beats S2-dist by the same margin.**

## Also planned

- **Controlled generalisation probes.** Words and relations seen in training, their
  combination held out. A probe set where an adjective–noun or a verb–object pairing occurs
  in no training sentence, while its parts occur often. Scored by each model's probability
  of the held-out combination against matched distractors.
- **Fixed-prefix generation.** Continuations from the first three words of held-out
  sentences, so context familiarity is fixed before generation.

## Engine

- Addressing, reads, writes and lift counting run in the native kernel (`qlm-graph`).
- The value-weighted relevance counting is new. It is prototyped in Python against the
  kernel, then ported with parity.
