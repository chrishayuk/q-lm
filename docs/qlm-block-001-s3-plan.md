# QLM-BLOCK-001 S3 plan: transformation, constructing new features in the node state

Written while S2-joint runs at 100,000 sentences, before its results. Plan only; no code yet.

## Why S3 does not wait for S2 to pass

S2-joint can retrieve information that its decoder cannot use. In the signed decoder, each
read's evidence enters additively in log space. A read b1 and a read b2 can each say little
about the next token while together they say a great deal: "she" at the current position, with
"named" and "lily" read, says something neither does alone. Constructing features from
combinations is the transformation's job: the graph-native counterpart of the transformer's
FFN, and Q-systems' idea of rewriting a graph by learned rules.

**How S2's outcome shapes S3:**

| S2 outcome | for S3 |
|---|---|
| strong positive | build on attention that works |
| weak positive | richer feature interactions |
| no gain, high coverage (reads found but not used) | transformation may be the missing mechanism: S3 is the direct test |
| no gain, low coverage (reads not found) | improve addressing and abstraction first (feature-level relevance) |
| random matches learned addressing | reconsider how relevance is learned |

## The operation (S3.0)

**A rewrite rule** reads two feature types on the current node and writes a new feature type,
whose values are the pairs that occur there:

    t = (x, y),  x from type X, y from type Y,  weight w_x * w_y

The candidate (X, Y) types come from the node state after S2:
- the current word or class;
- the read words or classes;
- the HMM role.

So the candidate rules are:
- current × read: (current class, read word), (current word, read class), (current role, read
  word), and so on;
- read × read: (read class, read class);
- current × current: (current role, current word), a contextual lexical feature.

**Each rule's new feature is decoded** by counting: P(y | t), backing off to P(y | the better
of its two parts), then to P(y | a). It enters the signed decoder as one more evidence feature:
`Σ_t w_t [log P(y | t) - log P(y | backoff)]`.

**The new feature is written into the node state.** A later operation can address it, so the
block composes: S2's addressing can use a constructed feature as a key in a second block.

**Rules are selected by downstream value, cross-fitted,** as S2's relevance was.
- The counts come from half A of the training sentences.
- A rule's gain is the drop in the signed decoder's held-out bits on half B when its feature is
  added.
- Greedy, at most 4 rules.
- A rule is kept only if it gains at least 0.003 bits.
- The final counts use all sentences.

## Controls

- **S3-random-pairs:** the same number of rules, with the (X, Y) types drawn at random from the
  candidates. Does selection matter?
- **S3-additive:** the selected rules' two parts added as separate features, not as a pair.
  This tests whether the *conjunction* matters, or only the extra features.
- **S2-joint without S3:** the base.

## Criteria (the same as S2's, read on S3's arms)

- **Primary:** the break rate after novel contexts. Its upper 95% bootstrap bound (over
  sequences) must sit below S2-joint's best arm by at least a quarter of the remaining gap to
  the attention-only transformer, with novelty held.
- S3 must beat S3-additive and S3-random-pairs by the same margin.
- Also: sentence quality (1,000 sequences), the minimal pairs, and bits per token.
- Generation with sampler parity (structural: one distribution function scores and samples).

## Engine

- Pair features are structured (sparse supports and a constant background), so they fit
  `qlm-decode`'s descriptors without new decoder code.
- Writing a constructed feature onto a node is a graph write, which the engine has.
- A rule-application operation (read two types, write their pair) is new to `qlm-graph`. It is
  built with parity against a Python reference, as before.

## Not in S3.0

- Rules over more than two features.
- Learned compression of pair values (clustering pairs into new categories). That is the next
  step if pairs prove useful but too sparse: a learned feature, not a lookup.
- Depth (a second block).
