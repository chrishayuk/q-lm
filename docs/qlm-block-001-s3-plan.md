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

## Revision 1 (approved with qualifications; before any code)

**Constructing features is not learning abstractions.** S3.0 constructs conjunctions. Pairs
alone can be memorisation: (named, lily), (named, tom) and (called, lucy) are separate pairs
although they do one job. S3 is staged, and the stages after S3.0 are the research frontier,
not an optimisation for when pair tables grow:

| stage | mechanism |
|---|---|
| S3.0 | construct conjunctions (this plan) |
| S3.1 | learn equivalence classes of conjunctions: pairs that behave alike in what follows them are merged into one learned feature, by clustering their successor distributions. No label is supplied. |
| S3.2 | several overlapping abstract features active on one node |
| S3.3 | learn which features to activate, suppress or rewrite |

**Changes to S3.0:**
- **Jointly selected rules,** as an arm beside greedy selection. A rule is not dropped only for
  failing 0.003 bits alone: the arm searches pairs and triples of rules together, by their
  joint held-out gain.
- **Relational information kept.** Typed and ordered conjunctions are an arm:
  (current, read, distance band), and reads ordered by position. Two reads on one node must not
  lose which came first, or how far back.
- **Feature growth bounded and reported:** candidate counts, retained conjunctions, activation
  coverage, memory, and the unseen-pair rate on the scoring stories.
- **Fitting separated from selection.** Three disjoint partitions of the training sentences:
  - counts (A);
  - rule utility (B);
  - decoder weights (the fit split, as now).
  Greedy selection then cannot tune itself to the partition it is scored on.
- **A fixed final confirmation set.** The best S2 arm is chosen on the select split, and S3 is
  developed against it. **confirm4** stays reserved, untouched, for the final block (S2 plus S3
  together), read once.
- **The valid sentence rate is an independent endpoint** (blind human labels). The
  architecture is not optimised around the transformer judge alone.

**Q-LM's block against the transformer's, as the design aims:**

| transformer | Q-LM block |
|---|---|
| dense learned representations | sparse typed graph features |
| attention projections | learned graph addressing |
| weighted value aggregation | graph reads and writes |
| FFN nonlinear transformations | learned graph rewrite rules |
| distributed feature abstractions | learned equivalence classes and conjunctions |
| gradient-based optimisation | statistical estimation and discrete structure learning |

**What gives depth a purpose:** learning the feature vocabulary itself. If constructed features
are consolidated into reusable abstractions (S3.1), a second block can address and transform a
richer vocabulary than words, classes and roles. Depth would then be more than repeated
retrieval.

## Revision 2 (notes; no code)

**S3.1: equivalence by more than successors.** Pairs may share successor distributions yet do
different jobs later in a sentence. The signals for merging constructed features, to be
compared as arms:

| signal | what it captures |
|---|---|
| successor distributions | predictive similarity |
| predecessor distributions | contextual similarity |
| co-activation (which features occur together on a node) | features that work together |
| addressing patterns (what finds them, and what they find) | computational role |
| transformation outcomes (what they produce under rules) | similar new representations |
| downstream decoder utility | functional usefulness |

Linguistic similarity and computational equivalence can differ; both are measured.

**Provenance must be kept at the read.** S2's write merges reads by value, so by S3 the source
nodes' order and distance are gone and cannot be reconstructed. The typed and ordered
conjunction arm therefore needs the read to write (value, distance band), or (value, rank by
position), as its feature value. This is an S2 write variant, built with the S3 arm.

**Overfitting the utility partition.** Repeated greedy selection can still tune itself to
partition B even when it is disjoint from the counts and the decoder weights. That is why
confirm4 stays untouched until the final block.

**The four questions the programme now asks:**
1. Can graph attention improve novel-context reliability? (S2, running)
2. Can graph rewrites construct useful feature interactions? (S3.0)
3. Can statistical learning consolidate them into reusable abstractions? (S3.1)
4. Can a second block build on those abstractions? (depth, after one block works)

## Revision 3: the S3.0 implementation (after the decoder and S2-multi results; before any S3 result)

**What S3.0 must add.** S2's read feature, P(y | current word a, read word b), is already a
conjunction of the current word with a read word. So S3.0's rules are the conjunctions S2 does
not have:
- ones that bring in the **contextual role** (the HMM role, K = 257, the argmax of the forward
  posterior);
- ones that bring in the **read's class, role or distance**;
- **pairs of reads.**

**The node state** at the current node (the last word of the prefix):
- a, class(a) and role(a);
- the reads of S2-multi (word and class heads, merged, weight α), each with its class, role
  and distance band (1, 2-3, 4-7, 8+).
- The distance comes from the most recent occurrence of the read word, because the engine's
  write keeps no provenance (revision 2). That is an approximation, stated as one.

**Candidate rules** (key, then weight):

| rule | key | weight |
|---|---|---|
| role.word | (role(a), a) | 1 |
| role.read | (role(a), b) | α |
| class.read | (class(a), b) | α |
| word.readclass | (a, class(b)) | α |
| word.readrole | (a, role(b)) | α |
| role.readrole | (role(a), role(b)) | α |
| word.read.band | (a, b, band(b)) | α |
| readclass.readclass | (class(b1), class(b2)), b1 before b2 | α1 α2 |

**Counts.**
- They come from all training sentences, over every earlier position (as S2 counts P(y | a, b)).
- They are stored compactly: sorted (key, next token) codes with counts, in numpy.

**The feature.** As S2's read feature, backed off to P(y | a):

    f_rule(y) = Σ_i w_i [log((c_i(y) + β P(y | a)) / (n_i + β)) − log P(y | a)]

It is structured (a constant background plus sparse overrides), so it fits the native
decoder's descriptors with no new decoder code.

**Utility, on a partition disjoint from everything else:** development 3000-4999. It is not
training, not the fit split (0-999), not the select split (1000-2999), and not confirm4.
- **The base** is S2-multi's fitted signed decoder (weights frozen).
- **Each candidate set's weights** (one θ per rule) are fitted by Newton on 3000-3999.
- **The gain is held-out bits on 4000-4999.**
- **The fit is exact and cheap.** Every rule feature is a background plus sparse overrides, so
  the normaliser of p_base(y) · exp(Σ θ_k f_k(y)) needs p_base only at the union of the
  supports.
- **Selection:**
  - greedy, at most 4 rules, each gaining at least 0.003 bits;
  - plus a joint arm, which searches pairs of rules together.

**Arms** (a full native refit on dev 0-999, scored on the select split, with 1,000 generated
sentences):
- **S3:** S2-multi plus the selected rules, signed;
- **S3, positive-only:** both decoders stay selectable;
- **S3-random:** the same number of rules, drawn at random from the candidates;
- **S3-additive:** each selected rule's parts as separate features, not as the pair. For
  example, (role(a), b) becomes P(y | role(a)) and P(y | b).

**Criteria:** as the plan's (break rate after novel contexts with intervals, novelty held, the
margins over S3-random and S3-additive, quality, bits).

**Engine.** S3.0 is built first in Python, as the reference. If S3.0 shows value, the
rule-application operation (read two types, write their pair) goes into `qlm-graph`, with
parity against this reference. It is not built before then.
