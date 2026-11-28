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

## Revision 1 (approved, with added controls; before any S2 code)

**Added controls and rules:**
- **Fixed-context evaluation.** Every model continues the same unfamiliar real prefixes: the
  first words of held-out sentences whose trigram context is novel. This means freely
  generated novel contexts, which may differ in difficulty, are not the only test.
- **S2-random.** Addressing picks earlier nodes at random under the same read budget. It
  isolates the value of learned relevance, alongside S2-dist.
- **Cross-fitted relevance.**
  - The decoder's counts for estimating relevance come from one half of the training
    sentences (A).
  - Each (query value, key value) pair's utility is measured on the other half (B).
  - So relevance cannot reward memorised decoder behaviour.
  - The final decoder counts use all training sentences.
- **Uncertainty.** The primary measure (the break rate after novel contexts) is reported with
  95% bootstrap intervals over sequences, not tokens (1,000 resamples). "Lowers the gap by a
  quarter" must hold for the interval's upper bound against S0's point value.

**The concrete first version (S2.0), so the test is runnable at 100,000 in Python first.**
- **Query and key:**
  - the current node's word (the last word read) is the query;
  - each earlier node in the same sentence is a key, by its word.
  - **Relevance R(a, k):** the cross-fitted mean gain, in bits, of decoding with the read
    feature of a key with word k over decoding from the current word a alone. Pairs with at
    least 5 occurrences and positive gain are kept.
- **Read:** the feature of the addressed node (identity, class, HMM role, or identity and
  role, by arm).
- **Decode:**
  - P(y) = Σ_j α_j P(y | a, b_j) + (1 − Σ_j α_j) P(y | a);
  - over the top 4 addressed nodes j by R, with α_j = R_j / (Σ R + 1);
  - P(y | a, b) is counted, backing off to P(y | a), then the unigram.
  - This is WG-003's conjunction decoder, now over sentence-internal reads selected by
    downstream value.
- **S2-dist** reads the node at a fixed distance (three words back) with the same α
  form; **S2-random** reads random earlier nodes.

**A known compromise.** In S2.0 the decoded block is added to S0's mixture as one component.
The plan's end state, one block decoded alone, comes after S2.0 shows whether
content-addressed reads generalise.

## Revision 2 (before any S2.0 result at 100,000)

**Matched controls:**
- **S2-dist4:** the four nearest earlier nodes, the same read budget as the learned arm.
- **S2-randmass:** four random nodes, each weighted at the learned arm's mean relevance (the
  same budget and attention mass).
- The learned arm must beat both, not only S2-dist (one node) and S2-random (fixed weights).

**Coverage, recorded for every token after a novel context:**
- whether a learned address was available;
- the nodes read and the total attention mass;
- whether the read combination (a, b) was seen in training;
- whether the token broke.

This separates "cannot find useful information" from "cannot use it".

**The S0 baseline in the relevance objective.** Relevance is measured against a current-word
decoder, not against S0. Whether the reads supply information S0 lacks is read from the full
mixture's generation, not assumed.

**A negative S2.0 is not a negative for graph attention.** S2.0 averages independent
predictions from each read; the reads cannot interact. If it fails, the next test is the
joint state (S2 with S3), not abandoning content addressing.

| outcome | next step |
|---|---|
| learned addressing beats every control | develop shared-state attention further |
| every addressing arm improves | test whether broader context alone explains it |
| sparse coverage in novel contexts | learn feature-level rather than exact word-level relevance |
| coverage high, generation unchanged | joint feature transformation and decoding (S3) |
| no improvement anywhere | reconsider the learning objective |

**Native execution.** S2.0 runs in Python. If it works, its semantics are ported to the engine
with parity; the kernel is not assumed to execute it.

**Intervals.** The final comparison bootstraps the *difference* between S2 and each control over
sequences, not only each arm's interval. Training-seed variation is not covered; a second seed
is planned.

## Revision 3: the shared-state block (S2-joint), built now; S2.0 stopped

**Decision (the programme's):** the architectural change is built now, not after S2.0. The six
S2.0 runs were stopped before any result, and none is reported.

**The block outputs a representation, not a prediction.**
- **State.** Each sentence is a working graph (the native engine, `qlm-graph`): a node per
  token.
- **Address.** One content operation (q, k) = (w, w), relevance as lift 1 + R(a, k) (R
  cross-fitted, as in S2.0), at most 4 nodes, frozen (no backward writes).
- **Read and write.** The addressed nodes' features (`w`, their word; or `c`, their class)
  are written onto the current node as a feature type of its own, with weight α_j =
  R_j / (ΣR + 1). Several read features coexist in that node's state, beside the current word.
- **Decode once, from the state.** One normalised, signed, log-linear decoder over the
  state's evidence features:

      P(y | state) ∝ exp(Σ_f θ_{f,b} f(y))

  with these features:
  - local-context evidence: log P_j(y) for S0's components (the n-gram, class models and
    composite keys);
  - the current word: log P(y | a);
  - **the reads:** Σ_b α_b [log P(y | a, b) − log P(y | a)].

  The weights θ are fitted per position bucket by Newton's method (S4a's fitter) on the fit
  split.

**Why this is not a mixture.** In log space, read evidence combines multiplicatively with
everything else: a token must be supported jointly, and signed weights let evidence suppress.
In S2.0 each read predicted alone and the predictions were averaged, so any one read could
vote a token in.

**Honest limit.** The local-context evidence enters as features of the state (S0's
log-probabilities). The block does not yet construct that evidence itself. Read-read
interactions (conjunctions of two reads) are S3.

**Arms (100,000 sentences, sentence-level):**
- S2J-identity and S2J-class;
- the matched controls dist4 and randmass, inside the same joint decoder;
- S0+S4a: the same decoder without reads, the baseline for "do the reads add".

Same criteria as revision 1: the novel-context break rate with bootstrap differences against
each control, the novel-context rate held, sentence quality, and bits per token reported.

**Engine changes:**
- a `c` value type (read the addressed node's class);
- a per-program address budget (4).
Both are parity-tested against `v4/wgraph.py`, extended the same way.

**Note on the native reads.**
- At 10,000, the engine's reads match `v5/s2.py`'s rule to 2.2e-16 in weight.
- 30 of the prefixes in development 1000–1199 read a different set of nodes. **All 30 are
  explained by the engine's write bound:** a read whose weight α falls below 0.01 is pruned.
- So the block is S2.0's reads with bounded writes.

**Added arm (after S1+S4a's result at 10,000):** S1+S4a at 100,000. The HMM roles join the state
as a decoder feature (its log-probability), beside the reads arms.

**Added control (S2J-cur, after the fit-split numbers, before any held-out result):** the block's
current-word feature log P(y | a) with no reads. At positions 0 and 1 there are no earlier nodes,
yet every reads arm improved there identically, so that part comes from the current-word
feature. S2J-cur isolates what the reads add.

## Revision 4: feature-level addressing (after the coverage measurement; before any S2-multi result)

**Why.** Coverage at 100,000 (`docs/results-qlm-block-001-s2joint.md`): after a novel context,
only 31% of tokens have any learned read (mean mass 0.09), and 4% of broken tokens have a
supportive read. Word-to-word relevance is too sparse. The outcome-table row is "learn
feature-level rather than exact word-level relevance".

**S2-multi: several addressing operations in one block** (the start of multi-head attention).
- **Op 1, (w, w, w):** word queries, word keys, reading the word (as S2J-identity).
- **Op 2, (c, c, w):** class queries, class keys, reading the addressed node's *word*. The word
  is kept even when a class found it. This backs off *how information is found*, not what is
  read.
  - Its relevance R_c(class a, class k) is cross-fitted exactly as R_w: decoder counts on half
    A, mean gain on half B, at least 5 occurrences and a positive gain.
  - The decoder counts P(y | a, b) are shared: the read is a word either way.
- **Each operation writes its own feature type** (p1, p2), and the signed decoder weighs each
  operation's evidence feature separately.
- **Later, a role operation** (role, role, w): this needs the engine to accept extra node feature
  types beyond w, c, ps and ss.

**Arms:**
- S2M (ops 1 and 2);
- S2M-class-only (op 2 alone);
- against S2J-identity, dist4, randmass and cur from revision 3.

**Criteria:**
- **Coverage first:** the share of tokens after novel contexts with any read must rise
  substantially (from 31%).
- **Then the S2 criteria:** the novel-context break rate with intervals, the novelty rate,
  beating dist4 and randmass, and sentence quality.

**Interpretation rules for S2M, fixed before its results:**
- **Read budget.** S2M addresses up to 8 nodes (4 per head), against the controls' 4. If S2M
  improves, a matched-budget control (dist8 and randmass8, 8 untargeted reads) is run before
  the gain is credited to feature-level relevance.
- **Constrained decoding.** A negative result from the positive-only decoder counts only if
  its KKT residuals (reported per bucket) show convergence. Reporting a residual is not
  enforcing it.

## Roadmap: learned heads (S2L), after S2M

The goal is to supply the primitives and let the model discover the heads: not to assign each
head a linguistic job.

| stage | what is learned |
|---|---|
| S2M | word and class heads, specified by us (running) |
| S2L.1 | which (query, key, value) type combinations to run, by search over the engine's operation space |
| S2L.2 | complementary heads selected jointly, not each on its own gain |
| S2L.3 | when each head runs (contextual activation: learned sparse routing) |
| S2L.4 | growing, merging and pruning heads |
| with S3 | heads that address features S3 constructed |

**Rules for S2L:**
- **Groups, not individuals.** Heads are evaluated in groups and together with S3, because a
  head can be useless alone and essential in combination (the lesson of WG-001 to 003).
- **Cost is measured.** Storage, compute and the number of operations are reported beside every
  gain, so that operations do not grow without control.
- **Programs, not data.** The model learns operations on the graph: retrieval (heads),
  transformation (S3) and combination (the decoder). This is the Q-systems idea: learned
  programs over a graph.
