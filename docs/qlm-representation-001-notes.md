# QLM-REPRESENTATION-001: research notes (not a protocol; nothing pre-registered or run)

These notes are kept for after QLM-BLOCK-PARITY-001 reports. Its results may reorder or replace
them. A protocol will be drafted and frozen separately.

## The question

The block has learned FIND (addressing) but reads static embeddings: its READ is fixed. Can it
learn what a read returns (value representations), with addressing and routing frozen, so READ
is isolated from FIND and the closed routing-credit series is not reopened?

## Three levels of representation

1. **Words:** statistical and predictive properties of tokens. Working: SVD embeddings, and
   T3-lite and alternating refinement.
2. **Computational roles:** separate representations for finding, reading and transforming.
   This is the proposed next step.
3. **Contextual states:** representations produced by computation, which later operations
   address and consume. This is the foundation for depth.

## Constraints already understood

- **A shared linear value map adds nothing on its own.** With v_j = W_V e_j, the read is
  W_V Σ α e_j, which a linear readout can absorb. It can change only the geometry seen by the
  memory. Free per-token value rows are not a linear map of e, and can carry new features.
- **F1 with frozen addressing, routes and readout:** the logits are affine in a token's value
  row, so the loss over every context where that token is read is convex in that row. A graph
  walk (collect the contexts where a node was read, evaluate alternatives, keep what lowers the
  aggregate loss) has an exactly solvable inner problem there.
- **F3:** the memory's nearest-key selection makes the objective non-convex in the value rows. A
  changed read can move the memory's selection.
- **Frozen against refitted downstream.**
  - With the memory and readout frozen, a new value table measures compatibility with the
    existing computation.
  - With them refitted, it measures the representation's usefulness.
  - A negative frozen result can be distribution shift, not a poor representation.
- **Validation and cost.** Per-token value learning can memorise its training contexts, so
  held-out validation is required. Counterfactual search cost is measured against what it
  buys.

## Candidate arms (addressing and routing frozen)

| arm | value representation | question |
|---|---|---|
| R0 | the SVD embedding (today) | baseline |
| R1 | a shared linear projection of it | does geometry alone help (expected: only through the memory)? |
| R2 | factorised future-token distributions | does predictive information help? |
| R3 | a per-token value table optimised against the loss (graph walk; convex for F1) | can values learn their computational role? |
| R4 | identity-preserving hybrid (embedding plus sparse token-identity features) | does exact symbolic information help? (D5 favoured token identity) |
| R5 | context-dependent values | does a token occurrence beat a token type? |

Each arm has matched-width and parameter-budget controls, both frozen and refitted downstream.

## The engine support needed

Designed in `qlm/docs/DESIGN.md` ("Representations as first-class, replaceable tables"):
- named, versioned, hashed tables;
- per-row interventions with dependency-aware replay;
- per-table attribution against controls;
- replacing only the value table.

It is not implemented until a protocol needs it.

## The longer direction

Learning by executing the graph, walking the dependencies a prediction used, trying alternative
representations, replaying what they affect, and keeping changes that improve aggregate held-out
loss. Later, also discovering, merging, splitting and removing features and memory entries. No
claim is made that this scales; the runtime now makes it testable.

## Reverse dependency indexing for graph-walk learning (research direction, added before any protocol)

**The index.** For each representation row (for example `apple.value`), keep the training contexts
that consume it, each with the read weight through which it contributes:
`apple.value → (context 182, position 7, α 0.012), (context 729, position 3, α 0.004), ...`
Learning a row then visits only its consumers, never the whole corpus. In the engine this is
the reverse of the trace (forward execution, then reverse dependency traversal), alongside
replay.

**F1, with addressing, routes and readout frozen:**
- the logits at a position that reads token j are z_t = b_t + c_tj W_R v_j, where c_tj is the
  sum of the read weights of every slot holding token j (a token can occur at several earlier
  nodes) and b_t holds everything else;
- **the objective is convex in v_j, and jointly convex in the whole value table,** because every
  position's logits are affine in all value rows together: cross-entropy of a linear model;
- so row-by-row graph walks are block-coordinate descent on a jointly convex objective, with a
  global optimum, and the joint problem can also be solved directly as a check;
- **convexity is lost** if the readout's read projection W_R is learned at the same time (a
  bilinear term), and in F3 through the memory's nearest-key selection;
- **convexity does not guarantee a finite or unique unregularised minimiser,** nor a closed form.
  The objective carries an explicit L2 penalty toward the starting embedding (the SVD row), with
  stated convergence criteria (a gradient-norm and objective-change threshold per row).

**Comparisons for the protocol, when drafted:**
- local convex optimisation of value rows;
- counterfactual candidate search over the same rows (proposals evaluated by replay);
- alternating value and readout optimisation (refit W after each value pass).

Each is measured by held-out prediction gain against the frozen and refitted baselines, and by
the actual computational work: positions visited, logit evaluations, wall time.

**Seen as an architecture:** this is block-coordinate optimisation organised by explicit graph
dependencies, with a suitable learner per object:
- convex fitting for values and the decoder;
- estimation and refinement for memory values;
- clustering and structural refinement for memory keys;
- graph exploration for query and key tables and for topology.

The research question is what the explicit graph makes efficient. Incremental learning from
new observations (update only the rows whose consumers changed) is a later consequence, not a
claim.

These remain notes until QLM-BLOCK-PARITY-001 reports.

## The training graph as a sparse matrix (research direction)

**The formulation.** Over training positions t and value rows j:
- A_tj = Σ_{slots s at t holding token j} α_ts. Each row has at most 4 non-zeros (the read
  budget), so A is about 5.5M entries at 100k: cheap to store in both directions (CSR forward,
  CSC reverse for the consumers);
- R = A V, the read for every position at once;
- with the readout frozen (W_R = the readout's read block, d × V1, in the engine's
  row-major convention), Z = B + A V W_R;
- B is everything else: the current node's block, and the bias.

The objective is cross-entropy of Z, plus λ ‖V − V₀‖²: jointly convex in V, with a unique optimum
for λ > 0.

**Changing one row.** v_j → v_j + Δ changes only its consumers: Δz_t = A_tj Δ W_R for t in
column j of A. There is no addressing, routing or lookup to redo.

**What can and cannot be cached:**
- Caching Z (or B) for every training position is not feasible: 140,582 × 8,526 × 8 bytes = 9.6 GB
  at 10k, and about 94 GB at 100k.
- Cache each position's state x_t instead (D = 64-192 floats: 70-260 MB at 10k), and recompute a
  consumer's logits on demand, at one D × V1 product each.
- So an update costs O(consumers × D × V1). The vocabulary-wide softmax dominates, and very
  frequent tokens (",", "the") are the expensive rows.
- A per-row Newton step also needs H_j = Σ_t A_tj² W_R (diag p_t − p_t p_tᵀ) W_Rᵀ + 2λI (d × d),
  accumulated over the same consumers.

**The reference optimum.**
- The joint problem has about 8,527 × 32 = 273k parameters at 10k. It can be solved by L-BFGS with
  a gradient ∇_V = Aᵀ (P − Y) W_Rᵀ + 2λ (V − V₀), where P − Y is the softmax residual already
  computed by the engine's linear-softmax kernel (`qlm_decode::linear`) and then reduced through
  Aᵀ.
- Sequential row optimisation and graph-prioritised row optimisation must reach the same optimum,
  to their stated tolerance. The comparison between them is the work spent to get there:
  positions visited, D × V1 products, wall time.

**Graph-prioritised scheduling (to test against plain deterministic coordinate order):** visit
first:
- rows whose consumers carry the most loss;
- rows whose consumers disagree (large gradient variance across consumers);
- rows with many consumers (a high impact per update);
- rows read often but contributing little.

Groups of rows that are repeatedly read together are a candidate for joint blocks. This is a
hypothesis about efficiency, measured against the control, not assumed.

**Longer term (a proposed architecture, not demonstrated):**
- a knowledge graph: tokens, representations and relationships, holding the learned state;
- an execution graph: addresses, reads, transformations and predictions, recording what
  happened;
- a learning graph: dependencies, losses and proposed updates, choosing what to improve.

Arms are chosen only after QLM-BLOCK-PARITY-001 reports.

## A proposed optimisation: bounded active-consumer logit caching

**The cache.** Within one row's local optimisation, the consumers' base logits are computed
once per chunk and kept.
- Each candidate update Δ costs one shared projection, g = Δ W_R (d × V1, once). Each consumer
  then updates as z′_t = z_t + A_tj g, plus a log-sum-exp: O(V1) per consumer instead of
  O(D × V1).
- Frequent rows are processed in bounded chunks: 4,096 consumers × 8,526 classes × 8 bytes is
  about 280 MB.

| cache | memory | repeated work per candidate |
|---|---|---|
| all corpus logits | 9.6 GB (10k), about 94 GB (100k): infeasible | O(V1) per consumer |
| states only | 70-260 MB at 10k | O(D × V1) per consumer |
| active consumers' logits, chunked | bounded by the chunk (about 280 MB) | one d × V1 product, then O(V1) per consumer |

To be benchmarked before any more elaborate optimiser.

**Out of scope for the first experiment:** a graph-structured or hierarchical decoder. Its prior
art is hierarchical and adaptive softmax. A possible later direction, if the dense
normalisation dominates learning cost, it must stay exactly normalised.

## The first representation experiment, kept deliberately simple (when drafted)

- addressing and routes frozen;
- the exact vocabulary-wide softmax;
- F1 value table, regularised (λ ‖V − V₀‖², λ > 0) convex learning;
- the joint L-BFGS optimum as the reference;
- graph-walk row optimisation (deterministic order) as the alternative, then a prioritised
  order;
- reported: held-out prediction gain (frozen and refitted downstream), agreement with the
  reference optimum, and computational work.

First show that walking the graph learns useful representations; then make it efficient.

**A correction to the cache (must hold in any implementation):**
- Chunking only bounds memory. Every optimisation step aggregates the objective, gradient and
  Hessian over all of a row's consumers, across every chunk, before updating the row.
- Optimising chunk by chunk would be a different algorithm (stochastic block updates), and would
  no longer reach the convex reference optimum.

**The three questions REPRESENTATION-001 answers separately:**
1. **Better representations?** Held-out prediction beyond the SVD embeddings, frozen and refitted
   downstream.
2. **Learned correctly?** Graph-walk row optimisation reaches the joint reference optimum, to a
   stated tolerance.
3. **Learned efficiently?** Explicit dependencies reduce the computational work against the joint
   solve and plain coordinate order.

These notes are closed until QLM-BLOCK-PARITY-001 reports.
