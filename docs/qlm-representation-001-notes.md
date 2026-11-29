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
