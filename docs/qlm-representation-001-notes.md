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
