# Q-LM architecture: as it exists, and where it is heading

November 2026. The first diagram is the system as built and measured. The
second is the target; most of its connections are not yet built, and none
of it is demonstrated as a whole.

## Q-LM today: independent predictors, combined at the output

```mermaid
flowchart TB
    T["Story prefix<br/>(tokens so far)"]
    subgraph P["Independent predictors (each learned by counting, no gradient)"]
        direction LR
        KN["5-gram<br/>(Kneser-Ney)"]
        CL["4 class models<br/>(learned word classes)"]
        CK["Composite keys<br/>w2–w8, c2–c7, cw2–cw6"]
        B3["Story caches (B3)<br/>uni/bi/tri, decayed"]
        D["Learned binding (D)<br/>lift(earlier word, next word)"]
        WG["Working graph<br/>(w, w) addressing, read out<br/>from its last pass"]
    end
    T --> KN & CL & CK & B3 & D & WG
    KN & CL & CK & B3 & D & WG --> M["Mixture<br/>weights per position bucket, by EM"]
    M --> Y["P(next token)"]
```

- Every component reads the raw tokens. None reads what another computed.
- They communicate only through the mixture, as probabilities.
- The working graph is one more predictor in the mixture. It writes
  features (p1, p1b, ...), but only its own later passes read them, and its
  prediction comes from its last pass alone. So a second pass replaces the
  first pass's prediction instead of building on it. That is why every
  two-pass composition reduced to a single operation
  (`docs/results-qlm-working-graph-001-stage1.md`, revision 2).

## The target: the working graph as the shared representation

```mermaid
flowchart TB
    T["Story prefix"] --> G
    subgraph G["Working graph: one node per token occurrence, typed weighted features"]
        direction TB
        F0["Original features: word, class, position"]
        F1["Written features: retrieved words (p1, p2, ...),<br/>backward revisions (p1b, ...)"]
        F2["Derived features: conjunctions and transforms (planned)"]
    end
    K["Persistent knowledge<br/>n-gram, class, binding and lift tables;<br/>induced exact functions (v3)"]
    K -->|"supply evidence as features"| G
    OPS["Learned operations<br/>(address q to k, read, write)"] <-->|"read and write"| G
    G --> DEC["Graph-state decoder<br/>P(next | accumulated features), learned by counting"]
    DEC --> Y["P(next token)"]
    Y -.->|"held-out gain:<br/>credit for operations and features"| OPS
```

- The existing predictors become sources of features in the graph, not
  rival predictions.
- The decoder learns which accumulated features predict the next token. An
  intermediate feature need not be a good prediction on its own.
- Credit for an operation is its gain through the decoder, so an operation
  is rewarded for what it lets later computation do.

## Transformer correspondences, with measured status

| Transformer | Q-LM | Status, by measurement |
|---|---|---|
| Tokeniser | words; span discovery (C) | words only in use; spans gave nothing over B3 |
| Embedding | learned word classes (4 class models) | working |
| Positional encoding | position-in-sentence and sentence-in-story features | present; addressing by position adds exactly 0 so far; positions act through the bucketed mixture weights |
| Query/key projections | learned lift tables per (q, k) | binding (D): confirmed on confirm3; (w, w) occurrence addressing: −0.018 on select at 10k, not yet confirmed |
| Attention | indexed weighted retrieval over nodes | working (bounded to 64 nodes per operation) |
| Value projections | retrieved weighted features | prototype |
| Residual stream | writable working graph | prototype; its writes are read only by its own later passes |
| FFN | feature transformations | planned |
| Layer stacking | successive operations | implemented; no gain demonstrated |
| Output projection | graph-state decoder | missing (next: QLM-WORKING-GRAPH-002) |
| Backpropagation | counting, EM and selection by held-out gain | partial |
| KV cache | persistent indexed context | prototype; no context limit, a work limit |
| Post-training | structured function induction (v3) | demonstrated on synthetic worlds only |

## Priorities

1. **Decode the accumulated graph,** not the last addressing operation
   (QLM-WORKING-GRAPH-002).
2. **Learn transformations** that build new features from existing ones.
3. **Credit assignment through the decoder,** so operations earn credit
   for what they enable.

The principle underneath all three: persistent knowledge, revisable
context, learned computation, and bounded work rather than bounded context.
