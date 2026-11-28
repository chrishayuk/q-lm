# QLM-WORKING-GRAPH-002 results: a decoder over the accumulated graph

Plan: `docs/qlm-working-graph-002-plan.md`, revisions 1 to 5. Code: `v4/decoder.py`.

**Setup.**
- Selection stories: `data-ts-sel`, whole training stories from sentence 300,000
  onward. The frozen full model is B3 + D. Weights are fitted on rows 1,000 to 1,999;
  rows 2,000 to 2,999 score.
- Lifts are counted on 300 training stories, and the decoder on the remaining stories of
  the first 90%, disjoint from them.
- The shared walk agrees with the graph's own writes exactly (`--check`, 17,667 written
  values).

## The learned context-free decoder gains nothing

| 10,000 sentences, selection stories | bits | vs the full model |
|---|---:|---:|
| full model (B3 + D) | 4.6168 | |
| R0: decoder over original features | 4.6166 | −0.0003 |
| learned decoder over word-valued writes (revision 1) | 4.6166 | no operation selected |
| learned decoder over successor-valued writes (revision 2), best (w, w, succ) | 4.6169 | +0.0001 |
| WG-001's successor readout, (w, w) | 4.6086 | −0.0083 |
| **R-id: identity projection of the successor write, (w, w, succ)** | **4.6061** | **−0.0107** |

- **Values decide what enters the graph.** Word-valued writes carry nothing useful: they
  write "named", where the readout used its successor, "Lily".
- **The successor write is not empty.** It is present at 89% of positions, with mean mass
  0.80 and 2,694 distinct values. EM gives it weight 0.018 at sentence starts and 0
  elsewhere.
- **Identity decoding recovers the information.** R-id is essentially WG-001's readout
  (the same weights s/(tot + 1)), with the write's pruning added. On these stories it
  is 0.0024 better than the readout, from its joint fit with R0's features. On dev
  it is 0.0024 *worse* (below).

**The learning curve is flat (revision 5).** At 100,000 sentences, with the same lifts,
full model and scoring stories, the learned decoder's gain over R0 with nested
decoder-count samples:

| decoder stories | R0 vs full model | learned, fixed (w, w, succ) | learned, best selected |
|---:|---:|---:|---:|
| 391 | +0.0002 | −0.0001 | 0.0000 |
| 1,000 | +0.0019 | 0.0000 | 0.0000 |
| 2,500 | +0.0012 | 0.0000 | 0.0000 |
| 5,685 | +0.0008 | 0.0000 | 0.0000 |

At 5,685 stories, R-id keeps (w, c, succ) at +0.0124 over R0 (3.8779), and (w, w, succ)
scores +0.0113. The context-free learned decoder is the limit, not its data. A per-value
P(y | v) cannot express what the identity rule does: one operation over every value.
R0's own small gain does not rise with data (it is probably fit noise).

## Composition

- No selection, in any mode (compose, indep, frozen), keeps a second pass with the
  learned decoder.
- With identity at 10,000 sentences, pass 2's best candidate is (c, w, succ), gaining
  +0.0007, under the 0.001 rule. It is an independent operation; no candidate that reads
  p1 comes close.
- **At 100,000 sentences,** with identity:
  - pass 1 keeps (w, c, succ) (3.8779);
  - pass 2's best is (w, w, succ), 3.8775, gaining +0.0004, under the rule, so
    selection stops at one pass;
  - that candidate is again an independent operation; candidates reading p1 do not come
    near (`docs/tables/wg-002-select-identity-100k.txt`; pass 2 took 3.6 hours in Python).
- **Composition through the identity graph fails at both sizes.**

## Full refit on dev (select split), `composite.py`

| arm | 10,000 | 100,000 |
|---|---:|---:|
| B3 + D | 4.5897 | 3.8090 |
| WG-001 readout, (w, w) | 4.5716 | |
| identity, (w, w, succ) | 4.5740 | |
| identity, (w, c, succ) | 4.5780 | 3.7990 |

- **The writable form keeps most of the readout's gain at 10,000:** 0.0157 of 0.0181.
  Pruning costs the rest.
- **At 100,000 sentences,** identity (w, c, succ) gains 0.0100 on dev.
- The selection-story identity arm included R0's feature distributions; the `wgid`
  component does not. They are not the same architecture.

Tables: `docs/tables/wg-002-*.txt`; the first decoder runs are `wg-002-select-*-rev1.txt`.
