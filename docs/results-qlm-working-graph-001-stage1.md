# Results: QLM-WORKING-GRAPH-001, stage 1 (first prototype)

Against [qlm-working-graph-001-plan.md](qlm-working-graph-001-plan.md).
Code: `v4/wgraph.py`, `v4/run_select.py`, and the `wg=` component in
`v2/composite.py`. Tables:
[tables/wg-001-select-10k.txt](tables/wg-001-select-10k.txt),
[tables/wg-001-stage1-10k.txt](tables/wg-001-stage1-10k.txt).

## Corrections before these numbers

- **The first in-mixture run was stopped** before it finished, and is not
  reported. The exploratory 0.079-bit "composition gain" from the first
  selection is withdrawn.
- **Fixes after review:**
  - writes keep their absolute evidence strength (weights are scaled
    down, never up; pruned mass is recorded);
  - the index has no duplicates, and pruned features leave it;
  - the 4,096-node addressing window is enforced (a benchmarking
    constraint; it never binds here);
  - an accumulated-state prediction option;
  - selection fits its mixture weight on half of the held-out stories
    and scores on the other half, split by whole story.
- **Causality:** the leakage check covers the working graph: no probability
  changed when later text changed (105 checks, seven components).

## The selection (10,000 sentences; 150 counting stories, 30 held-out)

Greedy, by held-out gain over a story bigram cache:

| pass | kept | held-out bits | gain |
|---|---|---:|---:|
| 1 | (w, ss) | 6.5613 | 1.440 (over the cache alone, 8.0018) |
| 2 | (p1, p1b) | 6.3862 | 0.175 |
| 3 | (p2, p2b) | 6.3334 | 0.053 |

Passes 2 and 3 address with pass 1's written result against features pass
1 wrote backwards onto earlier nodes. The selection chose composition and
revision on its own.

## In the full mixture (10,000 sentences, select split)

| arm | bits per token | vs B3 + D |
|---|---:|---:|
| B3 + D | 4.5897 | |
| + working graph, 1 pass | 4.5897 | 0.0000 |
| + 2 passes | 4.5897 | 0.0000 |
| + 3 passes | 4.5897 | 0.0000 |
| + 3 passes, accumulated prediction | 4.5897 | 0.0000 |
| + 3 passes, frozen (no backward writes) | 4.5897 | 0.0000 |
| + B: independent (w, ss) and (w, w), original features | **4.5743** | **−0.0154** |

Costs, for the added components:
- 1.8 ms per token for 1 pass; 9.1 for 2; 11.4 for 3;
- peak memory 1.2 to 1.3 GB.

## Against the criteria

- **The working graph helps: FAILS.** No working-graph arm improves on
  B3 + D at all; the mixture gives it no weight.
- **Composition helps: FAILS** (no arm differs).
- **Revision helps:** not testable here, since every arm is at B3 + D.

## Why

The selection scored candidates against the wrong baseline: a story bigram
cache alone.
- It kept the operation that best replaces retrieval: (w, ss), which
  addresses earlier nodes by their sentence.
- B3's caches already do that.
- Passes 2 and 3 were then built on a first pass the full model does not
  need.

Credit assignment must measure an operation's gain on top of the model it
will join. That is the main lesson of stage 1.

## A finding from the control, not yet a result

Arm B includes (w, w): the current word addresses individual earlier
occurrences through a node-level lift table.
- On top of B3 + D it gains 0.015 bits. That is less than D itself added
  at this size (0.020 over B3), but it comes on top of D. (An earlier
  version of this document said "more than"; corrected.)
- It is not yet attributed: (w, ss) and (w, w) need to be tested apart.
- It came from a control, not from the registered selection. It counts
  only if a selection made against the full model picks it, and it
  confirms.

## Next (stage 1, revision 2, to be planned before running)

- **Selection against the full model:** each candidate's held-out gain is
  measured with the B3 and D components present, on held-out training
  stories.
- **Then the same arms,** with the frozen and independent controls.

## Revision 2: selection against the full model

Plan: `docs/qlm-working-graph-001-plan.md`, revision 2.
- The full model (B3 + D at 10,000 sentences) is frozen. Its probabilities
  on the selection stories are dumped once (`composite.py --dump`).
- The selection stories are whole training stories from sentence 300,000
  onward (`tools/sel_prep.py`, `data-ts-sel/`).
- Code: `v4/select2.py`. The shared walk agrees with wgraph's
  one-at-a-time code to 3e-16 (`--check`). The check covers candidates
  that read current-node and backward written features at passes 2 and 3.

**A correction during the run.** The first selection-story builder cut
the last story of blocks 2 and 3 (keeping 9 of 13 sentences and 26 of 50),
although the plan says whole stories. It was rebuilt with whole stories
only, and the dump and greedy selection were rerun. The first runs are in
`docs/tables/superseded/`, and none of their numbers are used below. On
the truncated stories, (c, w) and (w, w) tied at pass 1, and greedy took
(c, w). The beam run was stopped on the truncated data and not rerun (see
"Composition" below).

**Selection (greedy, corrected stories; `docs/tables/wg-001-rev2-select-greedy.txt`).**
- The full model alone scores 4.6168 bits on the scoring stories.
- Pass 1 keeps (w, w): 4.6086, a gain of 0.0083.
- (c, c), (c, w) and (w, c) gain less. Every candidate addressed by
  position, (w, ss) included, gains exactly 0, with a mixture weight of 0.
- Pass 2: no candidate beats (w, w) alone, so selection stops at one pass.

**On the select split, 10,000 sentences, full joint refit.**

| arm | bits per token | vs B3 + D | 0–1 | 2–4 | 5+ |
|---|---:|---:|---:|---:|---:|
| A: B3 + D | 4.5897 | | 5.0225 | 4.5741 | 4.4866 |
| S: + (w, ss) alone | 4.5897 | 0.0000 | 5.0225 | 4.5741 | 4.4866 |
| + (c, w) (pass 1 on the truncated stories) | 4.5745 | −0.0152 | 4.9636 | 4.5732 | 4.4772 |
| stage-1 control: (w, ss) and (w, w) | 4.5743 | −0.0154 | | | |
| **W = G-full: + (w, w)** | **4.5716** | **−0.0181** | 4.9592 | 4.5691 | 4.4751 |

Tables: `wg-001-rev2-ablations-10k.txt` and `wg-001-rev2-greedy-10k.txt`.

**Against the criteria.**
- **Selection finds a complementary operation: passes.** (w, w) gains
  0.0083 on the scoring stories.
- **The working graph helps: passes on select.** W is 0.018 below A. It is
  not yet confirmed: confirm4 is held for the architecture meant for
  confirmation.
- **Composition helps: fails.** No second pass beats one pass.
- **Revision helps:** not testable with one pass.

**The control's gain is entirely (w, w).** (w, ss) adds exactly nothing,
and adding it to (w, w) makes the result slightly worse.

**Composition.** The graph predicts from its last pass only, so a second
pass replaces the first pass's prediction instead of adding to it. In the
stopped beam run, every surviving two-pass composition ended in an
operation that reads only original features: a single operation in
disguise. Second passes that read the first pass's writes all lost to
(w, w) alone. The nearest, (p1, w), lost by 0.0007. This is what
WORKING-GRAPH-002, a decoder over the accumulated state, addresses.

**What (w, w) learned** (its lift table at 10,000 sentences, counted on
the 300 lift stories: 40,182 pairs, of which 721 are self-pairs).

- **Not self-addressing.** Self-pairs carry large lifts ("the" to earlier
  "the" 8.8, END to END 6.2), but the self-pair-only control (`wgself=w:w`,
  the 721 self-pairs alone) scores 4.5899 against A's 4.5897: no gain, and
  no gain at sentence starts (5.0238 against 5.0225). An earlier reading
  of this table, that the self-pairs carried the gain, was wrong.
  Table: `wg-001-rev2-selfpairs-10k.txt`.
- **At sentence starts, it retrieves the story's subjects.** The query
  there is END, and END's lifts go to words whose earlier successors tend
  to open sentences:
  - "named" (9.3) and "called" (5.2): "a girl named Lily" retrieves "Lily";
  - ",", "when", "but", "so", "then", "as" (2.5 to 9.2): what followed them
    earlier, usually "she", "he" or a name, predicts who opens the next
    sentence.
  This is where the sentence-start gain comes from: a learned read of who
  the story is about. It is still not coreference.
- **"she" to "lily" has no lift.** The successor readout cannot express
  coreference: what followed "lily" does not predict what follows "she".
- **The highest lifts are rare pairs with few trials** ("he" to "paul"
  19.0), probably noise.
