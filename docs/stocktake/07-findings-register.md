# Research findings and open hypotheses (2026-12-08)

The sources are the inventories (01a, 01b), the graph-native review, and the result documents they cite. **E** means
established, with the number and source. **H** is a hypothesis. **N** is a negative result: do not re-run it.

## Established

| id | finding | evidence |
|---|---|---|
| E1 | Exact execution over typed state is reliable and verifiable | 1,640/1,640 Rust/Python outcomes; 9 Lean proofs; acquired-only execution of 1,000 gold expressions all exact |
| E2 | Programs can be acquired from I/O by exact search and then reused as operations | 10/10 tasks 5/5 (COMPUTE-009); factorial via promotion 5/5 against controls 0/5; CONFIRM-009 sealed 8/10 |
| E3 | Independently acquired libraries merge losslessly by content identity and solve tasks neither solves alone | M1/M2: 12,000 executions identical; M3: scale 5/5, far 4/5 against 0/5 alone |
| E4 | Capability selection works when candidates are executed against the current state | MID-ADDRESS sealed 38/48 (oracle 39), against 17 for static/full library |
| E5 | Independently learned semantic effects compose without refitting | SEM-001/002 0.912 / 0.856; 72,970 acquired calls, 0 native |
| E6 | Successive address/read passes solve multi-hop typed tasks with a learned stop | v3 loop: 2–7 hops including unseen 7 |
| E7 | Explicit entity state (slots) is the strongest binding mechanism we have | BIND-C 97/84/86/89/89/74; bAbI-where .797/.699/.397 |
| E8 | Exact-context memory gives the largest language-modelling gain we have | KN5 −0.546 bits; smoke perplexity 29.7 → 20.1 |
| E9 | Learned bilinear attention with local credit improves prediction but stays short of transformer attention | −0.1595 at 100k; gap +0.471 bits to TF-ATT-4 |
| E10 | Given the gold operations, exact execution solves most word problems | B1 SVAMP-train 98.4 / GSM8K-train 70.4 (acquired); C 58.3 / 4.1 |

## Negative (do not re-run)

| id | finding | evidence |
|---|---|---|
| N1 | Re-addressing written statistical features gains nothing | WG-001/003 0.0000 to +0.0003 bits; 17.7M lift pairs, no gain |
| N2 | Frozen contextual states add nothing over words for grounding | GROUND-REPR "not shown" |
| N3 | Static or pair capability scoring fails beyond two calls | 2/2/0 at 12/16/16 |
| N4 | More data alone does not fix semantic recognition | SEM-010: 0.627 → 0.595 at 1,600 stories |
| N5 | Local decoding and surface terms for generation are exhausted | ARCH-019 to 029 null or negative |
| N6 | Cumulative acquisition does not accelerate by itself | CURRICULUM-001: 50/192, no acceleration |

**Also do not re-run** (detail in 01a and 01b):
- Z3 black-box calls and splicing;
- stacked INT and a second attention block;
- linear KN mixes;
- copy calibrations under KN5;
- SEM-005, 007, 008-calibrated and 011.

## Reconciling apparent conflicts

1. **The statistical graph failed (N1), but typed traversal works (E6, E4).**
   - The difference lies in the nodes and values, not in the cycle.
   - Writes of uncertain features into an already-saturated statistical predictor carry no new information.
   - Writes of exact results, entities and relations do carry new information.
   - So the target graph must hold exact typed state: architecture 03, §2.
2. **Attention binding is weak (E9), but slots bind well (E7).**
   - Addressing by identity (exact) beats addressing by similarity (bilinear) for binding.
   - Both remain Address implementations. The schedule should prefer exact addressing where identity exists.
3. **Execution confirms selection in mid-training (E4), but at inference we have no gold answer.**
   - E4 checks candidates against task examples.
   - At inference, the confirmation must come from types, definedness, constraints and consistency with the state.
   - Whether that is enough is open: H2.
4. **Sequential state helps on authored data but does not transfer (ARCH-050).**
   - The failure is grounding (which mentions are transitions), not composition.
   - This is the same lesson as STATE-001: grounding is the bottleneck.
5. **Generation coherence fails while scoring improves.**
   - No state carries progression: PRE-01 has progression at chance and story identity learned.
   - Events and goals are absent from the state.
   - This is architectural: there are no Event or Goal nodes.

## Open hypotheses

| id | hypothesis | test |
|---|---|---|
| H1 | Shared graph state improves capability addressing beyond a standalone lexical classifier | gate G3 (08): INTEG-003 classifier against static semantic, graph-state and post-transform addressing; controls with writes off and shuffled representations; fresh paraphrases, counterfactuals, unfamiliar compositions |
| H2 | Type, definedness and constraint checks against the state can stand in for example-based confirmation at inference | part of G3: measure the precision of the filter without gold |
| H3 | Event and goal nodes in the working graph carry progression and improve coherence | after C5; PRE-01-style progression probes |
| H4 | Results written as nodes improve multi-step reasoning over the private recomputation | after C7; GSM8K/SVAMP **train** (dev) depth-2 items |
| H5 | A learned schedule and stop generalise as in the v3 loop when the state is typed | last; synthetic and then bAbI dev |

## Architectural, data, learning or implementation?

| problem | nature |
|---|---|
| no shared state or identity | **architectural** (this plan) |
| capability addressing from language (30% held-out) | learning and data, then architectural (H1) |
| grounding of quantities and operations | data and learning (authors, wording breadth) |
| coherent generation | **architectural** (no event or progression state) plus learning |
| knowledge (LAMBADA, ARC) | data and scale |
| unstated quantities (about 40% of GSM8K) | knowledge, which needs model-graph facts |
| integer-only capability domain | implementation (signed and rational domains in mid-training) |
| test-informed design choices, lineage gaps | process (05) |
