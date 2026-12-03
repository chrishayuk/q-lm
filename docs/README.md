# Documents

Where things are, and where new things go. Documents keep their paths: results, protocols and
scripts refer to them by path, and some are pinned by hash.

| place | holds | new work |
|---|---|---|
| `docs/*-protocol.md`, `docs/*-plan.md` | protocols and plans, written before the run | here |
| `docs/results/` | results from late November 2026 on | here |
| `docs/results*.md` | earlier results | no new files |
| `docs/mid/` | the mid-training and compute programmes, with their tables | here |
| `docs/architecture/` | code review and prototype inventory | here |
| `docs/tables/` | raw tables and logs that results rely on | commit with the result |
| `docs/tables/weights/` | small saved readout weights | commit with the result |
| `docs/stories/` | generated text and its metadata | commit with the result |
| `docs/families/` | constructed word families | |
| `runs/` (not in git, except launch scripts) | machine-local working output | copy what a result cites into `docs/` |

Data: `data/` ([index](../data/README.md)). Records written before 3 December 2026 name the old
folders: `data-<x>` is now `data/<x>`, and the original `data/` is `data/base/`.

Code: `v2` to `v6` are the successive research versions (`v6` is current), `mid` is the compute and
mid-training work, `transformer` holds the labelled neural comparators, `tools` holds utilities.

## Protocols

- [QLM-ATTENTION-GAP-001: why does one attention head get more from context than Q-LM's reads?](qlm-attention-gap-001-protocol.md)
- [QLM-ATTENTION-LEARN-001: can attention be learned against predictive utility?](qlm-attention-learn-001-protocol.md)
- [QLM-ATTENTION-LEARN-002: content against position in learned attention](qlm-attention-learn-002-protocol.md)
- [QLM-ATTENTION-LEARN-003: query-dependent band attention](qlm-attention-learn-003-protocol.md)
- [QLM-ATTENTION-SCALE-001: does predictively learned attention close the 100k gap?](qlm-attention-scale-001-protocol.md)
- [QLM-CONTEXT-001: how much context can the block use?](qlm-context-001-protocol.md)
- [QLM-GENERATION-001: does learned attention's predictive gain show in generated sentences?](qlm-generation-001-protocol.md)
- [QLM-LEARNING-CURVE-001: why Q-LM gains less from more data (protocol)](qlm-learning-curve-001-protocol.md)
- [QLM-NAME-RECALL-001: does the read recall *which* name, or only that a name comes next?](qlm-name-recall-001-protocol.md)
- [QLM-NAME-RECALL-002: where does identity-specific recall fail: addressing, routing, value or readout?](qlm-name-recall-002-protocol.md)
- [QLM-NAME-RECALL-003: does a readout tied to the word vectors decode the name the read carries?](qlm-name-recall-003-protocol.md)
- [QLM-REPRESENTATION-001: learning value representations by walking the read graph](qlm-representation-001-protocol.md)
- [QLM-ROLE-001: contextual occurrence roles in the embedding-native block](qlm-role-001-protocol.md)
- [QLM-STORY-CONTEXT-001: what does one block do with the rest of the story?](qlm-story-context-001-protocol.md)
- [QLM-STRUCTURE-001 stage 1: do the lexical and embedding-native families carry complementary information?](qlm-structure-001-protocol.md)

## Plans

- [LARQL-QLM-001 plan: does the transformer keep depth and suppress it?](larql-qlm-001-plan.md)
- [LARQL-QLM-ENRICH-001 plan: is the fact looked up at the entity's position?](larql-qlm-enrich-001-plan.md)
- [LARQL-QLM-EXTERNAL-001 plan: an external graph driven by the model's own state](larql-qlm-external-001-plan.md)
- [LARQL-QLM-FFN-001 plan: which components build the grouping, causally?](larql-qlm-ffn-001-plan.md)
- [LARQL-QLM-GROUP-001 plan: do transformers group words as the grammar does?](larql-qlm-group-001-plan.md)
- [LARQL-QLM-RESOLVE-001 plan: does the late feed-forward retrieve the fact, and can an external table stand in for it?](larql-qlm-resolve-001-plan.md)
- [LARQL-QLM-SEM-001 plan: does a fact have a state of its own, apart from its wording?](larql-qlm-sem-001-plan.md)
- [LARQL-QLM-TRANSPORT-001 plan: what moves from the entity to the answer position, and how](larql-qlm-transport-001-plan.md)
- [QLM-ARCH-001 plan: which part of the architecture carries depth?](qlm-arch-001-plan.md)
- [QLM-ATTENTION-001 plan: graph-native attention, learned without backpropagation](qlm-attention-001-plan.md)
- [QLM-BLOCK-001 plan: one graph-native block that builds sentences](qlm-block-001-plan.md)
- [QLM-BLOCK-001 S2 plan: content-based attention inside the sentence](qlm-block-001-s2-plan.md)
- [QLM-BLOCK-001 S3 plan: transformation, constructing new features in the node state](qlm-block-001-s3-plan.md)
- [QLM-BLOCK-PARITY-001: what does one Q-LM block lack against one transformer block?](qlm-block-parity-001-plan.md)
- [QLM-EMBED-001: a learned feature space, without neural networks](qlm-embed-001-plan.md)
- [QLM-EQUIV-001 plan: equivalence that needs evidence, or depends on role](qlm-equiv-001-plan.md)
- [FBLOCK-TRACE-001: learning from the computation's own history (graph-native credit assignment)](qlm-fblock-trace-001-plan.md)
- [QLM-INCR-001 plan: learning more without relearning everything](qlm-incr-001-plan.md)
- [QLM-KEY-001 plan: learned addressing (which keys to construct), without backpropagation](qlm-key-001-plan.md)
- [QLM-LINGUISTIC-001 plan: measuring linguistic competence directly](qlm-linguistic-001-plan.md)
- [QLM-RELATION-001 plan (draft): bindings, relations and layered graphs](qlm-relation-001-plan.md)
- [QLM-SCALE-001 plan: how does the learner's cost grow?](qlm-scale-001-plan.md)
- [QLM-SEMANTIC-001 plan: learning relations, not just grammar](qlm-semantic-001-plan.md)
- [QLM-SOFT-ROUTING-001 plan: keep uncertainty over operations](qlm-soft-routing-001-plan.md)
- [QLM-STATE-001 plan: contextual computational states](qlm-state-001-plan.md)
- [QLM-TINYSTORIES-V3-001 plan: does learned computation improve v2 on TinyStories?](qlm-tinystories-v3-001-plan.md)
- [QLM-TOKEN-001 plan: learned representational units (separate track)](qlm-token-001-plan.md)
- [Q-LM v2 plan: a hierarchical, non-destructive, sparsely executed graph learner](qlm-v2-plan.md)
- [Q-LM v3 plan: a learned computational runtime (address, read, transform, write)](qlm-v3-plan.md)
- [QLM-WORKING-GRAPH-001 plan: a graph-native working state (Q-LM v4 candidate)](qlm-working-graph-001-plan.md)
- [QLM-WORKING-GRAPH-002 plan: a decoder over the accumulated graph state](qlm-working-graph-002-plan.md)
- [QLM-WORKING-GRAPH-003 plan: conjunctions, a first graph-native FFN](qlm-working-graph-003-plan.md)
- [QLM-005 plan: independently generated grammar families](qlm005-plan.md)

## Results

- [Results: the depth gap is the transformer's, not transformers'](results-architectures.md)
- [Results: LARQL-QLM-ENRICH-001, where the fact is looked up](results-larql-qlm-enrich-001.md)
- [Results: LARQL-QLM-EXTERNAL-001, an external graph driven by the model's own state](results-larql-qlm-external-001.md)
- [Results: LARQL-QLM-GROUP-001, grouping inside the transformers](results-larql-qlm-group-001.md)
- [Results: LARQL-QLM-RESOLVE-001, where the answer forms, and editing a fact from outside](results-larql-qlm-resolve-001.md)
- [Results: LARQL-QLM-SEM-001, version-2 worlds](results-larql-qlm-sem-001-v2.md)
- [Results: LARQL-QLM-SEM-001, version-3 worlds (relation of the same type, recombined query)](results-larql-qlm-sem-001-v3.md)
- [Results: LARQL-QLM-TRANSPORT-001, how the entity reaches the answer position](results-larql-qlm-transport-001.md)
- [Results: QLM-ARCH-001, which part of the architecture carries depth](results-qlm-arch-001.md)
- [Results: QLM-ATTENTION-001, counted association attention adds nothing; where the transformer's lead is](results-qlm-attention-001.md)
- [QLM-BLOCK-001: why the decoder helps, and what multi-head addressing changed](results-qlm-block-001-decoders.md)
- [QLM-BLOCK-001 interim results](results-qlm-block-001-interim.md)
- [QLM-BLOCK-001 S2-joint results (100,000 sentences)](results-qlm-block-001-s2joint.md)
- [QLM-BLOCK-001 S3.0: conjunction rules (plan revision 3)](results-qlm-block-001-s3.md)
- [Results: QLM-EQUIV-001 on the left family (arms A and C′)](results-qlm-equiv-001-left.md)
- [QLM-FBLOCK v0: the embedding-native block at 100,000 sentences](results-qlm-fblock-001.md)
- [Results: QLM-KEY-001, arm B (similar histories), and what long context is worth](results-qlm-key-001-b.md)
- [Results: QLM-KEY-001, arms C, D and E (composite keys, learned by held-out utility)](results-qlm-key-001-cde.md)
- [QLM-LINGUISTIC-001 interim results: minimal pairs](results-qlm-linguistic-001-interim.md)
- [Results: QLM-SCALE-001, kind 1 (more of the same structures), present learner](results-qlm-scale-001-kind1.md)
- [Results: QLM-SCALE-001, a first TinyStories run of the present learner](results-qlm-scale-001-tinystories.md)
- [Results: QLM-SEMANTIC-001, facts and relations](results-qlm-semantic-001.md)
- [Results: QLM-SOFT-ROUTING-001, keeping uncertainty over operations](results-qlm-soft-routing-001.md)
- [Results: QLM-STATE-001, contextual computational states](results-qlm-state-001.md)
- [Results: QLM-TINYSTORIES-V3-001, learned computation on TinyStories](results-qlm-tinystories-v3-001.md)
- [Results: Q-LM v2, stages E1 to E3 on TinyStories (prototype)](results-qlm-v2-e1-e3.md)
- [Results: Q-LM v2, stage E4 (abstractions as contexts): no gain beyond ensembling](results-qlm-v2-e4.md)
- [Results: Q-LM v3, latent routing conditions (the node's kind never stated)](results-qlm-v3-latent-conditions.md)
- [Results: Q-LM v3.0, the oracle execution runtime](results-qlm-v3.0-oracle.md)
- [Results: Q-LM v3.1, knowledge learned from text (program still supplied)](results-qlm-v3.1-learned-knowledge.md)
- [Results: Q-LM v3.2 to v3.4, programs, routing and stopping learned from examples](results-qlm-v3.2-v3.4-learned-computation.md)
- [Results: QLM-WORKING-GRAPH-001, stage 1 (first prototype)](results-qlm-working-graph-001-stage1.md)
- [QLM-WORKING-GRAPH-002 results: a decoder over the accumulated graph](results-qlm-working-graph-002.md)
- [QLM-WORKING-GRAPH-003 interim results: conjunctions](results-qlm-working-graph-003-interim.md)
- [Results: inside–outside convergence, QLM-004 (pruning), QLM-PERF-001](results-qlm004.md)
- [Results: QLM-005, three independently generated languages](results-qlm005.md)
- [Results: Q-LM-001 and Q-LM-SAMPLE-001, first run (the baseline)](results-run1.md)
- [Results: QLM-002 (qualification) and QLM-003 (a learned grammar)](results.md)

## Architecture, background and notes

- [Q-LM architecture: as it exists, and where it is heading](qlm-architecture.md)
- [QLM-EQUIV-001 arm E: design (draft, not yet built)](qlm-equiv-001-arm-e-design.md)
- [QLM-LEFT-001: why the learner overgenerates on left embedding](qlm-left-001.md)
- [Q-LM milestones (set 2026-11-29, after STRUCTURE-001)](qlm-milestones.md)
- [QLM-REPRESENTATION-001: research notes (not a protocol; nothing pre-registered or run)](qlm-representation-001-notes.md)
- [STRUCTURE-001 background: what the transformer interpretability record actually shows](qlm-structure-001-background.md)

## `results/`

- [QLM-ATTENTION-GAP-001: results at 10k (main arms and addenda B-E)](results/attention-gap-001.md)
- [QLM-ATTENTION-LEARN-001: attention learned against prediction beats uniform aggregation (10k)](results/attention-learn-001.md)
- [QLM-ATTENTION-LEARN-002: content against position in learned attention (10k)](results/attention-learn-002.md)
- [QLM-ATTENTION-LEARN-003: query-dependent band attention (10k)](results/attention-learn-003.md)
- [QLM-ATTENTION-SCALE-001: learned attention at 100k (morning report, 2026-11-30)](results/attention-scale-001.md)
- [Identity and binding session, 2026-12-02 (08:10Z–09:40Z)](results/bind-2026-12-02.md)
- [QLM-BLOCK-PARITY-001: sensitivity controls (stage `controls`, 2026-11-29 21:42Z)](results/block-parity-001-controls.md)
- [QLM-BLOCK-PARITY-001: primary results (stage `primary`, 2026-11-29 18:44Z)](results/block-parity-001-primary.md)
- [QLM-CONTEXT-001: results (closed 2026-11-29)](results/context-001.md)
- [Contextual single-block session, 2026-12-01 20:32Z–22:32Z (exploratory)](results/ctx-2026-12-01.md)
- [Daytime autonomous programme, 2026-12-01 (07:42Z to 15:42Z): consolidated report](results/day-2026-12-01.md)
- [Engine repoint to qlm main, 2026-12-02](results/engine-repoint-2026-12-02.md)
- [QLM-GENERATION-001: learned attention's gain carries into generated sentences (100k)](results/generation-001.md)
- [QLM-NAME-RECALL-001: BC-100k's read does not recall which name; content finds it, distance drowns it](results/name-recall-001.md)
- [QLM-NAME-RECALL-002: distance is not the bottleneck; the value read barely carries the name](results/name-recall-002.md)
- [Overnight capability-discovery run, 2026-12-02 (exploratory)](results/night-2026-12-02.md)
- [SEMANTIC-BRIDGE-001: which frozen base grounds arithmetic phrasings? (overnight 2026-12-02)](results/night-bridge-2026-12-02.md)
- [Night 2026-12-02: sentence-trained Q-LM blocks given the rest of the story (EXPLORATORY, OUT-OF-DISTRIBUTION)](results/night-storyctx-2026-12-02.md)
- [Overnight autonomous research, 2026-12-01 (00:34Z to 04:34Z): morning report](results/overnight-2026-12-01.md)
- [QLM-REPRESENTATION-001A: results at 1k (2026-11-29)](results/representation-001a.md)
- [REP-001D and ROLE-001: interrupted at 20:13-20:15Z on 2026-11-29 (incomplete; criteria unchanged)](results/representation-001d-and-role-001-interrupted.md)
- [QLM-STORY-CONTEXT-001, INTERIM (transformers only): reading earlier sentences helps names and the next sentence, but costs new words and later sentences](results/story-context-001-interim-tf.md)
- [QLM-STRUCTURE-001 stage 1: results (2026-11-29)](results/structure-001.md)

## `mid/`

- [Frozen bases for mid-training](mid/bases.md)
- [MID-COMPUTE-001: acquiring control over a minimal exact machine (2026-12-01, pilot)](mid/compute-001.md)
- [MID-COMPUTE-002: rules that survive counterfactual register states (2026-12-02, pilot)](mid/compute-002.md)
- [MID-COMPUTE-003: generalising rules to unobserved cases, by competing hypotheses and discriminating queries (2026-12-02, pilot)](mid/compute-003.md)
- [MID-COMPUTE-004: acquiring programs from input/output examples alone (2026-12-02, pilot)](mid/compute-004.md)
- [MID-COMPUTE-005: register roles by relational re-binding (2026-12-02, pilot)](mid/compute-005.md)
- [MID-COMPUTE-006: reuse of a library of acquired programs (2026-12-02, pilot, INCONCLUSIVE)](mid/compute-006.md)
- [MID-COMPUTE-007: an abstraction discovered by counting, reused to acquire unseen programs (2026-12-02, pilot)](mid/compute-007.md)
- [MID-COMPUTE-008: hierarchical acquisition by structural composition (2026-12-02, pilot)](mid/compute-008.md)
- [MID-COMPUTE-009: native exact-execution acquisition, against the Z3 reference (2026-12-02)](mid/compute-009.md)
- [MID-COMPUTE-010: reusing an acquired program, spliced (2026-12-02, negative) and promoted (2026-12-03, positive)](mid/compute-010.md)
- [Morning MID run, 2026-12-02 (08:06Z to about 09:37Z): native parity, automatic formal transcription, composition](mid/morning-2026-12-02.md)
- [MID-COMPUTE-011: what calls cost, and what remembering them saves (2026-12-03)](mid/compute-011.md)
- [MID-CONFIRM-009: sealed confirmation of program acquisition (2026-12-03)](mid/confirm-009.md)
- [Engine contracts: defects, qualification and historical assessment (2026-12-03)](mid/compute-engine-contracts-2026-12-03.md)
- [MID-ADDRESS-001: selecting among acquired capabilities (results)](mid/address-001.md); [protocol, frozen](mid/address-001-protocol.md); [diagnosis of the four relevant-only failures](mid/address-001-diagnosis.md)
- [MID-COMPOSE-001: bottom-up composition (protocol, DRAFT)](mid/compose-001-protocol.md)
- [MID-GROUND-001: frozen TinyStories base and acquired operations (design, DRAFT)](mid/ground-001-protocol.md); [first development results](mid/ground-001-dev.md); [G4 seal](mid/ground-001-g4-seal.md)
- [MID-MERGE-001: merging independently acquired capabilities (protocol, 2026-12-03)](mid/merge-001-protocol.md)
- [MID-MERGE-001: results (2026-12-03)](mid/merge-001.md)
- [Overnight mid-training report, 2026-12-03](mid/overnight-2026-12-03.md)
- [Overnight run log, 2026-12-02 (esoteric-35)](mid/overnight-2026-12-02-log.md)
- [Overnight mid-training run, 2026-12-02 (00:58Z to 05:58Z): computational acquisition, generalisation and reuse](mid/overnight-2026-12-02.md)
- [Q-LM mid-training programme](mid/programme.md)
- [Mid-training session 001: exact arithmetic from TinyStories-style problems (2026-12-01)](mid/session-001.md)
- [Mid-training session 002: factored events, and decoding checked against state (2026-12-01)](mid/session-002.md)
- [Mid-training session 003: reasoning over possible worlds (2026-12-01, MID-SEMANTICS)](mid/session-003.md)

## `architecture/`

- [Prototype inventory: q-lm Python against the qlm engine (2026-12-02)](architecture/prototype-inventory.md)
- [QLM codebase review: crates, naming and code placement (2026-12-02, proposal)](architecture/review-2026-12-02.md)
