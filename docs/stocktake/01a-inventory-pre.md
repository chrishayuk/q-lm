# Inventory A: pre-training mechanisms (2026-12-08)

**Sources.** **qlm** is q-lm, branch `pre/overnight-2026-12-07`. **arch** is q-lm-arch, branch `arch/2026-12-07-binding`.
Result docs are under `docs/`. The column "graph role" places each mechanism in the target architecture
(03-target-architecture.md).

**The cr1-em chain** (`arch/v6/lamdev.py:load`):
- **Order, outermost first:** collread → numread (+ boolread) → spell → ctx_state → g_new mask → ngram (KN5) → engine.
- **Engine:** the checkpoint `ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xLR` plus `bnd005-dv3-ro100k.npz`. That file holds the story read, the interaction block and the refit readout.
- **Not in the chain:** the eptr entity read, the sharpness gate and no-repeat.

| # | mechanism | where | evidence | limits / negative | status | graph role | recommendation |
|---|---|---|---|---|---|---|---|
| 1 | Learned grammar (inside–outside) | qlm results-qlm004/005 | deeper bits 3.25 / 2.91 / 2.27 vs Llama 3.45–4.43 | 584,876 rules, 15.5 GB on TinyStories | superseded | – | archive (qlm-grammar out of the workspace) |
| 2 | PPMI/SVD embeddings, k-means classes | qlm v2/classes.py, v6/embed.py | 100k 4.1341 → 4.0583 | the embedding fit is not ported | active (feeds FBLOCK and slot classes) | node representations (model graph) | retain; port the fit |
| 3 | Hierarchical abstraction passes | qlm v2/hier.py | "no gain beyond ensembling" | – | superseded | – | archive |
| 4 | Composite / similar-history keys | qlm v2/keys.py | −0.035 | arm B missed the criterion | superseded | – | archive |
| 5 | Counted association attention | qlm v2/attn.py | "adds nothing" | – | superseded | – | archive |
| 6 | Story caches B3 | qlm v2/composite.py | all data 3.6860 → 3.5143 | – | superseded by #23 | – | archive |
| 7 | Learned binding D (lift, two reads) | qlm v2 | −0.016 confirm3 | small | superseded | – | archive |
| 8 | **v3 runtime: address → read → transform → write, learned programs, STOP** | qlm v3/runtime.py, learn.py, policy.py | with learned STOP, 8 passes solve 2–7 hops including unseen 7 | synthetic typed worlds | superseded | **the cycle itself**, with a learned stop | reconsider as the loop of the target |
| 9 | Soft routing, latent conditions | qlm v3/softroute.py | calibration only | – | superseded | weighted selection | archive |
| 10 | STATE-001 computational state | qlm v3/state.py | 0.378 → 0.733; wrong grounding → 0.000 | "seven" never learned | superseded | grounded constraints | archive (keep the lesson) |
| 11 | Working graph (lift passes, written features) | qlm v4/wgraph.py; qlm-wgraph | pass 1 −0.0083 | re-addressed writes 0.0000 to +0.0003 | experimental, unused | **substrate to extend** | reconsider as the typed working graph |
| 12 | Graph-state decoder (WG-002) | qlm v4/decoder.py | −0.0100 | "gains nothing" | superseded | – | archive |
| 13 | Conjunctions as graph FFN (WG-003), S3 rules | qlm v4/conj.py, v5/s3.py | −0.0178 (sentence starts only) | 17.7M pairs, no gain | superseded | – | archive |
| 14 | HMM contextual roles (H1, K2) | qlm v5/hmm.py; qlm-block hmm/role | H1 −0.105 at 10k | the cross-sentence filter is a prototype | active | token-node feature (role) | retain |
| 15 | Signed log-linear decoder | qlm v5/loglinear.py; qlm-wgraph decoder | 4.0236 → 3.9832 | not on the shipped path | superseded | readout | archive (its lesson recurs in KN5) |
| 16 | S2 counted content attention | qlm v5/s2*.py | 3.9555 | not ported | superseded by #18 | – | archive |
| 17 | **FBLOCK** (embed → band address → read → memory → readout) | qlm v6/fblock.py; qlm-block | F1 100k 5.016 | gap to the attention comparator +0.84 | active, engine core | addressing over token nodes + readout | retain |
| 18 | **Learned attention step** (bilinear band/content, local credit) | qlm v6/attnlearn*; qlm-block fit/attention | −0.1595 at 100k | gap to TF-ATT-4 +0.471 | active | **bilinear Address scorer** | retain |
| 19 | Penalised soft-tied readout | qlm v6/pread.py; readout::linear | −0.054 / −0.073 on retrieval tokens | neutral overall | active | readout | retain |
| 20 | Cooperative attention (FR), K4 role | qlm v6/coop_attn.py | FR −0.020, +K4 −0.031 | one round | active | learning (address + readout) | retain |
| 21 | Value tables by graph walk (REP-001) | qlm v6/rep001.py; fit::values | +0.0478 (worse) | – | in engine, unused | – | archive |
| 22 | Value transforms H2x / H2xL | qlm v6/gen003.py; g3H2xL | story 4.0661 → 3.8904 | copy is "a decision problem" | active (base) | Transform on read values | retain |
| 23 | Story memory (cache, PMI triggers, signed correction) | qlm v6/refit_h1k4.py (+5 copies); qlm-block story | 4.1611 → 4.0819 | cache collapses in generation | active | contextual graph state (story nodes) | retain; consolidate the copies |
| 24 | Sentence-opening prior | qlm GEN-001; story-open | "once" −4.37 | – | active | readout term | retain |
| 25 | Copy pointer, entity slots (ENTITY-SLOT-001) | qlm v6/bind_night.py | 53% / 37% of the oracle gain | subsumed by the cache | superseded by #38 | – | archive |
| 26 | TRANSFORM-001 M0 (conjunctions + state-keyed memory) | qlm v6/transform_m0.py | −0.120 at 10k | 976 MB dense | parked | transform | reconsider against #33 |
| 27 | Contextual addressing CA, GEN-004 | qlm v6/ctx_addr10k.py, gen004.py | CA −0.028 | inconclusive; overfits | experimental | contextual keys | reconsider (PRE-01 ARCH-Q/K) |
| 28 | Previous-sentence read PREV / PQC | qlm v6/bnd001.py | −0.0589; agreement .635 → .866 | – | superseded by #30 | – | archive the addressing |
| 29 | INT interaction block | qlm v6/blk001.py; with_interaction | horizon 2.22 → 2.74 | stacked INT 0 | active | Transform (explicit interactions) | retain |
| 30 | Distance-aware story read (dv3) | qlm v6/bnd005.py; with_story_read | 4.0489 → 3.9496 | reads the story as a bag | active | Address over sentence nodes by distance | retain |
| 31 | Readout refit at 100k | spec dv3-ro100k | smoke ppl 33.5 → 29.7 | – | active | learning | retain |
| 32 | Learned contextual keys / mention links (BND-006/007) | qlm v6/bnd006.py | hand-set owner 0.78 | fitted: 0.49–0.50 | superseded | – | archive |
| 33 | **KN5 exact-context memory**, log-linear w 0.3 | arch v6/ngram.py | −0.546 ± 0.009; smoke 29.7 → 20.1 | QA lines cost well-formedness | active | model-graph transition statistics (an efficient table) | retain; drop the QA lines |
| 34 | Mixture variants (PoE, tempering, order 6, keep_copy) | arch v6/ngram.py | keep_copy LAMBADA 1.25% | others negative | redundant | – | archive |
| 35 | Entity consistency (name mask) | arch v6/entcons.py | −0.012 | nouns not covered | active | identity of entity nodes | consolidate into entity nodes |
| 36 | eptr zero-sum copy, two reads (stack5-h2g2) | arch v6/eptr_backend.py | BIND-C γ3 68–75 | not in cr1-em | superseded | – | consolidate into the state read |
| 37 | Copy-mass calibration | arch v6/cal_backend.py | −0.083 | nothing under KN5 | redundant | – | archive |
| 38 | **Contextual slot state** (entity → slot, reverse links, focus, ρ hop) | arch v6/state.py; qlm-block slots | BIND-C 97/84/86/89/89/74; bAbI-where .797 | heuristic entities | active | **entity nodes + relation edges** | retain; migrate first |
| 39 | Counted read gate λ(ctx) | arch v6/state.py stats | TS −0.009 | generation −1.32 | superseded by #40 | weighted selection | consolidate |
| 40 | EM-fitted read weight | arch v6/state_em.py | generation +0.04 ± 0.31 | BIND-C −10 points | active | weighted selection (learned) | retain |
| 41 | QA component | arch v6/qacorpus.py | fresh QA 21.6 | should leave KN | active | corpus | retain (state statistics only) |
| 42 | Open-vocabulary spelling | arch v6/openvocab.py; qlm-block spell | LAMBADA 1.3 → 4.5 | – | active | readout (expression of out-of-vocabulary values) | retain |
| 43 | **Quantity state + latent-derivation selector** | arch v6/numop.py; qlm-block quantity | SVAMP 17–18.7% | GSM8K ~0.3% genuine | active | **quantity nodes + transform selection** | retain; migrate |
| 44 | Operation read and gate | arch v6/numread.py | arithmetic 90.2 / 90.5 | +0.65 GB RSS | active | readout of result nodes | retain |
| 45 | Boolean read | arch v6/boolread.py; qlm-block compare | bAbI 18.0 → 34.0 | supplied 0.4 threshold | active | Transform (comparison) → result node | consolidate |
| 46 | Collection read | arch v6/collread.py | bAbI 37.4 | task choice test-informed (disclosed) | active | **collection edges** (holds) | retain; migrate |
| 47 | Sequential state transitions (ARCH-050) | arch v6/seqstate.py | dev 73.0 vs 57.3 | transfer negative | experimental | successive transforms | reconsider inside the cycle |
| 48 | In-context adaptation, depth features | arch numop | SVAMP-train 20.0 → 23.3 | GSM8K negative | experimental | learning | reconsider |
| 49 | INTEG bridge (address → bind → execute) | arch v6/integ/; call_operation | held-out 29.9 vs 13.7 | addressing 30% | experimental | **capability nodes** | retain as the integration test |
| 50 | Generation surface terms | arch v6/norepeat.py etc. | no-repeat +0.47 | others null; "exhausted" | mostly superseded | – | archive; event state should replace no-repeat |
| 51 | Induction copy | arch v6/induct.py | ±0.02 | – | superseded | – | archive |
| 52 | PRE-02 next-sentence tilt | arch v6/pre02.py | latent oracle 0.71 | learned predictor at chance | experimental | – | reconsider |

**Duplicates in this area:**
- copy and cross-sentence reads: 6 (#6, 23, 28, 30, 36, 38);
- copy calibration: 3;
- counted gates: 5;
- entity detection: 5 (entcons, state, scene, collread, numop binding);
- operation selection: 4 (numop, seqstate, INTEG naive Bayes, MID-GROUND);
- exact-context counts: 2 (KN5, M1b);
- lift tables against PMI triggers.

**Not found.** No q-lm reference was found for the engine's span-copy module. It may be the eptr read (#36), but that is unconfirmed.
