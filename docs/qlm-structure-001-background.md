# STRUCTURE-001 background: what the transformer interpretability record actually shows

These are notes, not a protocol. The design proposals for STRUCTURE-001 and RELATIONS-001 cite
earlier GPT-OSS and Gemma experiments. This file checks those citations against the experiment
registry (chuk-experiments, audit-corrected records) before they shape the Q-LM design. It was
written on 2026-11-29.

| Claim in the proposals | What the registry says | Record |
|---|---|---|
| "Gemma syntax probes: syntactic information decodable in layers 0-4." | **Demoted.** Part of speech lives in token identity: an embedding-only probe scores 0.881, and the peak at L4 is 0.933. Across 34 layers the range is about 0.12, most of it present before any layer runs. Layers *modulate* part of speech by about 5%; they do not compute it. On ambiguous function words, context adds +0.12 to +0.19 over the embedding. | `grammar-01-g1-pos-probe-at-every-layer` |
| "WordNet relations in an early band (L0-13)." | **Refuted.** Under gate-dispatch, WordNet-typed prompts score a 0.0 hit rate at L0-L18 and peak at L27 (0.375), the same zone as factual lookups. | `shannon-83-parallel-multi-band-layer-sweep` |
| "Relational signals strongest around layers 21-29." | **Supported, with a bound.** 844 WordNet-typed features: 40% at L21-29 and 19% at L30-33. By relation: hypernym 379, derivation 302, synonym 147, meronym 9, antonym 5. The bound: these were probed with bare-entity templates, so this is a *token-triggered inventory*, not evidence that the features respond to relational context. | `larql-wn-2026-05-full-depth-census` |
| "Structure is built before higher computation." | **One clean positive.** Subject-verb agreement across an attractor, under vocabulary leave-one-out: chance at L0, 0.82 at L4, 0.98 at L7. Pre-subject controls are at chance in 136 of 136 cells. **Attention carries it and the FFN does not**; 3 of 8 heads at L0 write it. This is genuine structural computation that token identity cannot supply. | `grammar-04-g3-long-distance-subject-verb-agreement` |
| "76-81% of grammatical grouping improvement occurs at FFN steps." | **Not found** in the registry under the searches tried ("grammatical grouping FFN attention", "grammatical clustering layers"). It sits in tension with grammar-04, where the FFN carries no agreement signal. Treat it as unverified until its source is found. | — |
| "GPT-OSS: antonym routing at L4, synonym classification at L10 (100% generalisation), analogy at L13, negation at L17." | **Not found** in the registry under the searches tried (synonym, antonym, negation, gpt-oss synonym). The nearest is OLMoE expert specialisation: syntactic token-type patterns specialise strongly (up to 73%), and semantic relations (synonym, antonym, analogy) measurably but *more weakly*. | `chuk-mlx-moe-expert-patterns` (OLMoE, not GPT-OSS) |

## What this implies for Q-LM

1. **A structural arm must beat token identity, not just show structure.** grammar-01's failure
   mode applies directly. Q-LM's word identity and its embeddings already carry most category
   information. STRUCTURE-001 needs a control that the structure must beat, the analogue of
   vocabulary leave-one-out. A learned class is worth something only if it predicts beyond the
   word itself, for example on rare words, unseen contexts or held-out vocabulary.
2. **The one robust structural result is carried by routing across distance.** In grammar-04,
   subject number moves from the subject, past a distractor, to the verb. That is
   structure-informed *addressing*, the proposal's S→E arm. It is not evidence for a separate
   grammar stage before the block.
3. **Lexical relations sit late and are token-triggered** in what has been measured. That argues
   against relation types as a first stage. RELATIONS-001 should test relation *identity in
   context*, with held-out pairs, before building on it.

This doesn't argue against STRUCTURE-001. Its first diagnostic, a mixture of the early lexical
models with FBLOCK on the select split, needs none of these claims. It asks whether the two
families carry complementary predictive information.

## The earlier structural machinery on natural language (survey, 2026-11-29)

**The grammar learner** (`src/subst.rs`, with the prefix parser `src/prefix.rs` and `src/ktails.rs`):
- It does have an incremental prefix parser. A `Reading` holds a distribution over categories after
  each prefix, so a per-position state exists in principle.
- On TinyStories it does not generalise (`docs/results-qlm-scale-001-tinystories.md`):
  - whole-sentence contexts almost never recur;
  - at 100k sentences, 5.37M categories (81-94% never merge), 49M rules, 13.8 GB;
  - the dense closure grows as categories squared;
  - unseen words get no state.
- The designed fixes were never built: bounded contexts, phrase promotion, sparse prediction.
- Its demonstrated strength is synthetic grammars (QLM-005, EQUIV-001).

**The HMM roles (S1)** (`v5/hmm.py`, `data-ts/hmm-100000-50.npz`):
- 257 states; the forward posterior after each token. Entropy is 0.31-0.40 bits, so nearly hard.
- Probed (`docs/tables/block-001-hmm-probe.txt`):
  - noun and verb uses of the same word get distinct roles in 7 of 7 cases;
  - subject number on was/were and is/are in 12 of 12 pairs at 100k.
- Predictive value inside the lexical models is small: −0.006 bits at 100k. It largely duplicates
  the n-grams. S3 role conjunctions: none passed.
- This is the cheapest existing *per-occurrence* structural state. Held-out vocabulary would need
  an emission back-off, because `wid[w]` raises on unseen words.

**Implication.** The first test of contextual structure on natural language should use the HMM
roles, not the grammar learner: per-occurrence role states inside the embedding-native block,
which lacks the n-grams that made them redundant before. Scaling the grammar learner to natural
language is a separate, larger engineering problem.
