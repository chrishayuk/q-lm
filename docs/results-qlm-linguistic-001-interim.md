# QLM-LINGUISTIC-001 interim results: minimal pairs

Plan: `docs/qlm-linguistic-001-plan.md`.
- 670 pairs from deterministic templates (`tools/minimal_pairs.py`), TinyStories vocabulary
  only.
- Scored by each model's own sentence probability (`tools/mp_score.py`).
- All models at 100,000 sentences.
- Table: `docs/tables/linguistic-001-minimal-pairs-100k.txt`.

| model | agreement, adjacent (240) | across a phrase, distractor (120) | across a relative clause, distractor (120) | has/have (100) | wanted to + verb (40) | pronoun case (50) | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-LM S0 | 95% | 18% | 50% | 79% | 100% | 100% | 71% |
| Q-LM S1-static | 94% | 17% | 50% | 80% | 100% | 100% | 71% |
| Q-LM S1 | 98% | 17% | 50% | 79% | 100% | 100% | 72% |
| Llama, embeddings only | 93% | 17% | 50% | 90% | 100% | 100% | 72% |
| Llama, FFN only | 98% | 0% | 50% | 95% | 100% | 100% | 71% |
| Llama, attention only | 90% | 18% | 49% | 70% | 100% | 100% | 68% |
| Llama, 1 layer | 100% | 15% | 48% | 78% | 100% | 100% | 72% |
| Llama, 4 layers | 100% | 24% | 50% | 77% | 100% | 100% | 74% |

**Reading:**
- **No model tracks agreement across a distractor at 100,000 sentences.**
  - Across a prepositional phrase, every model prefers the verb agreeing with the nearest
    noun, below chance (0–24%).
  - Across a relative clause, every model is at chance.
  - The 4-layer transformer is barely better than embeddings alone.
- **Local constructions are easy for every model,** with or without a block.
- **These pairs do not separate Q-LM from the transformers.** Q-LM's preference between two
  complete sentences is as good as theirs, so the attention-only model's better generation is
  not explained by any competence tested here.
- **S1's roles show locally:** adjacent agreement 98% against S0's 95%, consistent with the
  number information found in BLOCK-001. Nothing reaches across distance.
- **Revision to the S2 targets:** resistance to distractors at distance cannot be expected
  at this size, because the well-generating transformers fail it too. It stays in the battery
  as a harder later test. What attention-only fixes in generation must be found from the
  generation errors themselves.

## Where generated sentences break (`tools/gen_breaks.py`; `docs/tables/linguistic-001-gen-breaks-100k.txt`)

**Method.** A break is a generated token costing more than 12 bits under the 4-layer judge.
"Seen" means the 4-gram ending at the token occurs in the first 100,000 training sentences.

| generated, 100,000 | break rate | sequences with a break | 4-grams seen (all tokens) | 4-grams seen (at breaks) | breaks among unseen 4-grams | breaks among seen 4-grams |
|---|---:|---:|---:|---:|---:|---:|
| Q-LM S0 | 0.142 | 72% | 55% | 12% | 28% | 3.1% |
| Q-LM S1 | 0.137 | 70% | 56% | 13% | 27% | 3.2% |
| Llama, attention only | 0.102 | 69% | 45% | 5% | 18% | 1.1% |
| Llama, 1 layer | 0.084 | 61% | 48% | 5% | 15% | 0.9% |

- **Q-LM stays closer to its training n-grams, yet breaks more.**
- **The gap is largest in new contexts:** about a quarter of Q-LM's tokens after an unseen
  4-gram are implausible, against 15–18% for the transformers.
- **This is the generation-side form of the local-generalisation gap found in QLM-KEY-001.**
  Q-LM's back-off (to shorter n-grams and coarse classes) generalises badly. Attention
  generalises from the content of the earlier words.

**For S2.** The target is content-based generalisation inside the sentence, not distance
agreement. The primary criterion is the break rate after unseen 4-grams, then sentence
quality and, once labelled, the valid sentence rate.

### Robustness: novelty from the context alone, several thresholds, a real-text floor

`docs/tables/linguistic-001-gen-breaks-ctx-100k.txt`. Context novelty means the 3 words
before a token are not a trigram in training, decided before the token. Breaks are judge
surprisal above T bits.

| at T = 12 | novel contexts | breaks after a novel context | breaks after a familiar context |
|---|---:|---:|---:|
| real held-out sentences (1,000) | 18% | 5.7% | 3.1% |
| Q-LM S0 | 24% | 23.3% | 11.3% |
| Q-LM S1 | 24% | 22.3% | 11.1% |
| Llama, attention only | 34% | 12.1% | 9.2% |
| Llama, 1 layer | 31% | 10.6% | 7.3% |
| Llama, 4 layers | 32% | 6.9% | 5.5% |

- **The ordering is the same at T = 8, 10, 12 and 14.**
- **Q-LM makes the fewest novel contexts, yet breaks about twice as often after them.**
- **Valid rare words alone give the real-text floor** (3–6% at T = 12).
- **Refinement:** with novelty defined by the context, Q-LM's breaks after familiar contexts
  are also higher (11% against 7–9%). Both are worse; novel contexts show the larger gap.
- **Still needed:** blind human labels, to tie judge breaks to actual failures.
