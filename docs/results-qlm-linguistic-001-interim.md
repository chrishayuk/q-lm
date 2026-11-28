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
