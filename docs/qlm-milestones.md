# Q-LM milestones (set 2026-11-29, after STRUCTURE-001)

1. **Contextual information.** On the select split at 100k, a Q-LM component mixed with S2
   (cross-fitted, in probability space, as in STRUCTURE-001) should approach **3.7824**: S2 mixed
   with the one-layer transformer (TF-FULL-4, seed 1).
   - Today: S2 + F3 gives 3.9513, and S2 alone 3.9558.
   - The milestone measures the predictive information the transformer adds beyond word
     statistics, and lets a mechanism be judged by what S2 does not already know.
   - It is a development benchmark; confirm5 stays sealed.
2. **Generation**, kept separate. Better teacher-forced prediction has not, on its own, given
   coherent free-running stories: S0 and S2 match the transformer's loss but not its generation. A
   mechanism that moves milestone 1 should also be checked on generated stories, with the
   generation harness and judging used before.

3. **Rate of learning** (added 2026-11-30; the primary research objective). Match or exceed the
   transformer's gain per tenfold increase in data, while keeping Q-LM's small-data advantage.
   - Today: Q-LM's original gain per tenfold is about half TF-ATT-1's at both steps (1.04 against
     1.86, then 0.48 against 0.94).
   - Parity at a single size is a by-product.
   - Protocol: `docs/qlm-learning-curve-001-protocol.md`.

Where each experiment stands against these:
- `docs/results/structure-001.md`;
- `docs/results/context-001.md`;
- `docs/results/representation-001a.md`;
- ROLE-001 and REP-001D, pending.

## Current focus (from 2026-11-29 ~20:30Z): one attention head

Everything else waits: more blocks, 100k runs, generation, and broader architecture. The single
target is a graph-native retrieval primitive as effective as one attention head:
- at 10k on select, from 5.4790 (Q-LM F1, matched refit) to 5.410 (TF-ATT-1, 3-seed mean);
- then to 5.202 (4 heads).

Four questions, each tested by changing one mechanism at a time with matched refits:
1. **Where to look:** addressing, and the objective it is learned against (relevance proxy or
   predictive utility).
2. **What to read:** the values.
3. **How to combine:** normalisation, the damping of read mass, self-attention to the current
   word, and aggregation.
4. **How to learn the three cooperatively** without end-to-end backpropagation.

**Method:**
- discovery on small diagnostics and frozen checkpoints;
- validation at 10k;
- 100k only for a demonstrated mechanism.

Started with ATTENTION-GAP-001 (`docs/qlm-attention-gap-001-protocol.md`).

**Status (2026-11-30):**
- at 10k, learned attention reaches 5.2574 (BC), past TF-ATT-1 and 0.055 from TF-ATT-4
  (ATTENTION-LEARN-001 to 003);
- at 100k, it reaches 4.6474, gap +0.471 to TF-ATT-4 (from +0.840), but 0.175 behind TF-ATT-1;
  the readout's 15k-sentence budget is not yet separated out (`docs/results/attention-scale-001.md`).

## Architectural principles (2026-11-29)

| principle | requirement |
|---|---|
| inference | CPU-native |
| training | CPU-native; GPU acceleration optional, never required |
| learning | local, independently optimisable operations, alternated; no end-to-end backpropagation |
| execution | graph-native, with explicit and inspectable operation boundaries |
| memory | sparse and addressable wherever that helps |
| matrix operations | permitted, especially in learning; avoid large dense operations that are not needed |

**Described precisely, not by slogan:**
- Q-LM uses linear algebra: SVD embeddings, bilinear addressing, a linear-softmax readout, and
  local gradients for the attention relevance (ATTENTION-LEARN-001).
- A learned softmax read followed by a linear readout is a shallow differentiable composition. It
  is trained here by alternating local steps (one operation's gradient, with its neighbours
  frozen), not by end-to-end backpropagation through a stack.
- The distinguishing claim is explicit, independently learned graph operations that run on a CPU.
  It is not "no matrices".

**Where the cost is:**
- At 10k, one attention-learning evaluation covers about 950k candidate pairs, plus a vocabulary
  readout over about 140k positions × 8,526 classes. The readout dominates.
- Making that efficient (factored or class-based output, sparse candidates, caching, incremental
  updates) is later work, after attention parity.

**All Q-LM work to date ran on CPU:** the Rust engine, numpy and scipy. The transformer references
were trained on Apple's MPS GPU.

## Priorities (2026-11-29)

1. **Predictive performance:** match or exceed the transformer.
2. **Generalisation:** learned computations that work on unfamiliar language.
3. **Generation quality:** coherent, original stories.
4. **Computational efficiency:** those capabilities as cheaply as possible.

**Efficiency is the advantage to aim for, not a performance ceiling.**
- When a cheaper mechanism and a stronger one differ, the stronger one is pursued, and made
  efficient afterwards.
- The 0.05-bit threshold governs *claims*, not architecture selection. Small, reproducible gains
  are kept when choosing the best design, because several can add up.
