# Q-LM mid-training programme

Started 2026-12-01. It runs separately from pre-training (the rest of this repository) and does not
wait for pre-training to reach parity with transformers.

- **Pre-training** learns the world. That is the existing programme: v2 to v6, the engine and
  LEARNING-CURVE-001.
- **Mid-training** learns to compute over a *frozen* base. It may add mechanisms, but it never
  modifies the base ([bases.md](bases.md)).
- **Post-training** (later) learns how to act.

**Rules:**
- Code lives in `mid/`, docs in `docs/mid/`, generated data in `data-mid/` (not committed;
  regenerated exactly from the committed generator and seed).
- Commits are prefixed `MID:`.
- Pre-training paths, checkpoints and the engine are read-only from here.
- Held-out sets are sealed (their sha256 committed) before any fitting. Choices are made on a dev
  set carved from training data, never on held-out splits.

## Tracks

| track | question |
|---|---|
| MID-MATH | select, bind and compose exact operations from natural language |
| MID-BIND | variable binding and persistent typed state |
| MID-GRAPH | traversal of relationships over arbitrary distances |
| MID-COMPOSE | graph traversal, mathematics and logic together |

## Comparison matrix (filled as bases are added)

| | base v1 | base v2 | base v3 |
|---|---|---|---|
| select bits/token (pre-training's number) | 4.6527 (exploratory) | | |
| *(probe, embeddings only)* unseen names at 1k / 10k / 100k pre-training sentences | 0.17 / 0.71 / 1.00 | | |
| *(probe, embeddings only)* held-out phrasing families, emb n = 1000, at 1k / 10k / 100k | 0.32 / 0.46 / 0.57 | | |
| *(probe)* the same with state-checked decoding (session-002) | 0.54 / 0.63 / 0.77 | | |
| MID-MATH-001: stories to reach 100% iid (lr / counting) | 50 / 250 | | |
| exact answer, held-out phrasing families (16 partitions), n = 1000: emb / read / lr / slots-only | 0.57 / 0.51 / 0.33 / 0.06 (session-001 §2.7) | | |
| exact answer, unseen names, lr+base, n = 100 | 1.00 (no base: 0.00) | | |
| unseen depth (3–6 events), trained on 1 event, lr, n = 100 | 1.00 | | |
| mid-training cost (fit, lr+base, n = 1000) | 0.3 CPU-s | | |

The open question behind the matrix: does better language modelling give better reasoning, or are
the two substantially independent?

**First evidence (session 001, §2.7).** For a mid-training learner that reads the base instead of
word identities, grounding operations in unseen phrasings improves monotonically with the base's
pre-training data (1k → 10k → 100k sentences), with no plateau yet. It is measured on input
embeddings only.

## Log

- [session-001.md](session-001.md): autonomous session, 2026-12-01 20:50Z to 21:45Z. Exact
  frames, composition, numbers; phrasing generalisation; base quality.
- [session-002.md](session-002.md): 21:45Z to 22:30Z. Factored events (negative); decoding checked
  against state (+0.20).
