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
| MID-MATH-001: exact answer, held-out templates, n = 100 | see results | | |
| MID-MATH-001: exact answer, lexical, n = 100 | see results | | |
| unseen depth | see results | | |
| mid-training cost | see results | | |

The open question behind the matrix: does better language modelling give better reasoning, or are
the two substantially independent?

## Log

- [session-001.md](session-001.md): autonomous session, 2026-12-01 20:30Z to 22:30Z.
