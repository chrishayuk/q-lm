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

Where each experiment stands against these:
- `docs/results/structure-001.md`;
- `docs/results/context-001.md`;
- `docs/results/representation-001a.md`;
- ROLE-001 and REP-001D, pending.
