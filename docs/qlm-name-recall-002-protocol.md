# QLM-NAME-RECALL-002: where does identity-specific recall fail: addressing, routing, value or readout?

**Status:** frozen 2026-11-30T23:42Z, before any run, after review by the research session (A3 split into A3a and A3b; A2 = A3a as a contract; threshold carried over unchanged).

**A caveat on the readout (research session, exploratory, 2026-11-30):** BC − U comparisons in
ATTENTION-SCALE-001 and GENERATION-001 mix attention with extra readout refits. This experiment
compares interventions on one fixed, fitted model (BC-100k), so that confound does not enter
its arm differences.

**Background:** NAME-RECALL-001 (`docs/results/name-recall-001.md`) on BC-100k found:
- no identity-specific boost from the read: +0.028 [−0.078, +0.137];
- yet the earlier name has the best or near-best content score in every frame (mean rank 1.2 to
  1.8), while receiving only 5% to 12% of the attention.

Recall could fail at any of four stages: **addressing** (is the name scored as relevant?),
**routing** (does it get the weight?), **value** (does what is read carry identity?), or
**readout** (can the prediction table decode identity from the read?). This experiment changes one
stage at a time on the same model and the same cases.

**Scope:** BC-100k (`ckpt/fblock-F1-100k-att-learnBC`, 43e608f2…). Diagnostic interventions at
inference only; no parameter is refitted in stage 1. Development cases are NAME-RECALL-001's 270
(54 names × frames F1–F5). Confirmation cases (below) are sealed until a mechanism is selected.

## Stage 1 arms (inference-time interventions; one change each)

Every arm is computed by the engine's own functions, through a diagnostic subcommand
`qlm block probe` in qlm-cli. It changes only the inputs to the existing stages: the relevance
parameters, the route, or the read vector. Each arm's logits are checked against an independent
path, listed per arm.

| arm | change | tests | independent check |
|---|---|---|---|
| A0 | none (BC as fitted) | baseline; must reproduce NAME-RECALL-001 exactly | equals 001's records |
| A1 | distance removed: bb = 0 and qb = 0; content (q M k) only, softmax over the same candidates | does the distance preference suppress recall? | equals `Model::explain` on a model with that relevance |
| A2 | forced routing: weight 1.0 on the earlier name's position, 0 elsewhere | is perfect addressing and routing sufficient? | read equals that name's value row exactly |
| A3a | the read set to e_N itself: a perfect route with the actual value | does the value channel carry identity? | A2's read must equal A3a's (a contract; A2 goes through the real attention path) |
| A3b | an oracle read along the readout's read-block column for N, W_R[:, N], scaled to ‖e_N‖ | the upper bound for the read channel. It maximises N's logit for that norm, but no blend of value vectors produces it unless e_N is aligned with W_R[:, N] | the logit part equals ‖e_N‖ · ‖W_R[:, N]‖ for N |

**Interpretation, registered in advance:**
- **A1 counts:** removing distance restores recall, so routing by distance is a sufficient
  bottleneck.
- **A1 fails, A2 counts:** perfect routing suffices, so addressing and routing are the bottleneck,
  not distance alone.
- **A2 (= A3a) fails, A3b counts:** even perfectly routed, the value read (the name's own word
  vector) does not carry identity in a form the readout uses, though the read channel could.
  **The value representation limits recall.** The gap A3b − A3a measures the value channel's loss.
- **A3a and A3b both fail:** the readout cannot decode identity through the read channel at that
  norm. That goes to stage 2.

## Stage 2 (conditional; the research session's)

Run only if A2 fails. **A4, readout refit:** refit the readout with forced-correct routes at
recall-eligible positions, on the 917-story / 15k-sentence subset, under the qualified penalised
readout rule. It waits for that qualification, as STORY-CONTEXT-001's Q-LM arms do. It tests
whether the decoder *can learn* to recover identity from the read. Its design is registered as an
amendment before it runs.

## Measures (as NAME-RECALL-001, per arm)

- **Specific boost** S = read(N) − mean read(other names). Mean over (frame, name), with a 95%
  bootstrap over the 54 names (frames averaged within a name; 10,000 resamples, seed 0). It
  **counts** if the interval excludes 0 and mean S ≥ 0.25. That threshold is **carried over
  unchanged from NAME-RECALL-001, not re-tuned.**
- **Rank** of N among the 54 names with the read and without it. The top-name rate.
- **p(N)** with the read.
- **Arm differences** (A1 − A0, A2 − A0, A3b − A3a) in mean S, paired over names.

## Confirmation cases (sealed)

If a stage-1 arm counts and a mechanism is chosen from it, it is confirmed once, unchanged, on
fresh frames:

| frame | text |
|---|---|
| C1 | there was a bunny named X who lived in a hole , and one day the bunny named |
| C2 | the boy named X had a new kite , but the boy named |
| C3 | a little bird named X sang every morning , so the bird named |
| C4 | my sister named X found a shiny shell , and my sister named |
| C5 | the old dog named X slept by the fire , while the old dog named |

The same 54 names are used. None of C1–C5 is run before that selection.

## Outputs

- `v6/namerecall002.py`;
- `docs/tables/namerecall002.{json,log}`;
- `docs/results/name-recall-002.md`;
- the `qlm block probe` subcommand on a qlm branch, with contract tests, merged through main.
