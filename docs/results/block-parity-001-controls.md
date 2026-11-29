# QLM-BLOCK-PARITY-001: sensitivity controls (stage `controls`, 2026-11-29 21:42Z)

**Inputs:** frozen analysis `v6/parity_analysis.py --stage controls` (revision 4).

**Outputs:**
- `docs/tables/parity-analysis-controls.json`;
- 4 control entries appended to `docs/results/compression-record.jsonl`.

The F3 40k-readout checkpoint qualified, with an engine gap of 9.8e-15. confirm5 is still sealed.

## The controls (100k, select split)

| control | original | extended | gain [95%] | counts |
|---|---|---|---|---|
| TF-FULL-4, 6k → 24k steps (3 seeds) | 3.954 | 3.842 | 0.112 [0.075, 0.142] | yes |
| TF-ATT-4, 6k → 24k steps (3 seeds) | 4.176 | 4.021 | 0.155 [0.108, 0.196] | yes |
| Q-LM F3, readout 15k → 40k sentences | 4.877 | 4.750 | 0.126 [0.101, 0.152] | yes |
| TF-FULL-4, holdback vs none | 3.954 | 3.938 | 0.017 | no |

**Both pre-registered extension triggers would have fired.** The transformer improved by more than
0.02 at 24k steps, and F3 by more than 0.05 with the 40k readout. Under revision 3 they are
reported as sensitivity results and the grid is not switched.

## What could reverse within the measured sensitivity (revision 3 rule)

- **The block gap (F3 − TF-FULL-4 = +0.922) stands.** With both extended it is 4.750 − 3.842 =
  +0.908.
- **Retrieval alone (registered shortfall 1.713; endpoint F1 − ATT-4 = +0.840) stands.** Both are far
  larger than any measured budget effect. With ATT-4 at 24k steps the endpoint widens to at least
  +0.995, although F1's readout was not extended.
- **Transformation alone (1.056) stands.**
- **Transformation on retrieval (+0.082) is unresolved.** F3 gained 0.126 from the longer readout,
  F1 was not tested, and FULL-4 and ATT-4 gained 0.112 and 0.155. Q-LM's F1-to-F3 saving could
  exceed the transformer's 0.222 under extended budgets.
- **Width and breadth readings are unaffected:** they are transformer-only, at 6k steps.

## A related qualification from CONTEXT-001

The Q-LM checkpoint readouts are short of their best. Refitting the readout alone (FBLOCK's rule,
from the checkpoint's W) improves F1 by 0.093 at 1k and 0.020 at 10k. Together with the 40k-readout
result, Q-LM's 100k arms are readout-limited. The direction of the main readings is unchanged.

## Since then

ATTENTION-GAP-001 (`docs/results/attention-gap-001.md`) found that most of the 10k retrieval
deficit was in how Q-LM weights its reads, not in what it reads or where. Dense softmax over Q-LM's
own scores reaches 5.3376 at 10k (matched refit), below TF-ATT-1's 5.410. The 100k readings above
describe the original damped retrieval.
