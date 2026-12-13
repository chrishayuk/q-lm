# QLM-VINDEX-003, stage D: the acquired `arithmetic.abs_diff`, unrolled

**Frozen 2026-12-13, 04:45, before anything here is implemented or run.** `next.md` stage 4, way a, as the owner approved it: a bounded program unrolled into the dataflow form.
**This is a different definition from the acquired program, with its own id. It is never reported as the acquired program having migrated.** The sibling capability
form, `invoke` and the execution contract stay unbuilt.

**The program.** `qlm/crates/qlm-synth/tests/fixtures/curriculum001-library.json`, `arithmetic.abs_diff` (engine `qlm-synth-stages-caedca2`): registers 1 and 2 are the inputs,
3 and 4 the constants 0 and 1, the output register 0.
- node 0: `r0 = r1 - r2`; compare `r0` with `r3`: below goes to node 1, equal or above halts.
- node 1: `r2 = r0 + r1`; then node 0.

Read this way, node 0 runs at most twice: after node 1, `r0` is `r2 - r1` of the original inputs, which is positive. So the program is at most three steps.

**Authority:** native qlm `9b21fdd` (`qlm-bench-artifacts/pkgs/9b21fdd`, `qlm.capabilities.call_operation`), with 256-bit integer limits, so no grid value reaches them.

## How it is unrolled

Each node is written once per time it can run. A register write is applied only on the path that reaches it: `new = g * computed + (1 - g) * old`, where the guard `g`
is 0 or 1 from `bucket` (the comparison). The guard multiplies each term of `computed` before the sum, so a node that is not reached computes nothing that can overflow.
After the last unrolled node, if the comparison would still go below, the program **refuses** (an index out of range by construction), rather than answer.
The program's integers are i64. Native integers have no such limit.

## Inputs, fixed now

Every pair (a, b) of: all integers from -20 to 20, and the 16 values i64 min, min + 1, -2^62, -2^31, -7, -3, -1, 0, 1, 2, 3, 7, 2^31, 2^62, max - 1, max. That is
1,681 + 256 pairs, with equal values and both orders.

## Gates

| gate | passes if |
|---|---|
| D1 | wherever every value the native program computes (by the reading above) fits in i64, the program gives native's result exactly |
| D2 | wherever one of those values does not fit, the program refuses, and its state is as it was |
| D3 | the reading above agrees with native's result on every pair, and the refusal for a third pass is never reached |
| D4 | controls each fail D1: `max - min` instead of the nodes; the guard dropped (both nodes always applied); the comparison taken as "below or equal" |

Reported: native's steps per pair against the unrolled program's three; how many pairs fall in D2.

**Predictions.** D1 to D4 pass. `max - min` passes D1 on the small grid and fails only through overflow where native does not, which is why it is a control of
a different kind: it is a different mechanism with the same values, and the gate has to see the difference in what is refused.

**Stated beforehand.** Passing shows that this one acquired program, bounded at three steps, can be carried by the form with exact integers and its refusals. It says
nothing about programs whose step count depends on a value (`multiply`), which the form cannot express.

## Amendment 1, 04:45, before anything was implemented or run

Checking the controls by hand before writing them: `max - min` answers some pairs where native computes a value outside i64 (for example a = -2^62, b = 2^31: native's
`r2 = r0 + r1` is -2^63 - 2^31), so it fails D2, not D1. **D4 now reads: each control fails D1 or D2.** Nothing else changes.
