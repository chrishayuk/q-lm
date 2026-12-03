# MID-COMPUTE-011: what calls cost, and what remembering them saves (2026-12-03)

Harness `mid/compute011.py`, data `tables/compute011/calls.json`. It re-runs three COMPUTE-010 searches (factorial seed 0 and
power seed 0, both found; power seed 1, out of budget) on engine `a492657` (binary sha256 94c1213d059f…, qlm PR #18) at five
call-memory sizes. The tuple counts come from a separate instrumented build (`689fc29`, not for merging).

## Where the work goes

| | factorial 0 | power 0 |
|---|---|---|
| calls | 25,228,857 | 21,291,955 |
| distinct argument tuples | 4,899 | 22,722 |
| steps inside calls, as a share of all logical steps | 10.09 of 10.31 billion (98%) | 16.94 of 17.07 billion (99%) |
| steps if each distinct call ran once | 0.129 billion | 0.869 billion |
| calls that failed | 143,669 (0.6%) | 124,220 (0.6%) |
| steps spent in failed calls | 7.50 billion (74%) | 11.27 billion (67%) |

- **Calls repeat:** more than 99.8% of calls repeat an earlier one.
- **A few failing calls do most of the work.** 28,598 calls (factorial) and 42,994 (power), 0.1% and 0.2% of all, run to exactly
  the largest allowance (2^18 steps) without an answer, and take 74% and 67% of all steps inside calls; the other failures are
  cheap. None failed because the caller's remaining budget ran out (`spent 0`).
- Nesting depth here is one (the caller, then multiplication).

## What remembering saves

Wall seconds (two jobs at a time, nice 10, a shared machine, one run each):

| call memory (slots) | factorial 0 | power 0 | power 1 | peak memory |
|---|---|---|---|---|
| none | 100.9 | 154.5 | 576.7 | 3 MB |
| 2^10 | 20.4 | 39.0 | 117.9 | 3 MB |
| 2^14 | 13.9 | 20.2 | 101.0 | 4–5 MB |
| **2^18** | **13.4** | **17.0** | **112.4** | **20 MB** |
| 2^22 | 13.5 | 17.1 | 114.6 | 272 MB |

- **Transparent:** at every size each query has the same status, choices, logical steps and program. Remembered calls are still
  charged their full logical cost; a failure caused by too little remaining budget is not remembered.
- **Steps not executed** at 2^18: 96% (factorial), 94% (power 0), 96% (power 1).
- **Speed:** 5.1 to 9.1 times at 2^18; a bigger table gains nothing.
- **Search efficiency is unchanged.** Power 1 is still out of budget after the same 68.7 million calls and 41.6 billion logical
  steps. Faster execution finds nothing that the logical budget excludes.
- Not measured: variation between runs, deeper nesting, or the cost of keying on memory (M3's traversal calls are never
  remembered: their `hits` are 0).
